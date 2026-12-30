// ============================================================================
// Ascend C Custom Kernel: FusedQKNormRoPEKVWrite
// Evolution Targets: v1-naive -> v2-aligned-tiling -> v3-double-buffer -> v4-multicore-roofline
// Target Architecture: Ascend 910B (DaVinci v220 / A2, AIC/AIV separated, 192 KB UB per AIV)
// ============================================================================
// Compile on Ascend CANN Toolkit (CPU-Twin or NPU Device):
//   bisheng / ccec -xcce --cce-aicore-arch=dav-c220-vec ...
//
// Mathematical Operation (Post-QKV Projection):
//   Input : qkv[T, (Hq + 2*Hkv) * D], optional qkv_bias, q_norm_w[D], k_norm_w[D],
//           cos[T, D], sin[T, D], slot_mapping[T]
//   Output: q_out[T, Hq, D]
//           k_cache[num_blocks, block_size, Hkv, D] (NHD) or [num_blocks, Hkv, block_size, D] (HND)
//           v_cache[num_blocks, block_size, Hkv, D] (NHD) or [num_blocks, Hkv, block_size, D] (HND)
//
// Numerical Stability:
//   RMSNorm ReduceSum + Rsqrt and Rotate-Half RoPE execute in FP32 inside UB TBufs,
//   then Cast back to FP16/BF16 prior to MTE3 CopyOut.

#include "ascendkv/kv_contract.h"

#if defined(__CCE_KT_TEST__) || defined(__DAVINCI__)
#include "kernel_operator.h"

namespace ascendkv {

template <typename T, int32_t BUFFER_NUM>
class FusedQKNormRoPEKVWriteKernel {
 public:
  __aicore__ inline FusedQKNormRoPEKVWriteKernel() = default;

  __aicore__ inline void Init(GM_ADDR qkv,
                              GM_ADDR qkv_bias,
                              GM_ADDR q_norm_w,
                              GM_ADDR k_norm_w,
                              GM_ADDR cos_gm,
                              GM_ADDR sin_gm,
                              GM_ADDR slot_mapping,
                              GM_ADDR q_out,
                              GM_ADDR k_cache,
                              GM_ADDR v_cache,
                              const FusionTilingData& tiling) {
    tiling_ = tiling;
    core_id_ = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (core_id_ >= tiling_.active_aiv_cores) {
      work_count_ = 0;
      return;
    }

    // Dynamic remainder-balanced work assignment across all active AIV cores
    work_count_ = tiling_.base_items_per_core + (core_id_ < tiling_.remainder_cores ? 1U : 0U);
    work_start_ = core_id_ * tiling_.base_items_per_core +
                  (core_id_ < tiling_.remainder_cores ? core_id_ : tiling_.remainder_cores);

    total_heads_ = tiling_.num_q_heads + 2U * tiling_.num_kv_heads;
    head_dim_ = tiling_.head_dim;
    half_dim_ = head_dim_ / 2U;

    const uint64_t total_qkv_elems =
        static_cast<uint64_t>(tiling_.num_tokens) * total_heads_ * head_dim_;
    const uint64_t total_cs_elems = static_cast<uint64_t>(tiling_.num_tokens) * head_dim_;
    const uint64_t total_q_elems =
        static_cast<uint64_t>(tiling_.num_tokens) * tiling_.num_q_heads * head_dim_;
    const uint64_t total_kv_elems = static_cast<uint64_t>(tiling_.num_blocks) *
                                    tiling_.block_size * tiling_.num_kv_heads * head_dim_;

    qkv_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkv), total_qkv_elems);
    cos_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cos_gm), total_cs_elems);
    sin_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sin_gm), total_cs_elems);
    slot_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_mapping), tiling_.num_tokens);
    q_out_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(q_out), total_q_elems);
    k_cache_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(k_cache), total_kv_elems);
    v_cache_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(v_cache), total_kv_elems);

    if (tiling_.enable_qk_norm) {
      q_norm_w_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(q_norm_w), head_dim_);
      k_norm_w_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(k_norm_w), head_dim_);
    }
    if (tiling_.enable_qkv_bias) {
      bias_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkv_bias), total_heads_ * head_dim_);
    }

    // UB Queue Allocation (strictly bounded within 192 KB per AIV on Ascend 910B)
    const uint32_t slice_elems =
        (tiling_.tiling_mode == TilingMode::DECODE_2D_TOKEN_HEAD) ? head_dim_
                                                                  : (total_heads_ * head_dim_);
    const uint32_t slice_bytes = align_up(slice_elems * sizeof(T), kAscendAlignBytes);
    const uint32_t cs_bytes = align_up(head_dim_ * sizeof(T), kAscendAlignBytes);
    const uint32_t fp32_head_bytes = align_up(head_dim_ * sizeof(float), kAscendAlignBytes);

    pipe_.InitBuffer(in_qkv_que_, BUFFER_NUM, slice_bytes);
    pipe_.InitBuffer(in_cos_que_, BUFFER_NUM, cs_bytes);
    pipe_.InitBuffer(in_sin_que_, BUFFER_NUM, cs_bytes);
    pipe_.InitBuffer(out_qkv_que_, BUFFER_NUM, slice_bytes);

    // FP32 scratchpad TBufs for numerically stable RMSNorm + Rotate-Half RoPE
    pipe_.InitBuffer(x_fp32_buf_, fp32_head_bytes);
    pipe_.InitBuffer(rot_fp32_buf_, fp32_head_bytes);
    pipe_.InitBuffer(cos_fp32_buf_, fp32_head_bytes);
    pipe_.InitBuffer(sin_fp32_buf_, fp32_head_bytes);
    pipe_.InitBuffer(sq_fp32_buf_, fp32_head_bytes);

    if (tiling_.enable_qk_norm) {
      pipe_.InitBuffer(qw_fp32_buf_, fp32_head_bytes);
      pipe_.InitBuffer(kw_fp32_buf_, fp32_head_bytes);
      LoadNormWeightsToUb();
    }
  }

  __aicore__ inline void Process() {
    if (work_count_ == 0) {
      return;
    }
    if (tiling_.tiling_mode == TilingMode::DECODE_2D_TOKEN_HEAD) {
      ProcessDecode2D();
    } else {
      ProcessPrefill1D();
    }
  }

 private:
  __aicore__ inline void LoadNormWeightsToUb() {
    // Load Q/K RMSNorm weights once per AIV core (reused across all tokens)
    AscendC::LocalTensor<T> tmp_in = in_cos_que_.AllocTensor<T>();
    AscendC::DataCopy(tmp_in, q_norm_w_gm_, head_dim_);
    in_cos_que_.EnQue(tmp_in);
    tmp_in = in_cos_que_.DeQue<T>();
    AscendC::Cast(qw_fp32_buf_.Get<float>(), tmp_in, AscendC::RoundMode::CAST_NONE, head_dim_);
    in_cos_que_.FreeTensor(tmp_in);

    tmp_in = in_sin_que_.AllocTensor<T>();
    AscendC::DataCopy(tmp_in, k_norm_w_gm_, head_dim_);
    in_sin_que_.EnQue(tmp_in);
    tmp_in = in_sin_que_.DeQue<T>();
    AscendC::Cast(kw_fp32_buf_.Get<float>(), tmp_in, AscendC::RoundMode::CAST_NONE, head_dim_);
    in_sin_que_.FreeTensor(tmp_in);
  }

  // In-UB FP32 Per-Head RMSNorm + Rotate-Half RoPE for one head vector [0..head_dim)
  __aicore__ inline void ComputeHeadNormAndRoPE(AscendC::LocalTensor<T>& dst_head,
                                                const AscendC::LocalTensor<T>& src_head,
                                                const AscendC::LocalTensor<float>& cos_f32,
                                                const AscendC::LocalTensor<float>& sin_f32,
                                                bool is_q_head) {
    auto x_f32 = x_fp32_buf_.Get<float>();
    auto rot_f32 = rot_fp32_buf_.Get<float>();
    auto sq_f32 = sq_fp32_buf_.Get<float>();

    AscendC::Cast(x_f32, src_head, AscendC::RoundMode::CAST_NONE, head_dim_);

    // 1. Optional Per-Head RMSNorm (Qwen3 QK-Norm)
    if (tiling_.enable_qk_norm) {
      AscendC::Mul(sq_f32, x_f32, x_f32, head_dim_);
      AscendC::ReduceSum(sq_f32, sq_f32, rot_f32, head_dim_);
      const float mean_sq = sq_f32.GetValue(0) / static_cast<float>(head_dim_);
      const float inv_rms = 1.0f / sqrtf(mean_sq + tiling_.rms_eps);
      AscendC::Muls(x_f32, x_f32, inv_rms, head_dim_);
      auto w_f32 = is_q_head ? qw_fp32_buf_.Get<float>() : kw_fp32_buf_.Get<float>();
      AscendC::Mul(x_f32, x_f32, w_f32, head_dim_);
    }

    // 2. Rotate-Half RoPE (Qwen/Llama convention: out = x * cos + rotate_half(x) * sin)
    //    rotate_half([x1, x2]) = [-x2, x1] -> pure contiguous vector ops, ZERO Gather overhead!
    AscendC::Muls(rot_f32[0], x_f32[half_dim_], -1.0f, half_dim_);
    AscendC::Adds(rot_f32[half_dim_], x_f32[0], 0.0f, half_dim_);
    AscendC::Mul(x_f32, x_f32, cos_f32, head_dim_);
    AscendC::Mul(rot_f32, rot_f32, sin_f32, head_dim_);
    AscendC::Add(x_f32, x_f32, rot_f32, head_dim_);

    AscendC::Cast(dst_head, x_f32, AscendC::RoundMode::CAST_RINT, head_dim_);
  }

  // Prefill 1D Mode: Each iteration pipelines one full token across MTE2 -> Vector -> MTE3
  __aicore__ inline void ProcessPrefill1D() {
    const uint32_t q_elems = tiling_.num_q_heads * head_dim_;
    const uint32_t kv_elems = tiling_.num_kv_heads * head_dim_;

    for (uint32_t i = 0; i < work_count_; ++i) {
      const uint32_t tok = work_start_ + i;

      // Stage 1: CopyIn (MTE2, overlapped with previous token's Vector/MTE3 when BUFFER_NUM=2)
      auto in_qkv = in_qkv_que_.AllocTensor<T>();
      auto in_cos = in_cos_que_.AllocTensor<T>();
      auto in_sin = in_sin_que_.AllocTensor<T>();
      AscendC::DataCopy(in_qkv, qkv_gm_[static_cast<uint64_t>(tok) * total_heads_ * head_dim_],
                        total_heads_ * head_dim_);
      AscendC::DataCopy(in_cos, cos_gm_[static_cast<uint64_t>(tok) * head_dim_], head_dim_);
      AscendC::DataCopy(in_sin, sin_gm_[static_cast<uint64_t>(tok) * head_dim_], head_dim_);
      in_qkv_que_.EnQue(in_qkv);
      in_cos_que_.EnQue(in_cos);
      in_sin_que_.EnQue(in_sin);

      // Stage 2: Compute (Vector)
      in_qkv = in_qkv_que_.DeQue<T>();
      in_cos = in_cos_que_.DeQue<T>();
      in_sin = in_sin_que_.DeQue<T>();
      auto out_qkv = out_qkv_que_.AllocTensor<T>();

      auto cos_f32 = cos_fp32_buf_.Get<float>();
      auto sin_f32 = sin_fp32_buf_.Get<float>();
      AscendC::Cast(cos_f32, in_cos, AscendC::RoundMode::CAST_NONE, head_dim_);
      AscendC::Cast(sin_f32, in_sin, AscendC::RoundMode::CAST_NONE, head_dim_);

      // Process Q heads
      for (uint32_t h = 0; h < tiling_.num_q_heads; ++h) {
        const uint32_t off = h * head_dim_;
        auto src_slice = in_qkv[off];
        auto dst_slice = out_qkv[off];
        ComputeHeadNormAndRoPE(dst_slice, src_slice, cos_f32, sin_f32, true);
      }
      // Process K heads
      for (uint32_t h = 0; h < tiling_.num_kv_heads; ++h) {
        const uint32_t off = q_elems + h * head_dim_;
        auto src_slice = in_qkv[off];
        auto dst_slice = out_qkv[off];
        ComputeHeadNormAndRoPE(dst_slice, src_slice, cos_f32, sin_f32, false);
      }
      // Pass-through V heads (kept contiguous in UB for 1KB/2KB burst write in NHD layout)
      AscendC::DataCopy(out_qkv[q_elems + kv_elems], in_qkv[q_elems + kv_elems], kv_elems);

      in_qkv_que_.FreeTensor(in_qkv);
      in_cos_que_.FreeTensor(in_cos);
      in_sin_que_.FreeTensor(in_sin);
      out_qkv_que_.EnQue(out_qkv);

      // Stage 3: CopyOut (MTE3: Contiguous Q + Non-contiguous Paged KV scatter write)
      out_qkv = out_qkv_que_.DeQue<T>();
      AscendC::DataCopy(q_out_gm_[static_cast<uint64_t>(tok) * q_elems], out_qkv[0], q_elems);

      const int32_t slot = slot_gm_.GetValue(tok);
      if (slot != kInvalidSlot) {
        const uint32_t block_id = static_cast<uint32_t>(slot) / tiling_.block_size;
        const uint32_t block_off = static_cast<uint32_t>(slot) % tiling_.block_size;

        if (tiling_.kv_layout == KVLayout::NHD) {
          // Single contiguous MTE3 burst write for ALL KV heads of this token (1 KB / 2 KB!)
          const uint64_t dst_off = kv_cache_head_offset(
              block_id, block_off, 0U, tiling_.block_size, tiling_.num_kv_heads, head_dim_,
              KVLayout::NHD);
          AscendC::DataCopy(k_cache_gm_[dst_off], out_qkv[q_elems], kv_elems);
          AscendC::DataCopy(v_cache_gm_[dst_off], out_qkv[q_elems + kv_elems], kv_elems);
        } else {
          // HND ablation baseline: strided per-head scatter writes
          for (uint32_t h = 0; h < tiling_.num_kv_heads; ++h) {
            const uint64_t dst_off = kv_cache_head_offset(
                block_id, block_off, h, tiling_.block_size, tiling_.num_kv_heads, head_dim_,
                KVLayout::HND);
            AscendC::DataCopy(k_cache_gm_[dst_off], out_qkv[q_elems + h * head_dim_], head_dim_);
            AscendC::DataCopy(v_cache_gm_[dst_off], out_qkv[q_elems + kv_elems + h * head_dim_],
                              head_dim_);
          }
        }
      }
      out_qkv_que_.FreeTensor(out_qkv);
    }
  }

  // Decode 2D Mode (v4): Shard across (token, head) to saturate all 40/48 AIV cores at small batch
  __aicore__ inline void ProcessDecode2D() {
    for (uint32_t i = 0; i < work_count_; ++i) {
      const uint32_t item = work_start_ + i;
      const uint32_t tok = item / total_heads_;
      const uint32_t h_idx = item % total_heads_;

      const bool is_q = (h_idx < tiling_.num_q_heads);
      const bool is_k = (!is_q) && (h_idx < tiling_.num_q_heads + tiling_.num_kv_heads);

      auto in_h = in_qkv_que_.AllocTensor<T>();
      auto in_cos = in_cos_que_.AllocTensor<T>();
      auto in_sin = in_sin_que_.AllocTensor<T>();

      const uint64_t src_off = (static_cast<uint64_t>(tok) * total_heads_ + h_idx) * head_dim_;
      AscendC::DataCopy(in_h, qkv_gm_[src_off], head_dim_);
      if (is_q || is_k) {
        AscendC::DataCopy(in_cos, cos_gm_[static_cast<uint64_t>(tok) * head_dim_], head_dim_);
        AscendC::DataCopy(in_sin, sin_gm_[static_cast<uint64_t>(tok) * head_dim_], head_dim_);
      }
      in_qkv_que_.EnQue(in_h);
      in_cos_que_.EnQue(in_cos);
      in_sin_que_.EnQue(in_sin);

      in_h = in_qkv_que_.DeQue<T>();
      in_cos = in_cos_que_.DeQue<T>();
      in_sin = in_sin_que_.DeQue<T>();
      auto out_h = out_qkv_que_.AllocTensor<T>();

      if (is_q || is_k) {
        auto cos_f32 = cos_fp32_buf_.Get<float>();
        auto sin_f32 = sin_fp32_buf_.Get<float>();
        AscendC::Cast(cos_f32, in_cos, AscendC::RoundMode::CAST_NONE, head_dim_);
        AscendC::Cast(sin_f32, in_sin, AscendC::RoundMode::CAST_NONE, head_dim_);
        ComputeHeadNormAndRoPE(out_h, in_h, cos_f32, sin_f32, is_q);
      } else {
        AscendC::DataCopy(out_h, in_h, head_dim_);
      }

      in_qkv_que_.FreeTensor(in_h);
      in_cos_que_.FreeTensor(in_cos);
      in_sin_que_.FreeTensor(in_sin);
      out_qkv_que_.EnQue(out_h);

      out_h = out_qkv_que_.DeQue<T>();
      if (is_q) {
        const uint64_t q_off = (static_cast<uint64_t>(tok) * tiling_.num_q_heads + h_idx) * head_dim_;
        AscendC::DataCopy(q_out_gm_[q_off], out_h, head_dim_);
      } else {
        const int32_t slot = slot_gm_.GetValue(tok);
        if (slot != kInvalidSlot) {
          const uint32_t block_id = static_cast<uint32_t>(slot) / tiling_.block_size;
          const uint32_t block_off = static_cast<uint32_t>(slot) % tiling_.block_size;
          const uint32_t kv_h =
              is_k ? (h_idx - tiling_.num_q_heads)
                   : (h_idx - tiling_.num_q_heads - tiling_.num_kv_heads);
          const uint64_t dst_off = kv_cache_head_offset(
              block_id, block_off, kv_h, tiling_.block_size, tiling_.num_kv_heads, head_dim_,
              tiling_.kv_layout);
          if (is_k) {
            AscendC::DataCopy(k_cache_gm_[dst_off], out_h, head_dim_);
          } else {
            AscendC::DataCopy(v_cache_gm_[dst_off], out_h, head_dim_);
          }
        }
      }
      out_qkv_que_.FreeTensor(out_h);
    }
  }

  FusionTilingData tiling_{};
  uint32_t core_id_ = 0;
  uint32_t work_start_ = 0;
  uint32_t work_count_ = 0;
  uint32_t total_heads_ = 0;
  uint32_t head_dim_ = 0;
  uint32_t half_dim_ = 0;

  AscendC::TPipe pipe_;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> in_qkv_que_;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> in_cos_que_;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> in_sin_que_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> out_qkv_que_;

  AscendC::TBuf<AscendC::TPosition::VECCALC> x_fp32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> rot_fp32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> cos_fp32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sin_fp32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sq_fp32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> qw_fp32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> kw_fp32_buf_;

  AscendC::GlobalTensor<T> qkv_gm_;
  AscendC::GlobalTensor<T> bias_gm_;
  AscendC::GlobalTensor<T> q_norm_w_gm_;
  AscendC::GlobalTensor<T> k_norm_w_gm_;
  AscendC::GlobalTensor<T> cos_gm_;
  AscendC::GlobalTensor<T> sin_gm_;
  AscendC::GlobalTensor<int32_t> slot_gm_;
  AscendC::GlobalTensor<T> q_out_gm_;
  AscendC::GlobalTensor<T> k_cache_gm_;
  AscendC::GlobalTensor<T> v_cache_gm_;
};

}  // namespace ascendkv

extern "C" __global__ __aicore__ void fused_qk_norm_rope_kv_write_fp16(
    GM_ADDR qkv,
    GM_ADDR qkv_bias,
    GM_ADDR q_norm_w,
    GM_ADDR k_norm_w,
    GM_ADDR cos_gm,
    GM_ADDR sin_gm,
    GM_ADDR slot_mapping,
    GM_ADDR q_out,
    GM_ADDR k_cache,
    GM_ADDR v_cache,
    ascendkv::FusionTilingData tiling) {
  if (tiling.use_double_buffer) {
    ascendkv::FusedQKNormRoPEKVWriteKernel<half, 2> op;
    op.Init(qkv, qkv_bias, q_norm_w, k_norm_w, cos_gm, sin_gm, slot_mapping, q_out, k_cache,
            v_cache, tiling);
    op.Process();
  } else {
    ascendkv::FusedQKNormRoPEKVWriteKernel<half, 1> op;
    op.Init(qkv, qkv_bias, q_norm_w, k_norm_w, cos_gm, sin_gm, slot_mapping, q_out, k_cache,
            v_cache, tiling);
    op.Process();
  }
}

#endif  // __CCE_KT_TEST__ || __DAVINCI__
