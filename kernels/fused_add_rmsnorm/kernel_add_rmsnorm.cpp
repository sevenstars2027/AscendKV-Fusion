// ============================================================================
// Companion Pre-QKV Ascend C Kernel: FusedAddRMSNorm
//   residual_out[t] = x[t] + residual[t]
//   norm_out[t]     = RMSNorm(residual_out[t], weight, eps)
// Target: Ascend 910B AIV (192 KB UB, FP32 internal accumulation, BUFFER_NUM=2)
// ============================================================================

#include "ascendkv/kv_contract.h"

#if defined(__CCE_KT_TEST__) || defined(__DAVINCI__)
#include "kernel_operator.h"

namespace ascendkv {

template <typename T, int32_t BUFFER_NUM>
class FusedAddRMSNormKernel {
 public:
  __aicore__ inline void Init(GM_ADDR x,
                              GM_ADDR residual,
                              GM_ADDR weight,
                              GM_ADDR norm_out,
                              GM_ADDR residual_out,
                              const AddRMSNormTilingData& tiling) {
    tiling_ = tiling;
    const uint32_t core_id = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (core_id >= tiling_.active_aiv_cores) {
      tok_count_ = 0;
      return;
    }
    tok_count_ = tiling_.base_tokens_per_core + (core_id < tiling_.remainder_cores ? 1U : 0U);
    tok_start_ = core_id * tiling_.base_tokens_per_core +
                 (core_id < tiling_.remainder_cores ? core_id : tiling_.remainder_cores);

    const uint64_t total_elems = static_cast<uint64_t>(tiling_.num_tokens) * tiling_.hidden_size;
    x_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), total_elems);
    res_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual), total_elems);
    w_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight), tiling_.hidden_size);
    out_norm_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(norm_out), total_elems);
    out_res_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual_out), total_elems);

    const uint32_t row_bytes = align_up(tiling_.hidden_size * sizeof(T), kAscendAlignBytes);
    const uint32_t fp32_row_bytes =
        align_up(tiling_.hidden_size * sizeof(float), kAscendAlignBytes);

    pipe_.InitBuffer(in_x_que_, BUFFER_NUM, row_bytes);
    pipe_.InitBuffer(in_res_que_, BUFFER_NUM, row_bytes);
    pipe_.InitBuffer(out_norm_que_, BUFFER_NUM, row_bytes);
    pipe_.InitBuffer(out_res_que_, BUFFER_NUM, row_bytes);

    pipe_.InitBuffer(x_f32_buf_, fp32_row_bytes);
    pipe_.InitBuffer(res_f32_buf_, fp32_row_bytes);
    pipe_.InitBuffer(w_f32_buf_, fp32_row_bytes);

    // Preload RMSNorm weight once per AIV core
    auto w_in = in_x_que_.AllocTensor<T>();
    AscendC::DataCopy(w_in, w_gm_, tiling_.hidden_size);
    in_x_que_.EnQue(w_in);
    w_in = in_x_que_.DeQue<T>();
    AscendC::Cast(w_f32_buf_.Get<float>(), w_in, AscendC::RoundMode::CAST_NONE,
                  tiling_.hidden_size);
    in_x_que_.FreeTensor(w_in);
  }

  __aicore__ inline void Process() {
    const uint32_t H = tiling_.hidden_size;
    auto x_f32 = x_f32_buf_.Get<float>();
    auto res_f32 = res_f32_buf_.Get<float>();
    auto w_f32 = w_f32_buf_.Get<float>();

    for (uint32_t i = 0; i < tok_count_; ++i) {
      const uint64_t row_off = static_cast<uint64_t>(tok_start_ + i) * H;

      auto x_in = in_x_que_.AllocTensor<T>();
      auto r_in = in_res_que_.AllocTensor<T>();
      AscendC::DataCopy(x_in, x_gm_[row_off], H);
      AscendC::DataCopy(r_in, res_gm_[row_off], H);
      in_x_que_.EnQue(x_in);
      in_res_que_.EnQue(r_in);

      x_in = in_x_que_.DeQue<T>();
      r_in = in_res_que_.DeQue<T>();
      auto out_r = out_res_que_.AllocTensor<T>();
      auto out_n = out_norm_que_.AllocTensor<T>();

      AscendC::Cast(x_f32, x_in, AscendC::RoundMode::CAST_NONE, H);
      AscendC::Cast(res_f32, r_in, AscendC::RoundMode::CAST_NONE, H);
      AscendC::Add(res_f32, x_f32, res_f32, H);
      AscendC::Cast(out_r, res_f32, AscendC::RoundMode::CAST_RINT, H);

      AscendC::Mul(x_f32, res_f32, res_f32, H);
      AscendC::ReduceSum(x_f32, x_f32, x_f32, H);
      const float inv_rms = 1.0f / sqrtf(x_f32.GetValue(0) / static_cast<float>(H) + tiling_.rms_eps);

      AscendC::Muls(res_f32, res_f32, inv_rms, H);
      AscendC::Mul(res_f32, res_f32, w_f32, H);
      AscendC::Cast(out_n, res_f32, AscendC::RoundMode::CAST_RINT, H);

      in_x_que_.FreeTensor(x_in);
      in_res_que_.FreeTensor(r_in);
      out_res_que_.EnQue(out_r);
      out_norm_que_.EnQue(out_n);

      out_r = out_res_que_.DeQue<T>();
      out_n = out_norm_que_.DeQue<T>();
      AscendC::DataCopy(out_res_gm_[row_off], out_r, H);
      AscendC::DataCopy(out_norm_gm_[row_off], out_n, H);
      out_res_que_.FreeTensor(out_r);
      out_norm_que_.FreeTensor(out_n);
    }
  }

 private:
  AddRMSNormTilingData tiling_{};
  uint32_t tok_start_ = 0;
  uint32_t tok_count_ = 0;

  AscendC::TPipe pipe_;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> in_x_que_;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> in_res_que_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> out_norm_que_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> out_res_que_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> x_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> res_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w_f32_buf_;

  AscendC::GlobalTensor<T> x_gm_;
  AscendC::GlobalTensor<T> res_gm_;
  AscendC::GlobalTensor<T> w_gm_;
  AscendC::GlobalTensor<T> out_norm_gm_;
  AscendC::GlobalTensor<T> out_res_gm_;
};

}  // namespace ascendkv

extern "C" __global__ __aicore__ void fused_add_rmsnorm_fp16(
    GM_ADDR x,
    GM_ADDR residual,
    GM_ADDR weight,
    GM_ADDR norm_out,
    GM_ADDR residual_out,
    ascendkv::AddRMSNormTilingData tiling) {
  ascendkv::FusedAddRMSNormKernel<half, 2> op;
  op.Init(x, residual, weight, norm_out, residual_out, tiling);
  op.Process();
}

#endif  // __CCE_KT_TEST__ || __DAVINCI__
