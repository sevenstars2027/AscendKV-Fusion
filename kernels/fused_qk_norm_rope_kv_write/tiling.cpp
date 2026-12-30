#include "tiling.h"

#include <algorithm>

namespace ascendkv {
namespace {

// Reserve 16 KB out of 192 KB UB on Ascend 910B for compiler alignment, scalar stack, and padding.
constexpr uint32_t kSafeUbBudgetBytes = kAscend910BUbBytes - 16U * 1024U;

}  // namespace

TilingPlanResult ComputeFusionTiling(const FusionKernelParams& params) {
  TilingPlanResult res;
  res.ub_limit_bytes = kAscend910BUbBytes;

  if (params.num_tokens == 0 || params.num_q_heads == 0 || params.num_kv_heads == 0 ||
      params.head_dim == 0 || params.block_size == 0 || params.total_aiv_cores == 0) {
    res.error_message = "Zero-valued dimension or core count in FusionKernelParams";
    return res;
  }
  if ((params.head_dim % 2U) != 0U) {
    res.error_message = "RoPE rotate-half requires even head_dim";
    return res;
  }
  if ((params.num_q_heads % params.num_kv_heads) != 0U) {
    res.error_message = "GQA requires num_q_heads to be a multiple of num_kv_heads";
    return res;
  }

  const uint32_t total_heads = params.num_q_heads + 2U * params.num_kv_heads;
  const uint32_t buffer_num = params.use_double_buffer ? 2U : 1U;

  // Select 1D Prefill vs 2D Decode tiling mode:
  // When num_tokens < total_aiv_cores (typical Decode batch 1..32 on 40/48 AIVs),
  // shard across (token, head) to prevent up to 80%+ AIV underutilization.
  const bool use_2d_decode =
      (!params.force_1d_tiling) && (params.num_tokens < params.total_aiv_cores);

  FusionTilingData td{};
  td.num_tokens = params.num_tokens;
  td.num_q_heads = params.num_q_heads;
  td.num_kv_heads = params.num_kv_heads;
  td.head_dim = params.head_dim;
  td.block_size = params.block_size;
  td.num_blocks = params.num_blocks;
  td.total_aiv_cores = params.total_aiv_cores;
  td.buffer_num = buffer_num;
  td.rms_eps = params.rms_eps;
  td.dtype = params.dtype;
  td.kv_layout = params.kv_layout;
  td.tiling_mode = use_2d_decode ? TilingMode::DECODE_2D_TOKEN_HEAD : TilingMode::PREFILL_1D_TOKEN;
  td.enable_qk_norm = params.enable_qk_norm ? 1U : 0U;
  td.enable_qkv_bias = params.enable_qkv_bias ? 1U : 0U;
  td.use_double_buffer = params.use_double_buffer ? 1U : 0U;

  if (use_2d_decode) {
    td.total_work_items = params.num_tokens * total_heads;
    td.active_aiv_cores = std::min(params.total_aiv_cores, td.total_work_items);
    td.base_items_per_core = td.total_work_items / td.active_aiv_cores;
    td.remainder_cores = td.total_work_items % td.active_aiv_cores;
    // In 2D mode each tile processes single-head slices -> compute UB for 1 head slice
    td.tile_tokens = 1U;
    const uint32_t elem_b = dtype_size_bytes(params.dtype);
    const uint32_t head_slice_b = align_up(params.head_dim * elem_b, kAscendAlignBytes);
    const uint32_t queue_b = buffer_num * (4U * head_slice_b);  // inHead, cos, sin, outHead
    const uint32_t scratch_b = 7U * align_up(params.head_dim * 4U, kAscendAlignBytes);
    res.estimated_ub_bytes = queue_b + scratch_b;
  } else {
    td.total_work_items = params.num_tokens;
    td.active_aiv_cores = std::min(params.total_aiv_cores, td.total_work_items);
    td.base_items_per_core = td.total_work_items / td.active_aiv_cores;
    td.remainder_cores = td.total_work_items % td.active_aiv_cores;

    const uint32_t max_tokens_per_core = td.base_items_per_core + (td.remainder_cores > 0 ? 1U : 0U);
    uint32_t best_tile = 1U;
    uint32_t best_ub = estimate_fusion_ub_bytes(1U, params.num_q_heads, params.num_kv_heads,
                                                params.head_dim, params.dtype, buffer_num,
                                                params.enable_qk_norm, params.enable_qkv_bias);
    if (best_ub > kSafeUbBudgetBytes) {
      // Fall back to single-buffer if a huge hidden config exceeds 176KB with Double Buffer
      td.buffer_num = 1U;
      td.use_double_buffer = 0U;
      best_ub = estimate_fusion_ub_bytes(1U, params.num_q_heads, params.num_kv_heads,
                                         params.head_dim, params.dtype, 1U, params.enable_qk_norm,
                                         params.enable_qkv_bias);
      if (best_ub > kSafeUbBudgetBytes) {
        res.error_message = "Single-token tile exceeds Ascend 910B safe UB budget (176 KB); "
                            "switch to head-sliced inner loop";
        res.estimated_ub_bytes = best_ub;
        return res;
      }
    } else {
      // Maximize tile_tokens within safe 176 KB UB budget (capped at max_tokens_per_core & 16)
      const uint32_t upper = std::min(max_tokens_per_core, 16U);
      for (uint32_t cand = 2U; cand <= upper; ++cand) {
        const uint32_t ub = estimate_fusion_ub_bytes(
            cand, params.num_q_heads, params.num_kv_heads, params.head_dim, params.dtype,
            td.buffer_num, params.enable_qk_norm, params.enable_qkv_bias);
        if (ub <= kSafeUbBudgetBytes) {
          best_tile = cand;
          best_ub = ub;
        } else {
          break;
        }
      }
    }
    td.tile_tokens = best_tile;
    res.estimated_ub_bytes = best_ub;
  }

  res.valid = true;
  res.tiling = td;
  return res;
}

AddRMSNormTilingData ComputeAddRMSNormTiling(uint32_t num_tokens,
                                             uint32_t hidden_size,
                                             uint32_t total_aiv_cores,
                                             float rms_eps,
                                             DType dtype,
                                             bool use_double_buffer) {
  AddRMSNormTilingData td{};
  td.num_tokens = num_tokens;
  td.hidden_size = hidden_size;
  td.total_aiv_cores = total_aiv_cores;
  td.active_aiv_cores = std::max(1U, std::min(num_tokens, total_aiv_cores));
  td.base_tokens_per_core = num_tokens / td.active_aiv_cores;
  td.remainder_cores = num_tokens % td.active_aiv_cores;
  td.buffer_num = use_double_buffer ? 2U : 1U;
  td.rms_eps = rms_eps;
  td.dtype = dtype;

  // UB budget per token: inX + inRes + outNorm + outRes (4 * H * elem_b * buffer_num) + FP32 scratch
  const uint32_t elem_b = dtype_size_bytes(dtype);
  const uint32_t row_b = align_up(hidden_size * elem_b, kAscendAlignBytes);
  const uint32_t scratch_b = 3U * align_up(hidden_size * 4U, kAscendAlignBytes);  // x, res, weight
  const uint32_t per_tok_q = td.buffer_num * 4U * row_b;
  if (per_tok_q + scratch_b <= kSafeUbBudgetBytes && per_tok_q > 0) {
    td.tile_tokens = std::max(1U, std::min(8U, (kSafeUbBudgetBytes - scratch_b) / per_tok_q));
  } else {
    td.tile_tokens = 1U;
  }
  return td;
}

}  // namespace ascendkv
