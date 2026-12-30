#pragma once

#include <cstdint>
#include <string>

#include "ascendkv/kv_contract.h"

namespace ascendkv {

struct FusionKernelParams {
  uint32_t num_tokens = 0;
  uint32_t num_q_heads = 32;      // Qwen3-8B default
  uint32_t num_kv_heads = 8;      // Qwen3-8B default (GQA 4:1)
  uint32_t head_dim = 128;
  uint32_t block_size = 16;
  uint32_t num_blocks = 1024;
  uint32_t total_aiv_cores = 48;  // 48 on 910B1/B2, 40 on 910B3
  float rms_eps = 1e-6f;
  DType dtype = DType::FP16;
  KVLayout kv_layout = KVLayout::NHD;
  bool enable_qk_norm = true;     // true for Qwen3, false for Qwen2.5
  bool enable_qkv_bias = false;   // true for Qwen2.5, false for Qwen3
  bool use_double_buffer = true;  // true for v3/v4, false for v1/v2
  bool force_1d_tiling = false;   // true to benchmark 1D vs 2D ablation in Decode
};

struct TilingPlanResult {
  bool valid = false;
  std::string error_message;
  FusionTilingData tiling{};
  uint32_t estimated_ub_bytes = 0;
  uint32_t ub_limit_bytes = kAscend910BUbBytes;
};

/// Host-side dynamic Tiling calculator for FusedQKNormRoPEKVWrite (v2/v3/v4).
/// - Guarantees strict compliance with Ascend 910B 192 KB UB limit (with compiler safety margin).
/// - Automatically selects PREFILL_1D_TOKEN vs DECODE_2D_TOKEN_HEAD to saturate all 40/48 AIVs.
/// - Handles arbitrary non-divisible num_tokens / head counts via remainder-core balancing.
TilingPlanResult ComputeFusionTiling(const FusionKernelParams& params);

/// Host-side Tiling calculator for companion Pre-QKV FusedAddRMSNorm.
AddRMSNormTilingData ComputeAddRMSNormTiling(uint32_t num_tokens,
                                             uint32_t hidden_size,
                                             uint32_t total_aiv_cores,
                                             float rms_eps,
                                             DType dtype,
                                             bool use_double_buffer);

}  // namespace ascendkv
