#include <gtest/gtest.h>

#include <cstdint>

#include "tiling.h"

namespace ascendkv {
namespace {

TEST(TilingTest, Qwen3PrefillUses1DTokenTilingWithin910BUbBudget) {
  FusionKernelParams p;
  p.num_tokens = 4097;  // Deliberately non-divisible by 48 AIV cores
  p.num_q_heads = 32;
  p.num_kv_heads = 8;
  p.head_dim = 128;
  p.total_aiv_cores = 48;
  p.enable_qk_norm = true;
  p.enable_qkv_bias = false;
  p.use_double_buffer = true;

  auto res = ComputeFusionTiling(p);
  ASSERT_TRUE(res.valid) << res.error_message;
  EXPECT_EQ(res.tiling.tiling_mode, TilingMode::PREFILL_1D_TOKEN);
  EXPECT_EQ(res.tiling.active_aiv_cores, 48U);
  EXPECT_EQ(res.tiling.buffer_num, 2U);
  EXPECT_LE(res.estimated_ub_bytes, kAscend910BUbBytes);

  // Verify exact conservation of work items across all 48 cores
  uint32_t sum_items = 0;
  for (uint32_t c = 0; c < res.tiling.active_aiv_cores; ++c) {
    sum_items += res.tiling.base_items_per_core + (c < res.tiling.remainder_cores ? 1U : 0U);
  }
  EXPECT_EQ(sum_items, p.num_tokens);
}

TEST(TilingTest, Qwen3DecodeSmallBatchSwitchesTo2DAndSaturatesAllAivCores) {
  FusionKernelParams p;
  p.num_tokens = 4;  // Decode batch=4: naive 1D would waste 44/48 AIV cores!
  p.num_q_heads = 32;
  p.num_kv_heads = 8;
  p.head_dim = 128;
  p.total_aiv_cores = 48;
  p.enable_qk_norm = true;
  p.use_double_buffer = true;

  auto res = ComputeFusionTiling(p);
  ASSERT_TRUE(res.valid) << res.error_message;
  EXPECT_EQ(res.tiling.tiling_mode, TilingMode::DECODE_2D_TOKEN_HEAD);
  EXPECT_EQ(res.tiling.active_aiv_cores, 48U);  // 100% AIV utilization!
  EXPECT_EQ(res.tiling.total_work_items, 4U * (32U + 16U));
  EXPECT_EQ(res.tiling.base_items_per_core, 4U);
  EXPECT_EQ(res.tiling.remainder_cores, 0U);
  EXPECT_LE(res.estimated_ub_bytes, kAscend910BUbBytes);
}

TEST(TilingTest, Qwen25BiasModeAndNhdLayoutMath) {
  FusionKernelParams p;
  p.num_tokens = 1024;
  p.num_q_heads = 28;
  p.num_kv_heads = 4;  // GQA 7:1
  p.head_dim = 128;
  p.total_aiv_cores = 40;  // 910B3
  p.enable_qk_norm = false;
  p.enable_qkv_bias = true;
  p.kv_layout = KVLayout::NHD;
  p.use_double_buffer = true;

  auto res = ComputeFusionTiling(p);
  ASSERT_TRUE(res.valid) << res.error_message;
  EXPECT_EQ(res.tiling.active_aiv_cores, 40U);
  EXPECT_LE(res.estimated_ub_bytes, kAscend910BUbBytes);

  // Verify NHD contiguous 1 KB token slice for Qwen2.5-7B FP16
  EXPECT_EQ(kv_block_bytes(16, 4, 128, DType::FP16, true), 32U * 1024U);
  EXPECT_EQ(kv_block_bytes(16, 8, 128, DType::FP16, true), 64U * 1024U);
}

}  // namespace
}  // namespace ascendkv
