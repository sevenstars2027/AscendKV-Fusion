#pragma once

#include <cstddef>
#include <cstdint>

#if !defined(__CCE_KT_TEST__) && !defined(__DAVINCI__)
#include <atomic>
#include <vector>
#endif

namespace ascendkv {

// ============================================================================
// Shared Physical Metadata Contract between Ascend C Kernels & C++20 Runtime
// ============================================================================
// NOTE: Structs in the "Device-Shared POD" section are strictly standard-layout
// POD types so they can be copied verbatim across Host <-> Ascend AI Core GM
// and passed directly into Ascend C TilingData / Kernel args.

/// Residency and transition state machine of a single logical KV block.
enum class BlockState : uint8_t {
  FREE = 0,           // Unallocated or safely reclaimed after device fence
  HBM_RESIDENT = 1,   // Valid data resident in Device HBM pool
  HOST_PINNED = 2,    // Evicted/offloaded to Host Pinned DRAM pool
  REMOTE_POOLED = 3,  // Offloaded to 3rd-tier remote memory pool (UnifiedBus / UB sim)
  PREFETCHING = 4,    // In-flight H2D/R2D async transfer into reserved HBM slot
  EVICTING = 5,       // In-flight D2H/D2R async offload from HBM slot
};

/// Physical memory layout of Paged KV-Cache blocks in HBM / Host pools.
/// NHD keeps all KV heads of a single token contiguous (e.g. 4*128*2B = 1024B
/// or 8*128*2B = 2048B), maximizing Ascend 910B MTE3 burst write efficiency.
enum class KVLayout : uint8_t {
  NHD = 0,  // [num_blocks, block_size, num_kv_heads, head_dim] (Recommended)
  HND = 1,  // [num_blocks, num_kv_heads, block_size, head_dim] (Ablation baseline)
};

/// Hierarchical memory tiers matching Single-Node HBM+Host -> UnifiedBus SuperNode.
enum class StorageTier : uint8_t {
  HBM = 0,            // Tier 0: Local Ascend 910B HBM (~1.2-1.6 TB/s)
  HOST_PINNED = 1,    // Tier 1: Host Pinned DRAM over PCIe (~24-50 GB/s)
  REMOTE_UB_SIM = 2,  // Tier 2: Simulated UnifiedBus / Remote Pooled Memory
};

/// Element data type supported by Ascend C Vector kernels.
enum class DType : uint8_t {
  FP16 = 0,
  BF16 = 1,
  FP32 = 2,
};

/// Multi-core tiling mode for FusedQKNormRoPEKVWrite on Ascend 910B AIV cores.
/// - PREFILL_1D_TOKEN: shard across num_tokens when num_tokens >= active_aiv_cores
/// - DECODE_2D_TOKEN_HEAD: shard across (token, head) to saturate all 40/48 AIV cores
///   even at tiny Decode batch sizes (e.g., batch = 1..16).
enum class TilingMode : uint8_t {
  PREFILL_1D_TOKEN = 0,
  DECODE_2D_TOKEN_HEAD = 1,
};

inline constexpr uint32_t kAscendAlignBytes = 32U;
inline constexpr uint32_t kAscend910BUbBytes = 192U * 1024U;  // 192 KB per AIV on 910B (A2)
inline constexpr int32_t kInvalidBlockId = -1;
inline constexpr int32_t kInvalidSlot = -1;

/// Device-shared physical block table & slot mapping contract.
/// Runtime maintains ping-pong device copies updated asynchronously on transfer_stream
/// so compute_stream always observes a race-free snapshot gated by version_epoch.
struct PagedKVBlockTable {
  int32_t* d_block_tables;   // [batch_size, max_blocks_per_seq] logical -> physical HBM block ID
  int32_t* d_slot_mapping;   // [num_tokens] physical slot offset = block_id * block_size + off
  uint32_t block_size;       // Tokens per block (e.g. 16, 32, 64, 128)
  uint32_t max_blocks_per_seq;
  uint32_t num_layers;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  KVLayout kv_layout;
  uint8_t reserved[3];
  uint64_t version_epoch;    // Monotonic snapshot epoch paired with transfer_stream event
};

/// Host-to-Device TilingData for primary operator: FusedQKNormRoPEKVWrite.
/// Supports both Qwen3 (enable_qk_norm=1, enable_qkv_bias=0) and
/// Qwen2.5 (enable_qk_norm=0, enable_qkv_bias=1) via a single unified kernel ABI.
struct FusionTilingData {
  uint32_t num_tokens;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t block_size;
  uint32_t num_blocks;

  uint32_t total_aiv_cores;      // e.g. 40 (910B3) or 48 (910B1/B2)
  uint32_t active_aiv_cores;     // <= total_aiv_cores actually launched
  uint32_t tile_tokens;          // Tokens processed per UB pipeline iteration
  uint32_t buffer_num;           // 1 (v1/v2) or 2 (v3/v4 Double Buffer)

  // Dynamic 1D / 2D work partitioning parameters (handles non-divisible remainder)
  uint32_t total_work_items;     // num_tokens (1D) or num_tokens * (num_q_heads + 2*num_kv_heads) (2D)
  uint32_t base_items_per_core;  // total_work_items / active_aiv_cores
  uint32_t remainder_cores;      // total_work_items % active_aiv_cores (first R cores take +1 item)

  float rms_eps;                 // e.g. 1e-6f
  DType dtype;
  KVLayout kv_layout;
  TilingMode tiling_mode;
  uint8_t enable_qk_norm;        // 1 for Qwen3, 0 for Qwen2.5
  uint8_t enable_qkv_bias;       // 1 for Qwen2.5, 0 for Qwen3
  uint8_t use_double_buffer;     // 0 for v1/v2, 1 for v3/v4
  uint8_t reserved[2];
};

/// Host-to-Device TilingData for companion Pre-QKV operator: FusedAddRMSNorm.
struct AddRMSNormTilingData {
  uint32_t num_tokens;
  uint32_t hidden_size;
  uint32_t total_aiv_cores;
  uint32_t active_aiv_cores;
  uint32_t tile_tokens;
  uint32_t base_tokens_per_core;
  uint32_t remainder_cores;
  uint32_t buffer_num;
  float rms_eps;
  DType dtype;
  uint8_t reserved[3];
};

// ============================================================================
// Compile-time / Host & Device Geometry Helpers
// ============================================================================

constexpr uint32_t dtype_size_bytes(DType dtype) {
  return (dtype == DType::FP32) ? 4U : 2U;
}

constexpr uint32_t align_up(uint32_t value, uint32_t alignment) {
  return (value + alignment - 1U) / alignment * alignment;
}

/// Bytes occupied by ONE KV block (K + V combined) for a single Transformer layer.
constexpr size_t kv_block_bytes(uint32_t block_size,
                                uint32_t num_kv_heads,
                                uint32_t head_dim,
                                DType dtype,
                                bool include_both_k_and_v = true) {
  const size_t per_tensor =
      static_cast<size_t>(block_size) * num_kv_heads * head_dim * dtype_size_bytes(dtype);
  return include_both_k_and_v ? (per_tensor * 2U) : per_tensor;
}

/// Element offset within K-cache or V-cache tensor for a given (block_id, block_offset, kv_head).
constexpr size_t kv_cache_head_offset(uint32_t block_id,
                                      uint32_t block_offset,
                                      uint32_t kv_head_idx,
                                      uint32_t block_size,
                                      uint32_t num_kv_heads,
                                      uint32_t head_dim,
                                      KVLayout layout) {
  if (layout == KVLayout::NHD) {
    // [num_blocks, block_size, num_kv_heads, head_dim]
    return (((static_cast<size_t>(block_id) * block_size + block_offset) * num_kv_heads) +
            kv_head_idx) *
           head_dim;
  }
  // HND: [num_blocks, num_kv_heads, block_size, head_dim]
  return (((static_cast<size_t>(block_id) * num_kv_heads + kv_head_idx) * block_size) +
          block_offset) *
         head_dim;
}

/// Exact UB footprint calculation for FusedQKNormRoPEKVWrite (single AIV core, FP32 compute path).
/// Guarantees strict compliance with Ascend 910B 192 KB UB limit.
constexpr uint32_t estimate_fusion_ub_bytes(uint32_t tile_tokens,
                                            uint32_t num_q_heads,
                                            uint32_t num_kv_heads,
                                            uint32_t head_dim,
                                            DType dtype,
                                            uint32_t buffer_num,
                                            bool enable_qk_norm,
                                            bool enable_qkv_bias) {
  const uint32_t elem_b = dtype_size_bytes(dtype);
  const uint32_t total_heads = num_q_heads + 2U * num_kv_heads;

  // Input/Output Queues (multiplied by buffer_num for Double Buffer):
  // - inQkv:  tile_tokens * total_heads * head_dim * elem_b
  // - inCos:  tile_tokens * head_dim * elem_b
  // - inSin:  tile_tokens * head_dim * elem_b
  // - outQ:   tile_tokens * num_q_heads * head_dim * elem_b
  // - outK:   tile_tokens * num_kv_heads * head_dim * elem_b
  // - outV:   tile_tokens * num_kv_heads * head_dim * elem_b
  const uint32_t qkv_tile_b = align_up(tile_tokens * total_heads * head_dim * elem_b, kAscendAlignBytes);
  const uint32_t cos_sin_b = 2U * align_up(tile_tokens * head_dim * elem_b, kAscendAlignBytes);
  const uint32_t out_qkv_b = qkv_tile_b;
  const uint32_t queue_bytes = buffer_num * (qkv_tile_b + cos_sin_b + out_qkv_b);

  // Resident TBufs (FP32 compute scratchpad for 1 head / token slice + weights):
  // - FP32 compute buffers: x_fp32, tmp_fp32, cos_fp32, sin_fp32, sq_fp32 (5 * head_dim * 4B)
  const uint32_t fp32_scratch_b = 5U * align_up(head_dim * 4U, kAscendAlignBytes);
  const uint32_t norm_weight_b =
      enable_qk_norm ? (2U * align_up(head_dim * 4U, kAscendAlignBytes)) : 0U;
  const uint32_t bias_b =
      enable_qkv_bias ? align_up(total_heads * head_dim * elem_b, kAscendAlignBytes) : 0U;

  return queue_bytes + fp32_scratch_b + norm_weight_b + bias_b;
}

#if !defined(__CCE_KT_TEST__) && !defined(__DAVINCI__)

// ============================================================================
// Host-Only Runtime Metadata & Async Transfer Descriptors (C++20)
// ============================================================================

struct BlockDescriptor {
  uint64_t logical_block_id = 0;
  uint32_t layer_id = 0;
  int32_t hbm_block_id = kInvalidBlockId;
  int32_t host_block_id = kInvalidBlockId;
  int32_t remote_block_id = kInvalidBlockId;
  StorageTier residency_tier = StorageTier::HBM;
  BlockState state = BlockState::FREE;

  // Concurrency & Async-Hazard Safety:
  // A block can be evicted ONLY when pin_count == 0 AND
  // completed_compute_epoch >= release_after_epoch.
  std::atomic<uint32_t> pin_count{0};
  uint64_t last_access_epoch = 0;
  uint64_t release_after_epoch = 0;
  uint64_t content_hash = 0;  // Optional prefix-cache deduplication key

  BlockDescriptor() = default;
  BlockDescriptor(const BlockDescriptor&) = delete;
  BlockDescriptor& operator=(const BlockDescriptor&) = delete;
};

struct BlockTransferItem {
  uint64_t logical_block_id = 0;
  int32_t src_block_id = kInvalidBlockId;
  int32_t dst_block_id = kInvalidBlockId;
  StorageTier src_tier = StorageTier::HOST_PINNED;
  StorageTier dst_tier = StorageTier::HBM;
};

/// Result of Contiguous Run Coalescing: adjacent (src, dst) physical blocks merged
/// into a single bulk aclrtMemcpyAsync call to eliminate small-packet DMA launch overhead.
struct CoalescedTransferRun {
  int32_t src_start_block = kInvalidBlockId;
  int32_t dst_start_block = kInvalidBlockId;
  uint32_t block_count = 0;
  StorageTier src_tier = StorageTier::HOST_PINNED;
  StorageTier dst_tier = StorageTier::HBM;
  std::vector<uint64_t> logical_block_ids;
};

#endif  // !__CCE_KT_TEST__ && !__DAVINCI__

}  // namespace ascendkv
