#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "ascendkv/kv_contract.h"

namespace ascendkv {

/// Physical bandwidth budget parameters for Overlap Admission Control:
///   T_dma(L+1) = dma_launch_overhead_us * N_runs + (N_miss * block_bytes) / BW_h2d <= T_compute(L)
struct OverlapBudgetConfig {
  double h2d_bandwidth_gbps = 24.0;
  double dma_launch_overhead_us = 6.0;
  size_t block_bytes = 64U * 1024U;
  double safety_factor = 0.90;  // Keep 10% headroom against PCIe jitter
};

/// Manages logical-to-physical KV residency, LRU hotness, prefix-safe pin_count,
/// Epoch-gated async reclamation (zero Use-After-Evict), and Overlap Admission Control.
class ResidencyManager {
 public:
  explicit ResidencyManager(const OverlapBudgetConfig& budget_cfg = {});

  /// Register a logical KV block initially resident in `tier` at `physical_block_id`.
  bool RegisterBlock(uint64_t logical_block_id,
                     uint32_t layer_id,
                     StorageTier tier,
                     int32_t physical_block_id,
                     uint64_t content_hash = 0);

  /// Remove a block descriptor completely (only allowed if unpinned & epoch-safe).
  bool UnregisterBlock(uint64_t logical_block_id);

  /// Pin a logical block so it cannot be evicted while referenced by compute/prefix sharing.
  bool PinBlock(uint64_t logical_block_id);

  /// Unpin a logical block while deferring eviction eligibility until `compute_submit_epoch`
  /// has actually completed on NPU (prevents Async Use-After-Evict hazard).
  bool UnpinAfterEpoch(uint64_t logical_block_id, uint64_t compute_submit_epoch);

  /// Advance the monotonic completed compute epoch (updated via non-blocking QueryEvent).
  void AdvanceCompletedComputeEpoch(uint64_t completed_epoch);
  uint64_t CompletedComputeEpoch() const {
    return completed_compute_epoch_.load(std::memory_order_acquire);
  }

  /// State transition helpers called by DualStreamScheduler.
  bool BeginPrefetch(uint64_t logical_block_id, int32_t reserved_hbm_block_id);
  bool CompletePrefetch(uint64_t logical_block_id);

  bool BeginEviction(uint64_t logical_block_id, StorageTier target_tier, int32_t target_block_id);
  bool CompleteEviction(uint64_t logical_block_id, int32_t* out_freed_hbm_block);

  /// Select up to `max_victims` cold HBM-resident blocks that are strictly safe to evict:
  ///   state == HBM_RESIDENT && pin_count == 0 && completed_compute_epoch >= release_after_epoch.
  std::vector<uint64_t> SelectEvictionVictims(size_t max_victims) const;

  /// Compute maximum number of cold blocks admissible for layer-pipelined prefetch
  /// without stalling the compute stream.
  uint32_t ComputeMaxPrefetchBlocks(double layer_compute_us, uint32_t estimated_runs = 1) const;

  /// Snapshot inspection (thread-safe copy of scalar metadata).
  struct BlockSnapshot {
    uint64_t logical_block_id = 0;
    uint32_t layer_id = 0;
    int32_t hbm_block_id = kInvalidBlockId;
    int32_t host_block_id = kInvalidBlockId;
    int32_t remote_block_id = kInvalidBlockId;
    StorageTier residency_tier = StorageTier::HBM;
    BlockState state = BlockState::FREE;
    uint32_t pin_count = 0;
    uint64_t last_access_epoch = 0;
    uint64_t release_after_epoch = 0;
    bool evictable_now = false;
  };

  bool GetSnapshot(uint64_t logical_block_id, BlockSnapshot& out) const;
  size_t CountByState(BlockState state) const;
  size_t TotalRegistered() const;

 private:
  bool IsEvictableLocked(const BlockDescriptor& desc, uint64_t completed_epoch) const;

  OverlapBudgetConfig budget_cfg_;
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, std::unique_ptr<BlockDescriptor>> table_;
  std::atomic<uint64_t> access_clock_{1};
  std::atomic<uint64_t> completed_compute_epoch_{0};
};

}  // namespace ascendkv
