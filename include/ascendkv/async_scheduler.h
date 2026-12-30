#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <vector>

#include "ascendkv/acl_backend.h"
#include "ascendkv/kv_contract.h"
#include "ascendkv/residency_manager.h"
#include "ascendkv/tiered_allocator.h"

namespace ascendkv {

struct SchedulerConfig {
  uint32_t max_batch_size = 64;
  uint32_t max_blocks_per_seq = 512;
  uint32_t block_size = 16;
  uint32_t num_layers = 36;
  uint32_t num_kv_heads = 8;
  uint32_t head_dim = 128;
  KVLayout kv_layout = KVLayout::NHD;
};

struct PrefetchPlanStats {
  uint32_t requested_blocks = 0;
  uint32_t admitted_blocks = 0;
  uint32_t already_in_hbm = 0;
  uint32_t coalesced_dma_runs = 0;
  uint32_t evicted_blocks = 0;
  EventHandle ready_event = nullptr;
  uint64_t table_version_epoch = 0;
};

/// Dual-Stream Async Overlap Scheduler:
/// - Dedicated compute_stream and transfer_stream
/// - Contiguous Run Coalescing to collapse small 32KB/64KB transfers into bulk DMA bursts
/// - Ping-Pong Double-Buffered Device Block Tables updated asynchronously on transfer_stream
/// - Zero CPU blocking on the hot path (aclrtRecordEvent + aclrtStreamWaitEvent)
/// - Epoch-gated deferred eviction ensuring zero Use-After-Evict hazards
class DualStreamScheduler {
 public:
  DualStreamScheduler(AclBackend* backend,
                      TieredBlockAllocator* allocator,
                      ResidencyManager* residency,
                      const SchedulerConfig& config);
  ~DualStreamScheduler();

  DualStreamScheduler(const DualStreamScheduler&) = delete;
  DualStreamScheduler& operator=(const DualStreamScheduler&) = delete;

  /// Pure coalescing algorithm: groups adjacent (src_block, dst_block) pairs within
  /// the same (src_tier, dst_tier) into contiguous bulk DMA runs.
  static std::vector<CoalescedTransferRun> CoalesceTransfers(
      std::vector<BlockTransferItem> items);

  /// Asynchronously prefetch cold logical blocks into HBM on transfer_stream,
  /// bounded by Overlap Admission Control (`compute_budget_us <= 0` means unlimited).
  /// Updates the next Ping-Pong device block table asynchronously and returns a ready Event.
  PrefetchPlanStats PrefetchAsync(const std::vector<uint64_t>& logical_block_ids,
                                  double compute_budget_us = 0.0,
                                  const std::vector<int32_t>* updated_host_block_table = nullptr);

  /// Asynchronously offload cold HBM blocks to `target_tier` (HOST_PINNED or REMOTE_UB_SIM)
  /// on transfer_stream and schedule safe HBM slot reclamation.
  uint32_t EvictBlocksAsync(const std::vector<uint64_t>& logical_block_ids,
                            StorageTier target_tier = StorageTier::HOST_PINNED);

  /// Submit one layer's compute task on compute_stream:
  /// 1. Pins `used_logical_blocks` immediately on host
  /// 2. Inserts device-side StreamWaitEvent(wait_event) if wait_event != nullptr (zero CPU wait!)
  /// 3. Dispatches compute kernel on compute_stream
  /// 4. Records completion Epoch Event on compute_stream
  /// 5. Unpins blocks with deferred `release_after_epoch = submit_epoch`
  uint64_t SubmitLayerCompute(uint32_t layer_id,
                              EventHandle wait_event,
                              const std::vector<uint64_t>& used_logical_blocks,
                              double simulated_compute_us,
                              std::function<void()> kernel_fn = {});

  /// Non-blocking poll of completed compute/transfer events to advance completed epoch
  /// and reclaim freed HBM slots from finished evictions.
  uint64_t PollCompletions();

  /// Wait for both compute_stream and transfer_stream to drain completely.
  void SynchronizeAll();

  /// Current device-visible Ping-Pong PagedKVBlockTable snapshot.
  PagedKVBlockTable GetActiveBlockTable() const;

  StreamHandle ComputeStream() const { return compute_stream_; }
  StreamHandle TransferStream() const { return transfer_stream_; }

 private:
  struct PendingComputeFence {
    uint64_t epoch = 0;
    EventHandle event = nullptr;
  };

  struct PendingTransferCompletion {
    EventHandle event = nullptr;
    std::vector<uint64_t> prefetched_logical_ids;
    std::vector<uint64_t> evicted_logical_ids;
  };

  EventHandle AcquireEvent();
  void ReleaseEvent(EventHandle ev);
  void IssueAsyncTableUpdate(const std::vector<int32_t>& host_table);

  AclBackend* backend_ = nullptr;
  TieredBlockAllocator* allocator_ = nullptr;
  ResidencyManager* residency_ = nullptr;
  SchedulerConfig config_;

  StreamHandle compute_stream_ = nullptr;
  StreamHandle transfer_stream_ = nullptr;

  // Ping-pong double-buffered device block tables + host pinned staging buffers
  size_t block_table_elems_ = 0;
  size_t block_table_bytes_ = 0;
  int32_t* d_block_tables_[2] = {nullptr, nullptr};
  int32_t* h_block_tables_staging_[2] = {nullptr, nullptr};
  std::atomic<uint32_t> active_table_idx_{0};
  std::atomic<uint64_t> table_version_epoch_{0};
  std::atomic<uint64_t> next_compute_epoch_{1};

  static constexpr size_t kPrefetchEventRingSize = 64;

  std::mutex mu_;
  std::vector<EventHandle> free_events_;
  std::vector<EventHandle> prefetch_event_ring_;
  size_t prefetch_event_cursor_ = 0;
  std::deque<PendingComputeFence> pending_compute_fences_;
  std::deque<PendingTransferCompletion> pending_transfers_;
};

}  // namespace ascendkv
