#include "ascendkv/async_scheduler.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ascendkv {
namespace {

MemcpyKind ResolveMemcpyKind(StorageTier src, StorageTier dst) {
  if (src == StorageTier::HOST_PINNED && dst == StorageTier::HBM) {
    return MemcpyKind::H2D;
  }
  if (src == StorageTier::HBM && dst == StorageTier::HOST_PINNED) {
    return MemcpyKind::D2H;
  }
  if (src == StorageTier::REMOTE_UB_SIM && dst == StorageTier::HBM) {
    return MemcpyKind::R2D;
  }
  if (src == StorageTier::HBM && dst == StorageTier::REMOTE_UB_SIM) {
    return MemcpyKind::D2R;
  }
  if (src == StorageTier::HBM && dst == StorageTier::HBM) {
    return MemcpyKind::D2D;
  }
  return MemcpyKind::H2H;
}

}  // namespace

DualStreamScheduler::DualStreamScheduler(AclBackend* backend,
                                         TieredBlockAllocator* allocator,
                                         ResidencyManager* residency,
                                         const SchedulerConfig& config)
    : backend_(backend), allocator_(allocator), residency_(residency), config_(config) {
  if (backend_ == nullptr || allocator_ == nullptr || residency_ == nullptr) {
    throw std::invalid_argument("DualStreamScheduler requires non-null backend/allocator/residency");
  }
  compute_stream_ = backend_->CreateStream("compute_stream");
  transfer_stream_ = backend_->CreateStream("transfer_stream");

  block_table_elems_ =
      static_cast<size_t>(config_.max_batch_size) * static_cast<size_t>(config_.max_blocks_per_seq);
  block_table_bytes_ = block_table_elems_ * sizeof(int32_t);
  for (int i = 0; i < 2; ++i) {
    d_block_tables_[i] =
        static_cast<int32_t*>(backend_->AllocateTierMemory(StorageTier::HBM, block_table_bytes_));
    h_block_tables_staging_[i] = static_cast<int32_t*>(
        backend_->AllocateTierMemory(StorageTier::HOST_PINNED, block_table_bytes_));
    if (h_block_tables_staging_[i] != nullptr) {
      std::fill_n(h_block_tables_staging_[i], block_table_elems_, kInvalidBlockId);
    }
  }
  prefetch_event_ring_.reserve(kPrefetchEventRingSize);
  for (size_t i = 0; i < kPrefetchEventRingSize; ++i) {
    prefetch_event_ring_.push_back(backend_->CreateEvent());
  }
}

DualStreamScheduler::~DualStreamScheduler() {
  SynchronizeAll();

  {
    std::lock_guard<std::mutex> lock(mu_);
    for (EventHandle ev : free_events_) {
      backend_->DestroyEvent(ev);
    }
    free_events_.clear();
    for (EventHandle ev : prefetch_event_ring_) {
      backend_->DestroyEvent(ev);
    }
    prefetch_event_ring_.clear();
  }

  for (int i = 0; i < 2; ++i) {
    if (d_block_tables_[i] != nullptr) {
      backend_->FreeTierMemory(StorageTier::HBM, d_block_tables_[i]);
      d_block_tables_[i] = nullptr;
    }
    if (h_block_tables_staging_[i] != nullptr) {
      backend_->FreeTierMemory(StorageTier::HOST_PINNED, h_block_tables_staging_[i]);
      h_block_tables_staging_[i] = nullptr;
    }
  }

  if (compute_stream_ != nullptr) {
    backend_->DestroyStream(compute_stream_);
    compute_stream_ = nullptr;
  }
  if (transfer_stream_ != nullptr) {
    backend_->DestroyStream(transfer_stream_);
    transfer_stream_ = nullptr;
  }
}

std::vector<CoalescedTransferRun> DualStreamScheduler::CoalesceTransfers(
    std::vector<BlockTransferItem> items) {
  if (items.empty()) {
    return {};
  }

  std::sort(items.begin(), items.end(), [](const BlockTransferItem& a, const BlockTransferItem& b) {
    if (a.src_tier != b.src_tier) {
      return static_cast<uint8_t>(a.src_tier) < static_cast<uint8_t>(b.src_tier);
    }
    if (a.dst_tier != b.dst_tier) {
      return static_cast<uint8_t>(a.dst_tier) < static_cast<uint8_t>(b.dst_tier);
    }
    if (a.src_block_id != b.src_block_id) {
      return a.src_block_id < b.src_block_id;
    }
    return a.dst_block_id < b.dst_block_id;
  });

  std::vector<CoalescedTransferRun> runs;
  runs.reserve(items.size());

  for (const auto& item : items) {
    const bool can_merge = !runs.empty() && runs.back().src_tier == item.src_tier &&
                           runs.back().dst_tier == item.dst_tier &&
                           (runs.back().src_start_block +
                                static_cast<int32_t>(runs.back().block_count) ==
                            item.src_block_id) &&
                           (runs.back().dst_start_block +
                                static_cast<int32_t>(runs.back().block_count) ==
                            item.dst_block_id);
    if (can_merge) {
      runs.back().block_count += 1;
      runs.back().logical_block_ids.push_back(item.logical_block_id);
    } else {
      CoalescedTransferRun run;
      run.src_start_block = item.src_block_id;
      run.dst_start_block = item.dst_block_id;
      run.block_count = 1;
      run.src_tier = item.src_tier;
      run.dst_tier = item.dst_tier;
      run.logical_block_ids.push_back(item.logical_block_id);
      runs.push_back(std::move(run));
    }
  }
  return runs;
}

EventHandle DualStreamScheduler::AcquireEvent() {
  std::lock_guard<std::mutex> lock(mu_);
  if (!free_events_.empty()) {
    EventHandle ev = free_events_.back();
    free_events_.pop_back();
    return ev;
  }
  return backend_->CreateEvent();
}

void DualStreamScheduler::ReleaseEvent(EventHandle ev) {
  if (ev == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  free_events_.push_back(ev);
}

void DualStreamScheduler::IssueAsyncTableUpdate(const std::vector<int32_t>& host_table) {
  const uint32_t next_idx = 1U - active_table_idx_.load(std::memory_order_acquire);
  const size_t copy_elems = std::min(host_table.size(), block_table_elems_);
  if (copy_elems > 0 && h_block_tables_staging_[next_idx] != nullptr) {
    std::memcpy(h_block_tables_staging_[next_idx], host_table.data(), copy_elems * sizeof(int32_t));
    backend_->MemcpyAsync(d_block_tables_[next_idx], h_block_tables_staging_[next_idx],
                          copy_elems * sizeof(int32_t), MemcpyKind::H2D, transfer_stream_);
  }
  active_table_idx_.store(next_idx, std::memory_order_release);
  table_version_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

uint32_t DualStreamScheduler::EvictBlocksAsync(const std::vector<uint64_t>& logical_block_ids,
                                               StorageTier target_tier) {
  if (logical_block_ids.empty() || target_tier == StorageTier::HBM) {
    return 0;
  }
  PollCompletions();

  std::vector<uint64_t> evictable_ids;
  evictable_ids.reserve(logical_block_ids.size());
  for (uint64_t lid : logical_block_ids) {
    ResidencyManager::BlockSnapshot snap;
    if (residency_->GetSnapshot(lid, snap) && snap.evictable_now) {
      evictable_ids.push_back(lid);
    }
  }
  if (evictable_ids.empty()) {
    return 0;
  }

  // Reserve contiguous target tier slots for coalesced D2H / D2R offload
  std::vector<int32_t> target_slots;
  if (!allocator_->AllocateContiguous(target_tier, static_cast<uint32_t>(evictable_ids.size()),
                                      target_slots)) {
    return 0;
  }

  std::vector<BlockTransferItem> items;
  std::vector<uint64_t> started_ids;
  items.reserve(evictable_ids.size());
  started_ids.reserve(evictable_ids.size());

  for (size_t i = 0; i < evictable_ids.size(); ++i) {
    ResidencyManager::BlockSnapshot snap;
    if (!residency_->GetSnapshot(evictable_ids[i], snap) ||
        !residency_->BeginEviction(evictable_ids[i], target_tier, target_slots[i])) {
      allocator_->Free(target_tier, target_slots[i]);
      continue;
    }
    BlockTransferItem item;
    item.logical_block_id = evictable_ids[i];
    item.src_block_id = snap.hbm_block_id;
    item.dst_block_id = target_slots[i];
    item.src_tier = StorageTier::HBM;
    item.dst_tier = target_tier;
    items.push_back(item);
    started_ids.push_back(evictable_ids[i]);
  }

  if (items.empty()) {
    return 0;
  }

  const auto runs = CoalesceTransfers(std::move(items));
  const size_t block_bytes = allocator_->BlockBytes();
  for (const auto& run : runs) {
    void* src_ptr = allocator_->GetBlockPtr(run.src_tier, run.src_start_block);
    void* dst_ptr = allocator_->GetBlockPtr(run.dst_tier, run.dst_start_block);
    backend_->MemcpyAsync(dst_ptr, src_ptr, static_cast<size_t>(run.block_count) * block_bytes,
                          ResolveMemcpyKind(run.src_tier, run.dst_tier), transfer_stream_);
  }

  EventHandle ev = AcquireEvent();
  backend_->RecordEvent(ev, transfer_stream_);
  {
    std::lock_guard<std::mutex> lock(mu_);
    PendingTransferCompletion comp;
    comp.event = ev;
    comp.evicted_logical_ids = std::move(started_ids);
    pending_transfers_.push_back(std::move(comp));
  }
  return static_cast<uint32_t>(runs.size());
}

PrefetchPlanStats DualStreamScheduler::PrefetchAsync(
    const std::vector<uint64_t>& logical_block_ids,
    double compute_budget_us,
    const std::vector<int32_t>* updated_host_block_table) {
  PollCompletions();

  PrefetchPlanStats stats;
  stats.requested_blocks = static_cast<uint32_t>(logical_block_ids.size());
  stats.table_version_epoch = table_version_epoch_.load(std::memory_order_acquire);

  // 1. Identify cold blocks needing H2D / R2D prefetch
  struct ColdCandidate {
    uint64_t logical_id;
    StorageTier src_tier;
    int32_t src_block_id;
  };
  std::vector<ColdCandidate> cold_list;
  cold_list.reserve(logical_block_ids.size());

  for (uint64_t lid : logical_block_ids) {
    ResidencyManager::BlockSnapshot snap;
    if (!residency_->GetSnapshot(lid, snap)) {
      continue;
    }
    if (snap.state == BlockState::HBM_RESIDENT) {
      stats.already_in_hbm += 1;
      continue;
    }
    if (snap.state == BlockState::HOST_PINNED && snap.host_block_id != kInvalidBlockId) {
      cold_list.push_back({lid, StorageTier::HOST_PINNED, snap.host_block_id});
    } else if (snap.state == BlockState::REMOTE_POOLED && snap.remote_block_id != kInvalidBlockId) {
      cold_list.push_back({lid, StorageTier::REMOTE_UB_SIM, snap.remote_block_id});
    }
  }

  if (cold_list.empty()) {
    if (updated_host_block_table != nullptr) {
      IssueAsyncTableUpdate(*updated_host_block_table);
      EventHandle ev = nullptr;
      {
        std::lock_guard<std::mutex> lock(mu_);
        ev = prefetch_event_ring_[prefetch_event_cursor_++ % kPrefetchEventRingSize];
      }
      backend_->RecordEvent(ev, transfer_stream_);
      stats.ready_event = ev;
      stats.table_version_epoch = table_version_epoch_.load(std::memory_order_acquire);
    }
    return stats;
  }

  // 2. Apply Overlap Admission Controller budget if specified
  if (compute_budget_us > 0.0) {
    const uint32_t budget_blocks = residency_->ComputeMaxPrefetchBlocks(compute_budget_us, 1U);
    if (budget_blocks < cold_list.size()) {
      cold_list.resize(budget_blocks);
    }
  }
  if (cold_list.empty()) {
    return stats;
  }

  // Sort by (src_tier, src_block_id) BEFORE allocating contiguous HBM destination slots
  // so adjacent source blocks map directly onto adjacent destination HBM blocks!
  std::sort(cold_list.begin(), cold_list.end(),
            [](const ColdCandidate& a, const ColdCandidate& b) {
              if (a.src_tier != b.src_tier) {
                return static_cast<uint8_t>(a.src_tier) < static_cast<uint8_t>(b.src_tier);
              }
              return a.src_block_id < b.src_block_id;
            });

  // 3. Allocate contiguous HBM destination slots; evict safe LRU victims on demand if needed
  std::vector<int32_t> dst_hbm_slots;
  if (!allocator_->AllocateContiguous(StorageTier::HBM, static_cast<uint32_t>(cold_list.size()),
                                      dst_hbm_slots)) {
    const uint32_t free_now = allocator_->Pool(StorageTier::HBM)->FreeBlocksApprox();
    const size_t shortfall =
        (cold_list.size() > free_now) ? (cold_list.size() - free_now) : cold_list.size();
    const auto victims = residency_->SelectEvictionVictims(shortfall);
    if (!victims.empty()) {
      EvictBlocksAsync(victims, StorageTier::HOST_PINNED);
      // Drain eviction D2H on transfer_stream so HBM slots can be safely recycled
      backend_->SynchronizeStream(transfer_stream_);
      PollCompletions();
      stats.evicted_blocks = static_cast<uint32_t>(victims.size());
    }
    if (!allocator_->AllocateContiguous(StorageTier::HBM, static_cast<uint32_t>(cold_list.size()),
                                        dst_hbm_slots)) {
      // Partial admission with whatever HBM blocks are free
      const uint32_t avail = allocator_->Pool(StorageTier::HBM)->FreeBlocksApprox();
      if (avail == 0) {
        return stats;
      }
      cold_list.resize(avail);
      if (!allocator_->AllocateContiguous(StorageTier::HBM, avail, dst_hbm_slots)) {
        return stats;
      }
    }
  }

  // 4. Transition state to PREFETCHING & build coalesced transfer runs
  std::vector<BlockTransferItem> items;
  std::vector<uint64_t> prefetched_ids;
  items.reserve(cold_list.size());
  prefetched_ids.reserve(cold_list.size());

  for (size_t i = 0; i < cold_list.size(); ++i) {
    if (!residency_->BeginPrefetch(cold_list[i].logical_id, dst_hbm_slots[i])) {
      allocator_->Free(StorageTier::HBM, dst_hbm_slots[i]);
      continue;
    }
    BlockTransferItem item;
    item.logical_block_id = cold_list[i].logical_id;
    item.src_block_id = cold_list[i].src_block_id;
    item.dst_block_id = dst_hbm_slots[i];
    item.src_tier = cold_list[i].src_tier;
    item.dst_tier = StorageTier::HBM;
    items.push_back(item);
    prefetched_ids.push_back(cold_list[i].logical_id);
  }

  if (items.empty()) {
    return stats;
  }

  const auto runs = CoalesceTransfers(std::move(items));
  const size_t block_bytes = allocator_->BlockBytes();
  for (const auto& run : runs) {
    void* src_ptr = allocator_->GetBlockPtr(run.src_tier, run.src_start_block);
    void* dst_ptr = allocator_->GetBlockPtr(run.dst_tier, run.dst_start_block);
    backend_->MemcpyAsync(dst_ptr, src_ptr, static_cast<size_t>(run.block_count) * block_bytes,
                          ResolveMemcpyKind(run.src_tier, run.dst_tier), transfer_stream_);
  }

  // 5. Async update of Ping-Pong device block table on the SAME transfer_stream
  if (updated_host_block_table != nullptr) {
    IssueAsyncTableUpdate(*updated_host_block_table);
  }

  // 6. Record lightweight device-side completion event from dedicated prefetch ring
  //    (zero CPU wait, zero premature event recycling before caller calls StreamWaitEvent!)
  EventHandle ready_ev = nullptr;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ready_ev = prefetch_event_ring_[prefetch_event_cursor_++ % kPrefetchEventRingSize];
  }
  backend_->RecordEvent(ready_ev, transfer_stream_);

  // Internal completion tracking event (safely recycled by PollCompletions)
  EventHandle internal_ev = AcquireEvent();
  backend_->RecordEvent(internal_ev, transfer_stream_);

  {
    std::lock_guard<std::mutex> lock(mu_);
    PendingTransferCompletion comp;
    comp.event = internal_ev;
    comp.prefetched_logical_ids = std::move(prefetched_ids);
    pending_transfers_.push_back(std::move(comp));
  }

  stats.admitted_blocks = static_cast<uint32_t>(cold_list.size());
  stats.coalesced_dma_runs = static_cast<uint32_t>(runs.size());
  stats.ready_event = ready_ev;
  stats.table_version_epoch = table_version_epoch_.load(std::memory_order_acquire);
  return stats;
}

uint64_t DualStreamScheduler::SubmitLayerCompute(uint32_t layer_id,
                                                 EventHandle wait_event,
                                                 const std::vector<uint64_t>& used_logical_blocks,
                                                 double simulated_compute_us,
                                                 std::function<void()> kernel_fn) {
  PollCompletions();

  // 1. Pin all blocks referenced by this layer on host
  for (uint64_t lid : used_logical_blocks) {
    residency_->PinBlock(lid);
  }

  // 2. Device-side lightweight wait on transfer_stream prefetch completion (ZERO CPU stall)
  if (wait_event != nullptr) {
    backend_->StreamWaitEvent(compute_stream_, wait_event);
  }

  // 3. Dispatch layer compute kernel onto compute_stream
  const uint64_t submit_epoch = next_compute_epoch_.fetch_add(1, std::memory_order_acq_rel);
  const std::string label = "Layer_" + std::to_string(layer_id) + "_Compute";
  backend_->SubmitComputeTask(compute_stream_, label.c_str(), std::move(kernel_fn),
                              simulated_compute_us);

  // 4. Record completion fence event on compute_stream
  EventHandle done_ev = AcquireEvent();
  backend_->RecordEvent(done_ev, compute_stream_);
  {
    std::lock_guard<std::mutex> lock(mu_);
    pending_compute_fences_.push_back(PendingComputeFence{submit_epoch, done_ev});
  }

  // 5. Unpin blocks with deferred Epoch guard: blocks remain strictly non-evictable until
  //    `done_ev` signals that NPU compute_stream has actually finished reading them!
  for (uint64_t lid : used_logical_blocks) {
    residency_->UnpinAfterEpoch(lid, submit_epoch);
  }

  return submit_epoch;
}

uint64_t DualStreamScheduler::PollCompletions() {
  // Drain completed compute fences -> advance completed_compute_epoch
  uint64_t latest_completed_epoch = residency_->CompletedComputeEpoch();
  std::vector<EventHandle> recycle_events;
  std::vector<PendingTransferCompletion> done_transfers;

  {
    std::lock_guard<std::mutex> lock(mu_);
    while (!pending_compute_fences_.empty()) {
      auto& front = pending_compute_fences_.front();
      if (!backend_->QueryEvent(front.event)) {
        break;
      }
      latest_completed_epoch = std::max(latest_completed_epoch, front.epoch);
      recycle_events.push_back(front.event);
      pending_compute_fences_.pop_front();
    }

    while (!pending_transfers_.empty()) {
      auto& front = pending_transfers_.front();
      if (!backend_->QueryEvent(front.event)) {
        break;
      }
      done_transfers.push_back(std::move(front));
      pending_transfers_.pop_front();
    }
  }

  if (latest_completed_epoch > residency_->CompletedComputeEpoch()) {
    residency_->AdvanceCompletedComputeEpoch(latest_completed_epoch);
  }

  for (auto& tr : done_transfers) {
    for (uint64_t lid : tr.prefetched_logical_ids) {
      residency_->CompletePrefetch(lid);
    }
    for (uint64_t lid : tr.evicted_logical_ids) {
      int32_t freed_hbm = kInvalidBlockId;
      if (residency_->CompleteEviction(lid, &freed_hbm) && freed_hbm != kInvalidBlockId) {
        allocator_->Free(StorageTier::HBM, freed_hbm);
      }
    }
    // Note: ready_event may still be referenced by a StreamWaitEvent queued right after
    // PrefetchAsync, so we recycle events conservatively via SynchronizeAll or keep lightweight
    // reuse once transfers drain. Here QueryEvent==true guarantees transfer_stream passed it.
    recycle_events.push_back(tr.event);
  }

  for (EventHandle ev : recycle_events) {
    ReleaseEvent(ev);
  }
  return residency_->CompletedComputeEpoch();
}

void DualStreamScheduler::SynchronizeAll() {
  if (transfer_stream_ != nullptr) {
    backend_->SynchronizeStream(transfer_stream_);
  }
  if (compute_stream_ != nullptr) {
    backend_->SynchronizeStream(compute_stream_);
  }
  PollCompletions();
}

PagedKVBlockTable DualStreamScheduler::GetActiveBlockTable() const {
  PagedKVBlockTable tbl{};
  const uint32_t idx = active_table_idx_.load(std::memory_order_acquire);
  tbl.d_block_tables = d_block_tables_[idx];
  tbl.d_slot_mapping = nullptr;
  tbl.block_size = config_.block_size;
  tbl.max_blocks_per_seq = config_.max_blocks_per_seq;
  tbl.num_layers = config_.num_layers;
  tbl.num_kv_heads = config_.num_kv_heads;
  tbl.head_dim = config_.head_dim;
  tbl.kv_layout = config_.kv_layout;
  tbl.version_epoch = table_version_epoch_.load(std::memory_order_acquire);
  return tbl;
}

}  // namespace ascendkv
