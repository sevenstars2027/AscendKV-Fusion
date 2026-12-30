#include "ascendkv/residency_manager.h"

#include <algorithm>
#include <cmath>

namespace ascendkv {

ResidencyManager::ResidencyManager(const OverlapBudgetConfig& budget_cfg)
    : budget_cfg_(budget_cfg) {}

bool ResidencyManager::RegisterBlock(uint64_t logical_block_id,
                                     uint32_t layer_id,
                                     StorageTier tier,
                                     int32_t physical_block_id,
                                     uint64_t content_hash) {
  if (physical_block_id == kInvalidBlockId) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (table_.find(logical_block_id) != table_.end()) {
    return false;
  }
  auto desc = std::make_unique<BlockDescriptor>();
  desc->logical_block_id = logical_block_id;
  desc->layer_id = layer_id;
  desc->residency_tier = tier;
  desc->content_hash = content_hash;
  desc->last_access_epoch = access_clock_.fetch_add(1, std::memory_order_relaxed);
  desc->release_after_epoch = 0;

  switch (tier) {
    case StorageTier::HBM:
      desc->hbm_block_id = physical_block_id;
      desc->state = BlockState::HBM_RESIDENT;
      break;
    case StorageTier::HOST_PINNED:
      desc->host_block_id = physical_block_id;
      desc->state = BlockState::HOST_PINNED;
      break;
    case StorageTier::REMOTE_UB_SIM:
      desc->remote_block_id = physical_block_id;
      desc->state = BlockState::REMOTE_POOLED;
      break;
  }
  table_.emplace(logical_block_id, std::move(desc));
  return true;
}

bool ResidencyManager::UnregisterBlock(uint64_t logical_block_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  const uint64_t completed = completed_compute_epoch_.load(std::memory_order_acquire);
  if (it->second->pin_count.load(std::memory_order_acquire) > 0 ||
      completed < it->second->release_after_epoch) {
    return false;
  }
  table_.erase(it);
  return true;
}

bool ResidencyManager::PinBlock(uint64_t logical_block_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  it->second->pin_count.fetch_add(1, std::memory_order_acq_rel);
  it->second->last_access_epoch = access_clock_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool ResidencyManager::UnpinAfterEpoch(uint64_t logical_block_id, uint64_t compute_submit_epoch) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  auto& desc = *it->second;
  if (compute_submit_epoch > desc.release_after_epoch) {
    desc.release_after_epoch = compute_submit_epoch;
  }
  uint32_t current = desc.pin_count.load(std::memory_order_acquire);
  if (current == 0) {
    return false;
  }
  desc.pin_count.fetch_sub(1, std::memory_order_acq_rel);
  return true;
}

void ResidencyManager::AdvanceCompletedComputeEpoch(uint64_t completed_epoch) {
  uint64_t prev = completed_compute_epoch_.load(std::memory_order_acquire);
  while (completed_epoch > prev &&
         !completed_compute_epoch_.compare_exchange_weak(prev, completed_epoch,
                                                         std::memory_order_acq_rel,
                                                         std::memory_order_acquire)) {
  }
}

bool ResidencyManager::BeginPrefetch(uint64_t logical_block_id, int32_t reserved_hbm_block_id) {
  if (reserved_hbm_block_id == kInvalidBlockId) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  auto& desc = *it->second;
  if (desc.state != BlockState::HOST_PINNED && desc.state != BlockState::REMOTE_POOLED) {
    return false;
  }
  desc.hbm_block_id = reserved_hbm_block_id;
  desc.state = BlockState::PREFETCHING;
  desc.last_access_epoch = access_clock_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool ResidencyManager::CompletePrefetch(uint64_t logical_block_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  auto& desc = *it->second;
  if (desc.state != BlockState::PREFETCHING) {
    return false;
  }
  desc.residency_tier = StorageTier::HBM;
  desc.state = BlockState::HBM_RESIDENT;
  return true;
}

bool ResidencyManager::BeginEviction(uint64_t logical_block_id,
                                     StorageTier target_tier,
                                     int32_t target_block_id) {
  if (target_tier == StorageTier::HBM || target_block_id == kInvalidBlockId) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  auto& desc = *it->second;
  const uint64_t completed = completed_compute_epoch_.load(std::memory_order_acquire);
  if (!IsEvictableLocked(desc, completed)) {
    return false;
  }
  if (target_tier == StorageTier::HOST_PINNED) {
    desc.host_block_id = target_block_id;
  } else {
    desc.remote_block_id = target_block_id;
  }
  desc.residency_tier = target_tier;
  desc.state = BlockState::EVICTING;
  return true;
}

bool ResidencyManager::CompleteEviction(uint64_t logical_block_id, int32_t* out_freed_hbm_block) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  auto& desc = *it->second;
  if (desc.state != BlockState::EVICTING) {
    return false;
  }
  if (out_freed_hbm_block != nullptr) {
    *out_freed_hbm_block = desc.hbm_block_id;
  }
  desc.hbm_block_id = kInvalidBlockId;
  desc.state = (desc.residency_tier == StorageTier::HOST_PINNED) ? BlockState::HOST_PINNED
                                                                 : BlockState::REMOTE_POOLED;
  return true;
}

bool ResidencyManager::IsEvictableLocked(const BlockDescriptor& desc,
                                         uint64_t completed_epoch) const {
  return desc.state == BlockState::HBM_RESIDENT &&
         desc.pin_count.load(std::memory_order_acquire) == 0 &&
         completed_epoch >= desc.release_after_epoch;
}

std::vector<uint64_t> ResidencyManager::SelectEvictionVictims(size_t max_victims) const {
  std::vector<std::pair<uint64_t, uint64_t>> candidates;  // (last_access_epoch, logical_id)
  const uint64_t completed = completed_compute_epoch_.load(std::memory_order_acquire);
  {
    std::lock_guard<std::mutex> lock(mu_);
    candidates.reserve(table_.size());
    for (const auto& [logical_id, desc] : table_) {
      if (IsEvictableLocked(*desc, completed)) {
        candidates.emplace_back(desc->last_access_epoch, logical_id);
      }
    }
  }
  const size_t take = std::min(max_victims, candidates.size());
  if (take == 0) {
    return {};
  }
  std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(take),
                    candidates.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<uint64_t> victims;
  victims.reserve(take);
  for (size_t i = 0; i < take; ++i) {
    victims.push_back(candidates[i].second);
  }
  return victims;
}

uint32_t ResidencyManager::ComputeMaxPrefetchBlocks(double layer_compute_us,
                                                    uint32_t estimated_runs) const {
  if (layer_compute_us <= 0.0 || budget_cfg_.block_bytes == 0 ||
      budget_cfg_.h2d_bandwidth_gbps <= 0.0) {
    return 0;
  }
  const double effective_budget_us = layer_compute_us * budget_cfg_.safety_factor;
  const double launch_cost_us =
      static_cast<double>(estimated_runs) * budget_cfg_.dma_launch_overhead_us;
  if (effective_budget_us <= launch_cost_us) {
    return 0;
  }
  const double data_budget_us = effective_budget_us - launch_cost_us;
  // bytes_per_us = h2d_bandwidth_gbps * 1000.0
  const double max_bytes = data_budget_us * budget_cfg_.h2d_bandwidth_gbps * 1000.0;
  return static_cast<uint32_t>(std::floor(max_bytes / static_cast<double>(budget_cfg_.block_bytes)));
}

bool ResidencyManager::GetSnapshot(uint64_t logical_block_id, BlockSnapshot& out) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = table_.find(logical_block_id);
  if (it == table_.end()) {
    return false;
  }
  const auto& desc = *it->second;
  const uint64_t completed = completed_compute_epoch_.load(std::memory_order_acquire);
  out.logical_block_id = desc.logical_block_id;
  out.layer_id = desc.layer_id;
  out.hbm_block_id = desc.hbm_block_id;
  out.host_block_id = desc.host_block_id;
  out.remote_block_id = desc.remote_block_id;
  out.residency_tier = desc.residency_tier;
  out.state = desc.state;
  out.pin_count = desc.pin_count.load(std::memory_order_acquire);
  out.last_access_epoch = desc.last_access_epoch;
  out.release_after_epoch = desc.release_after_epoch;
  out.evictable_now = IsEvictableLocked(desc, completed);
  return true;
}

size_t ResidencyManager::CountByState(BlockState state) const {
  std::lock_guard<std::mutex> lock(mu_);
  size_t count = 0;
  for (const auto& kv : table_) {
    if (kv.second->state == state) {
      ++count;
    }
  }
  return count;
}

size_t ResidencyManager::TotalRegistered() const {
  std::lock_guard<std::mutex> lock(mu_);
  return table_.size();
}

}  // namespace ascendkv
