#include "ascendkv/tiered_allocator.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ascendkv {
namespace {

constexpr uint32_t kNullNodeIdx = 0xFFFFFFFFU;
constexpr size_t kTlsCacheCap = 32;
constexpr size_t kTlsRefillBatch = 16;

inline uint64_t PackTaggedHead(uint32_t tag, uint32_t idx) {
  return (static_cast<uint64_t>(tag) << 32U) | static_cast<uint64_t>(idx);
}

inline uint32_t UnpackTag(uint64_t packed) { return static_cast<uint32_t>(packed >> 32U); }
inline uint32_t UnpackIdx(uint64_t packed) { return static_cast<uint32_t>(packed & 0xFFFFFFFFU); }

std::atomic<uint64_t> g_next_pool_uid{1};

struct alignas(64) PoolShard {
  std::mutex mu;
  uint32_t range_begin = 0;
  uint32_t range_end = 0;
  // Kept descending at initialization so pop_back() yields ascending contiguous IDs.
  std::vector<int32_t> free_ids;
};

}  // namespace

struct FixedBlockPool::Impl {
  uint64_t pool_uid = 0;
  AllocatorPolicy policy = AllocatorPolicy::SHARDED_TLS_SLAB;
  uint32_t num_blocks = 0;
  std::atomic<uint32_t> in_use_blocks{0};

  // Policy 0: GLOBAL_MUTEX
  std::mutex global_mu;
  std::vector<int32_t> global_free;

  // Policy 1: LOCK_FREE_TAGGED (intrusive array stack, ABA-free via 32-bit version tag)
  std::vector<uint32_t> lf_next;
  std::atomic<uint64_t> lf_head{PackTaggedHead(0, kNullNodeIdx)};

  // Policy 2: SHARDED_TLS_SLAB
  uint32_t num_shards = 1;
  std::vector<std::unique_ptr<PoolShard>> shards;

  explicit Impl(uint32_t total_blocks, AllocatorPolicy p, uint32_t requested_shards)
      : pool_uid(g_next_pool_uid.fetch_add(1, std::memory_order_relaxed)),
        policy(p),
        num_blocks(total_blocks) {
    if (total_blocks == 0) {
      return;
    }

    if (policy == AllocatorPolicy::GLOBAL_MUTEX) {
      global_free.reserve(total_blocks);
      // Push descending so pop_back() hands out [0, 1, 2, ...] contiguously.
      for (uint32_t i = total_blocks; i > 0; --i) {
        global_free.push_back(static_cast<int32_t>(i - 1));
      }
    } else if (policy == AllocatorPolicy::LOCK_FREE_TAGGED) {
      lf_next.resize(total_blocks, kNullNodeIdx);
      for (uint32_t i = 0; i + 1 < total_blocks; ++i) {
        lf_next[i] = i + 1;
      }
      lf_head.store(PackTaggedHead(1, 0), std::memory_order_release);
    } else {
      num_shards = std::max(1U, std::min(requested_shards, total_blocks));
      shards.reserve(num_shards);
      const uint32_t base = total_blocks / num_shards;
      const uint32_t rem = total_blocks % num_shards;
      uint32_t cursor = 0;
      for (uint32_t s = 0; s < num_shards; ++s) {
        const uint32_t len = base + (s < rem ? 1U : 0U);
        auto shard = std::make_unique<PoolShard>();
        shard->range_begin = cursor;
        shard->range_end = cursor + len;
        shard->free_ids.reserve(len);
        for (uint32_t id = shard->range_end; id > shard->range_begin; --id) {
          shard->free_ids.push_back(static_cast<int32_t>(id - 1));
        }
        shards.push_back(std::move(shard));
        cursor += len;
      }
    }
  }

  uint32_t OwnerShardOf(int32_t block_id) const {
    const uint32_t id = static_cast<uint32_t>(block_id);
    // Binary search over shard boundaries (shards are few, typically <= 32)
    uint32_t lo = 0;
    uint32_t hi = num_shards;
    while (lo + 1 < hi) {
      const uint32_t mid = lo + (hi - lo) / 2U;
      if (id < shards[mid]->range_begin) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    return lo;
  }

  void ReturnBlocksToShards(const std::vector<int32_t>& blocks) {
    if (blocks.empty() || shards.empty()) {
      return;
    }
    // Group by owner shard to minimize lock acquisitions
    for (int32_t id : blocks) {
      const uint32_t s = OwnerShardOf(id);
      std::lock_guard<std::mutex> lock(shards[s]->mu);
      shards[s]->free_ids.push_back(id);
    }
  }

  bool PopBatchFromShards(size_t max_count, uint32_t preferred_shard, std::vector<int32_t>& out) {
    if (shards.empty()) {
      return false;
    }
    for (uint32_t offset = 0; offset < num_shards; ++offset) {
      auto& shard = *shards[(preferred_shard + offset) % num_shards];
      std::lock_guard<std::mutex> lock(shard.mu);
      if (shard.free_ids.empty()) {
        continue;
      }
      const size_t take = std::min(max_count, shard.free_ids.size());
      for (size_t i = 0; i < take; ++i) {
        out.push_back(shard.free_ids.back());
        shard.free_ids.pop_back();
      }
      return true;
    }
    return false;
  }

  struct TlsSlabEntry {
    std::weak_ptr<Impl> owner;
    std::vector<int32_t> blocks;

    ~TlsSlabEntry() {
      if (!blocks.empty()) {
        if (auto impl = owner.lock()) {
          impl->ReturnBlocksToShards(blocks);
        }
      }
    }
  };

  struct TlsSlabRegistry {
    std::unordered_map<uint64_t, TlsSlabEntry> entries;
  };

  static TlsSlabRegistry& GetTlsRegistry() {
    thread_local TlsSlabRegistry registry;
    return registry;
  }
};

namespace {

uint32_t PreferredShardForCurrentThread(uint32_t num_shards) {
  if (num_shards <= 1) {
    return 0;
  }
  const size_t h = std::hash<std::thread::id>{}(std::this_thread::get_id());
  return static_cast<uint32_t>(h % num_shards);
}

// Helper: extract a contiguous run of `count` elements from `free_ids` if possible.
bool ExtractContiguousRun(std::vector<int32_t>& free_ids,
                          uint32_t count,
                          std::vector<int32_t>& out) {
  if (free_ids.size() < count) {
    return false;
  }
  // Fast check: are the last `count` elements already contiguous ascending when popped?
  bool tail_contiguous = true;
  const size_t n = free_ids.size();
  for (uint32_t i = 1; i < count; ++i) {
    if (free_ids[n - 1 - i] != free_ids[n - i] + 1) {
      tail_contiguous = false;
      break;
    }
  }
  if (tail_contiguous) {
    for (uint32_t i = 0; i < count; ++i) {
      out.push_back(free_ids.back());
      free_ids.pop_back();
    }
    return true;
  }

  // Fallback: sort ascending to locate an exact contiguous run
  std::sort(free_ids.begin(), free_ids.end());
  size_t run_start = 0;
  size_t run_len = 1;
  for (size_t i = 1; i < free_ids.size(); ++i) {
    if (free_ids[i] == free_ids[i - 1] + 1) {
      ++run_len;
      if (run_len == count) {
        for (size_t k = 0; k < count; ++k) {
          out.push_back(free_ids[run_start + k]);
        }
        free_ids.erase(free_ids.begin() + static_cast<std::ptrdiff_t>(run_start),
                       free_ids.begin() + static_cast<std::ptrdiff_t>(run_start + count));
        // Restore descending order so future fast pops remain ascending
        std::reverse(free_ids.begin(), free_ids.end());
        return true;
      }
    } else {
      run_start = i;
      run_len = 1;
    }
  }
  std::reverse(free_ids.begin(), free_ids.end());
  return false;
}

}  // namespace

FixedBlockPool::FixedBlockPool(AclBackend* backend,
                               StorageTier tier,
                               uint32_t num_blocks,
                               size_t block_bytes,
                               AllocatorPolicy policy,
                               uint32_t num_shards)
    : backend_(backend),
      tier_(tier),
      policy_(policy),
      num_blocks_(num_blocks),
      block_bytes_(block_bytes),
      impl_(std::make_shared<Impl>(num_blocks, policy, num_shards)) {
  if (backend_ == nullptr) {
    throw std::invalid_argument("FixedBlockPool requires a non-null AclBackend");
  }
  if (num_blocks_ > 0 && block_bytes_ > 0) {
    base_ptr_ = backend_->AllocateTierMemory(tier_, static_cast<size_t>(num_blocks_) * block_bytes_);
    if (base_ptr_ == nullptr) {
      throw std::bad_alloc();
    }
  }
}

FixedBlockPool::~FixedBlockPool() {
  if (backend_ != nullptr && base_ptr_ != nullptr) {
    backend_->FreeTierMemory(tier_, base_ptr_);
    base_ptr_ = nullptr;
  }
}

int32_t FixedBlockPool::AllocateOne() {
  if (num_blocks_ == 0) {
    return kInvalidBlockId;
  }

  if (policy_ == AllocatorPolicy::GLOBAL_MUTEX) {
    std::lock_guard<std::mutex> lock(impl_->global_mu);
    if (impl_->global_free.empty()) {
      return kInvalidBlockId;
    }
    const int32_t id = impl_->global_free.back();
    impl_->global_free.pop_back();
    impl_->in_use_blocks.fetch_add(1, std::memory_order_relaxed);
    return id;
  }

  if (policy_ == AllocatorPolicy::LOCK_FREE_TAGGED) {
    uint64_t old_head = impl_->lf_head.load(std::memory_order_acquire);
    while (true) {
      const uint32_t idx = UnpackIdx(old_head);
      if (idx == kNullNodeIdx) {
        return kInvalidBlockId;
      }
      const uint32_t next_idx = impl_->lf_next[idx];
      const uint64_t new_head = PackTaggedHead(UnpackTag(old_head) + 1U, next_idx);
      if (impl_->lf_head.compare_exchange_weak(old_head, new_head, std::memory_order_acq_rel,
                                               std::memory_order_acquire)) {
        impl_->in_use_blocks.fetch_add(1, std::memory_order_relaxed);
        return static_cast<int32_t>(idx);
      }
    }
  }

  // Policy 2: SHARDED_TLS_SLAB
  auto& reg = Impl::GetTlsRegistry();
  auto& entry = reg.entries[impl_->pool_uid];
  if (entry.owner.expired()) {
    entry.owner = impl_;
    entry.blocks.clear();
    entry.blocks.reserve(kTlsCacheCap);
  }
  if (entry.blocks.empty()) {
    const uint32_t pref = PreferredShardForCurrentThread(impl_->num_shards);
    if (!impl_->PopBatchFromShards(kTlsRefillBatch, pref, entry.blocks)) {
      return kInvalidBlockId;
    }
    // Reverse so pop_back hands out ascending IDs
    std::reverse(entry.blocks.begin(), entry.blocks.end());
  }
  const int32_t id = entry.blocks.back();
  entry.blocks.pop_back();
  impl_->in_use_blocks.fetch_add(1, std::memory_order_relaxed);
  return id;
}

void FixedBlockPool::FreeOne(int32_t block_id) {
  if (block_id < 0 || static_cast<uint32_t>(block_id) >= num_blocks_) {
    return;
  }

  if (policy_ == AllocatorPolicy::GLOBAL_MUTEX) {
    std::lock_guard<std::mutex> lock(impl_->global_mu);
    impl_->global_free.push_back(block_id);
    impl_->in_use_blocks.fetch_sub(1, std::memory_order_relaxed);
    return;
  }

  if (policy_ == AllocatorPolicy::LOCK_FREE_TAGGED) {
    const uint32_t idx = static_cast<uint32_t>(block_id);
    uint64_t old_head = impl_->lf_head.load(std::memory_order_relaxed);
    while (true) {
      impl_->lf_next[idx] = UnpackIdx(old_head);
      const uint64_t new_head = PackTaggedHead(UnpackTag(old_head) + 1U, idx);
      if (impl_->lf_head.compare_exchange_weak(old_head, new_head, std::memory_order_release,
                                               std::memory_order_relaxed)) {
        impl_->in_use_blocks.fetch_sub(1, std::memory_order_relaxed);
        return;
      }
    }
  }

  // Policy 2: SHARDED_TLS_SLAB
  auto& reg = Impl::GetTlsRegistry();
  auto& entry = reg.entries[impl_->pool_uid];
  if (entry.owner.expired()) {
    entry.owner = impl_;
    entry.blocks.clear();
    entry.blocks.reserve(kTlsCacheCap);
  }
  entry.blocks.push_back(block_id);
  impl_->in_use_blocks.fetch_sub(1, std::memory_order_relaxed);

  if (entry.blocks.size() >= kTlsCacheCap) {
    std::vector<int32_t> spill;
    spill.reserve(kTlsRefillBatch);
    for (size_t i = 0; i < kTlsRefillBatch; ++i) {
      spill.push_back(entry.blocks.back());
      entry.blocks.pop_back();
    }
    impl_->ReturnBlocksToShards(spill);
  }
}

bool FixedBlockPool::AllocateContiguous(uint32_t count, std::vector<int32_t>& out_block_ids) {
  out_block_ids.clear();
  if (count == 0) {
    return true;
  }
  if (count > num_blocks_) {
    return false;
  }
  out_block_ids.reserve(count);

  if (policy_ == AllocatorPolicy::GLOBAL_MUTEX) {
    std::lock_guard<std::mutex> lock(impl_->global_mu);
    if (impl_->global_free.size() < count) {
      return false;
    }
    if (!ExtractContiguousRun(impl_->global_free, count, out_block_ids)) {
      for (uint32_t i = 0; i < count; ++i) {
        out_block_ids.push_back(impl_->global_free.back());
        impl_->global_free.pop_back();
      }
      std::sort(out_block_ids.begin(), out_block_ids.end());
    }
    impl_->in_use_blocks.fetch_add(count, std::memory_order_relaxed);
    return true;
  }

  if (policy_ == AllocatorPolicy::SHARDED_TLS_SLAB && count > 1) {
    // First attempt: find a single shard holding a contiguous run of length `count`
    const uint32_t pref = PreferredShardForCurrentThread(impl_->num_shards);
    for (uint32_t offset = 0; offset < impl_->num_shards; ++offset) {
      auto& shard = *impl_->shards[(pref + offset) % impl_->num_shards];
      std::lock_guard<std::mutex> lock(shard.mu);
      if (ExtractContiguousRun(shard.free_ids, count, out_block_ids)) {
        impl_->in_use_blocks.fetch_add(count, std::memory_order_relaxed);
        return true;
      }
    }
  }

  // Fallback for fragmented shards or LOCK_FREE_TAGGED: allocate individually and sort
  for (uint32_t i = 0; i < count; ++i) {
    const int32_t id = AllocateOne();
    if (id == kInvalidBlockId) {
      FreeBatch(out_block_ids);
      out_block_ids.clear();
      return false;
    }
    out_block_ids.push_back(id);
  }
  std::sort(out_block_ids.begin(), out_block_ids.end());
  return true;
}

void FixedBlockPool::FreeBatch(const std::vector<int32_t>& block_ids) {
  for (int32_t id : block_ids) {
    FreeOne(id);
  }
}

void FixedBlockPool::FlushThreadLocalCache() {
  if (policy_ != AllocatorPolicy::SHARDED_TLS_SLAB) {
    return;
  }
  auto& reg = Impl::GetTlsRegistry();
  auto it = reg.entries.find(impl_->pool_uid);
  if (it != reg.entries.end()) {
    if (!it->second.blocks.empty()) {
      impl_->ReturnBlocksToShards(it->second.blocks);
      it->second.blocks.clear();
    }
    reg.entries.erase(it);
  }
}

void* FixedBlockPool::GetBlockPtr(int32_t block_id) const {
  if (base_ptr_ == nullptr || block_id < 0 || static_cast<uint32_t>(block_id) >= num_blocks_) {
    return nullptr;
  }
  return static_cast<uint8_t*>(base_ptr_) + static_cast<size_t>(block_id) * block_bytes_;
}

uint32_t FixedBlockPool::FreeBlocksApprox() const {
  const uint32_t used = impl_->in_use_blocks.load(std::memory_order_relaxed);
  return (used >= num_blocks_) ? 0U : (num_blocks_ - used);
}

// ============================================================================
// TieredBlockAllocator
// ============================================================================

TieredBlockAllocator::TieredBlockAllocator(AclBackend* backend, const TieredPoolConfig& config)
    : config_(config) {
  hbm_pool_ = std::make_unique<FixedBlockPool>(backend, StorageTier::HBM, config_.hbm_num_blocks,
                                               config_.block_bytes, config_.policy,
                                               config_.num_shards);
  host_pool_ = std::make_unique<FixedBlockPool>(backend, StorageTier::HOST_PINNED,
                                                config_.host_num_blocks, config_.block_bytes,
                                                config_.policy, config_.num_shards);
  if (config_.remote_num_blocks > 0) {
    remote_pool_ = std::make_unique<FixedBlockPool>(backend, StorageTier::REMOTE_UB_SIM,
                                                    config_.remote_num_blocks, config_.block_bytes,
                                                    config_.policy, config_.num_shards);
  }
}

FixedBlockPool* TieredBlockAllocator::Pool(StorageTier tier) {
  switch (tier) {
    case StorageTier::HBM:
      return hbm_pool_.get();
    case StorageTier::HOST_PINNED:
      return host_pool_.get();
    case StorageTier::REMOTE_UB_SIM:
      return remote_pool_.get();
  }
  return nullptr;
}

const FixedBlockPool* TieredBlockAllocator::Pool(StorageTier tier) const {
  switch (tier) {
    case StorageTier::HBM:
      return hbm_pool_.get();
    case StorageTier::HOST_PINNED:
      return host_pool_.get();
    case StorageTier::REMOTE_UB_SIM:
      return remote_pool_.get();
  }
  return nullptr;
}

int32_t TieredBlockAllocator::Allocate(StorageTier tier) {
  auto* pool = Pool(tier);
  return (pool != nullptr) ? pool->AllocateOne() : kInvalidBlockId;
}

bool TieredBlockAllocator::AllocateContiguous(StorageTier tier,
                                              uint32_t count,
                                              std::vector<int32_t>& out) {
  auto* pool = Pool(tier);
  return (pool != nullptr) ? pool->AllocateContiguous(count, out) : false;
}

void TieredBlockAllocator::Free(StorageTier tier, int32_t block_id) {
  if (auto* pool = Pool(tier)) {
    pool->FreeOne(block_id);
  }
}

void TieredBlockAllocator::FreeBatch(StorageTier tier, const std::vector<int32_t>& block_ids) {
  if (auto* pool = Pool(tier)) {
    pool->FreeBatch(block_ids);
  }
}

void* TieredBlockAllocator::GetBlockPtr(StorageTier tier, int32_t block_id) const {
  const auto* pool = Pool(tier);
  return (pool != nullptr) ? pool->GetBlockPtr(block_id) : nullptr;
}

}  // namespace ascendkv
