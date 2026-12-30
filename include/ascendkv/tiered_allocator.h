#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "ascendkv/acl_backend.h"
#include "ascendkv/kv_contract.h"

namespace ascendkv {

/// Selectable concurrency strategy for head-to-head Google Benchmark evaluation.
enum class AllocatorPolicy : uint8_t {
  GLOBAL_MUTEX = 0,       // Baseline: single coarse-grained mutex freelist
  LOCK_FREE_TAGGED = 1,   // 64-bit tagged-index CAS stack (ABA-safe)
  SHARDED_TLS_SLAB = 2,   // Recommended: Thread-local slab cache + sharded contiguous pool
};

/// O(1) fixed-size block pool over a pre-allocated contiguous slab for one StorageTier.
/// Supports contiguous extent preference to maximize downstream DMA coalescing.
class FixedBlockPool {
 public:
  FixedBlockPool(AclBackend* backend,
                 StorageTier tier,
                 uint32_t num_blocks,
                 size_t block_bytes,
                 AllocatorPolicy policy = AllocatorPolicy::SHARDED_TLS_SLAB,
                 uint32_t num_shards = 16);
  ~FixedBlockPool();

  FixedBlockPool(const FixedBlockPool&) = delete;
  FixedBlockPool& operator=(const FixedBlockPool&) = delete;

  /// Allocate a single physical block ID, or kInvalidBlockId if exhausted.
  int32_t AllocateOne();

  /// Return a single physical block ID to the pool.
  void FreeOne(int32_t block_id);

  /// Allocate `count` blocks, preferring contiguous physical block IDs whenever available
  /// so downstream transfer_stream can merge DMA descriptors into large bursts.
  /// Returns true if all `count` blocks were allocated (atomic rollback on OOM).
  bool AllocateContiguous(uint32_t count, std::vector<int32_t>& out_block_ids);

  /// Batch free helper.
  void FreeBatch(const std::vector<int32_t>& block_ids);

  /// Flush calling thread's TLS cache back into central shards (useful in tests/shutdown).
  void FlushThreadLocalCache();

  void* BasePtr() const { return base_ptr_; }
  void* GetBlockPtr(int32_t block_id) const;
  StorageTier Tier() const { return tier_; }
  AllocatorPolicy Policy() const { return policy_; }
  uint32_t TotalBlocks() const { return num_blocks_; }
  size_t BlockBytes() const { return block_bytes_; }
  uint32_t FreeBlocksApprox() const;

 private:
  struct Impl;

  AclBackend* backend_ = nullptr;
  StorageTier tier_ = StorageTier::HBM;
  AllocatorPolicy policy_ = AllocatorPolicy::SHARDED_TLS_SLAB;
  uint32_t num_blocks_ = 0;
  size_t block_bytes_ = 0;
  void* base_ptr_ = nullptr;
  std::shared_ptr<Impl> impl_;
};

/// Multi-tier pre-allocated KV block pool (HBM + Host Pinned + Optional Remote UB Sim).
struct TieredPoolConfig {
  uint32_t hbm_num_blocks = 256;
  uint32_t host_num_blocks = 1024;
  uint32_t remote_num_blocks = 0;  // >0 enables Tier 2 UnifiedBus simulated pool
  size_t block_bytes = 64U * 1024U;
  AllocatorPolicy policy = AllocatorPolicy::SHARDED_TLS_SLAB;
  uint32_t num_shards = 16;
};

class TieredBlockAllocator {
 public:
  TieredBlockAllocator(AclBackend* backend, const TieredPoolConfig& config);

  FixedBlockPool* Pool(StorageTier tier);
  const FixedBlockPool* Pool(StorageTier tier) const;

  int32_t Allocate(StorageTier tier);
  bool AllocateContiguous(StorageTier tier, uint32_t count, std::vector<int32_t>& out);
  void Free(StorageTier tier, int32_t block_id);
  void FreeBatch(StorageTier tier, const std::vector<int32_t>& block_ids);

  void* GetBlockPtr(StorageTier tier, int32_t block_id) const;
  size_t BlockBytes() const { return config_.block_bytes; }

 private:
  TieredPoolConfig config_;
  std::unique_ptr<FixedBlockPool> hbm_pool_;
  std::unique_ptr<FixedBlockPool> host_pool_;
  std::unique_ptr<FixedBlockPool> remote_pool_;
};

}  // namespace ascendkv
