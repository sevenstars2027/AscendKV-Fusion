#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "ascendkv/acl_backend.h"
#include "ascendkv/tiered_allocator.h"

namespace ascendkv {
namespace {

class PolicyAllocatorTest : public ::testing::TestWithParam<AllocatorPolicy> {};

TEST_P(PolicyAllocatorTest, ExhaustionAndFullRecovery) {
  auto backend = CreateDefaultAclBackend();
  constexpr uint32_t kNumBlocks = 128;
  constexpr size_t kBlockBytes = 4096;

  FixedBlockPool pool(backend.get(), StorageTier::HBM, kNumBlocks, kBlockBytes, GetParam(), 8);
  EXPECT_EQ(pool.TotalBlocks(), kNumBlocks);
  EXPECT_EQ(pool.FreeBlocksApprox(), kNumBlocks);

  std::set<int32_t> seen;
  std::vector<int32_t> allocated;
  allocated.reserve(kNumBlocks);

  for (uint32_t i = 0; i < kNumBlocks; ++i) {
    int32_t id = pool.AllocateOne();
    ASSERT_NE(id, kInvalidBlockId);
    EXPECT_TRUE(seen.insert(id).second) << "Duplicate block ID allocated: " << id;
    EXPECT_NE(pool.GetBlockPtr(id), nullptr);
    allocated.push_back(id);
  }
  EXPECT_EQ(pool.AllocateOne(), kInvalidBlockId);
  EXPECT_EQ(pool.FreeBlocksApprox(), 0U);

  for (int32_t id : allocated) {
    pool.FreeOne(id);
  }
  pool.FlushThreadLocalCache();
  EXPECT_EQ(pool.FreeBlocksApprox(), kNumBlocks);

  // Re-allocate all again to prove zero leak
  for (uint32_t i = 0; i < kNumBlocks; ++i) {
    int32_t id = pool.AllocateOne();
    ASSERT_NE(id, kInvalidBlockId);
  }
  EXPECT_EQ(pool.AllocateOne(), kInvalidBlockId);
}

TEST_P(PolicyAllocatorTest, ConcurrentStressZeroDuplicateZeroLeak) {
  auto backend = CreateDefaultAclBackend();
  constexpr uint32_t kNumBlocks = 512;
  constexpr uint32_t kThreads = 8;
  constexpr uint32_t kItersPerThread = 4000;
  constexpr uint32_t kBatchSize = 8;

  FixedBlockPool pool(backend.get(), StorageTier::HOST_PINNED, kNumBlocks, 1024, GetParam(), 8);
  auto live_flags = std::make_unique<std::atomic<uint8_t>[]>(kNumBlocks);
  for (uint32_t i = 0; i < kNumBlocks; ++i) {
    live_flags[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<uint32_t> duplicate_errors{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (uint32_t t = 0; t < kThreads; ++t) {
    workers.emplace_back([&]() {
      std::vector<int32_t> local;
      local.reserve(kBatchSize);
      for (uint32_t iter = 0; iter < kItersPerThread; ++iter) {
        local.clear();
        for (uint32_t b = 0; b < kBatchSize; ++b) {
          int32_t id = pool.AllocateOne();
          if (id == kInvalidBlockId) {
            break;
          }
          uint8_t prev = live_flags[static_cast<size_t>(id)].exchange(1, std::memory_order_acq_rel);
          if (prev != 0) {
            duplicate_errors.fetch_add(1, std::memory_order_relaxed);
          }
          local.push_back(id);
        }
        for (int32_t id : local) {
          live_flags[static_cast<size_t>(id)].store(0, std::memory_order_release);
          pool.FreeOne(id);
        }
      }
      pool.FlushThreadLocalCache();
    });
  }

  for (auto& w : workers) {
    w.join();
  }

  EXPECT_EQ(duplicate_errors.load(), 0U);
  EXPECT_EQ(pool.FreeBlocksApprox(), kNumBlocks);
}

INSTANTIATE_TEST_SUITE_P(AllPolicies,
                         PolicyAllocatorTest,
                         ::testing::Values(AllocatorPolicy::GLOBAL_MUTEX,
                                           AllocatorPolicy::LOCK_FREE_TAGGED,
                                           AllocatorPolicy::SHARDED_TLS_SLAB));

TEST(ContiguousAllocationTest, ShardedTlsSlabYieldsContiguousRunAndRollsBackOnOom) {
  auto backend = CreateDefaultAclBackend();
  FixedBlockPool pool(backend.get(), StorageTier::HBM, 64, 4096,
                      AllocatorPolicy::SHARDED_TLS_SLAB, 4);

  std::vector<int32_t> run;
  ASSERT_TRUE(pool.AllocateContiguous(12, run));
  ASSERT_EQ(run.size(), 12U);
  for (size_t i = 1; i < run.size(); ++i) {
    EXPECT_EQ(run[i], run[i - 1] + 1) << "Expected strictly contiguous physical block run";
  }

  // Requesting more than remaining capacity must fail cleanly without leaking blocks
  std::vector<int32_t> oom_run;
  EXPECT_FALSE(pool.AllocateContiguous(60, oom_run));
  EXPECT_TRUE(oom_run.empty());
  EXPECT_EQ(pool.FreeBlocksApprox(), 52U);

  pool.FreeBatch(run);
  pool.FlushThreadLocalCache();
  EXPECT_EQ(pool.FreeBlocksApprox(), 64U);
}

TEST(TieredAllocatorTest, SupportsThreeTiersIncludingSimulatedUnifiedBus) {
  auto backend = CreateDefaultAclBackend();
  TieredPoolConfig cfg;
  cfg.hbm_num_blocks = 16;
  cfg.host_num_blocks = 32;
  cfg.remote_num_blocks = 64;
  cfg.block_bytes = 32U * 1024U;
  TieredBlockAllocator alloc(backend.get(), cfg);

  int32_t hbm_id = alloc.Allocate(StorageTier::HBM);
  int32_t host_id = alloc.Allocate(StorageTier::HOST_PINNED);
  int32_t ub_id = alloc.Allocate(StorageTier::REMOTE_UB_SIM);

  EXPECT_NE(hbm_id, kInvalidBlockId);
  EXPECT_NE(host_id, kInvalidBlockId);
  EXPECT_NE(ub_id, kInvalidBlockId);
  EXPECT_NE(alloc.GetBlockPtr(StorageTier::HBM, hbm_id), nullptr);
  EXPECT_NE(alloc.GetBlockPtr(StorageTier::HOST_PINNED, host_id), nullptr);
  EXPECT_NE(alloc.GetBlockPtr(StorageTier::REMOTE_UB_SIM, ub_id), nullptr);
}

}  // namespace
}  // namespace ascendkv
