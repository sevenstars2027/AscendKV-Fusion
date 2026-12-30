#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "ascendkv/acl_backend.h"
#include "ascendkv/async_scheduler.h"
#include "ascendkv/residency_manager.h"
#include "ascendkv/tiered_allocator.h"

namespace ascendkv {
namespace {

TEST(CoalescingTest, MergesAdjacentSrcDstBlocksAcrossTiers) {
  std::vector<BlockTransferItem> items = {
      // Unordered H2D run #1: src [10,11,12] -> dst [2,3,4]
      {102, 12, 4, StorageTier::HOST_PINNED, StorageTier::HBM},
      {100, 10, 2, StorageTier::HOST_PINNED, StorageTier::HBM},
      {101, 11, 3, StorageTier::HOST_PINNED, StorageTier::HBM},
      // Non-adjacent dst breaks run: src 13 -> dst 20
      {103, 13, 20, StorageTier::HOST_PINNED, StorageTier::HBM},
      // R2D run #1: src [0,1] -> dst [30,31]
      {201, 1, 31, StorageTier::REMOTE_UB_SIM, StorageTier::HBM},
      {200, 0, 30, StorageTier::REMOTE_UB_SIM, StorageTier::HBM},
  };

  auto runs = DualStreamScheduler::CoalesceTransfers(std::move(items));
  ASSERT_EQ(runs.size(), 3U);

  EXPECT_EQ(runs[0].src_tier, StorageTier::HOST_PINNED);
  EXPECT_EQ(runs[0].src_start_block, 10);
  EXPECT_EQ(runs[0].dst_start_block, 2);
  EXPECT_EQ(runs[0].block_count, 3U);

  EXPECT_EQ(runs[1].src_tier, StorageTier::HOST_PINNED);
  EXPECT_EQ(runs[1].src_start_block, 13);
  EXPECT_EQ(runs[1].dst_start_block, 20);
  EXPECT_EQ(runs[1].block_count, 1U);

  EXPECT_EQ(runs[2].src_tier, StorageTier::REMOTE_UB_SIM);
  EXPECT_EQ(runs[2].src_start_block, 0);
  EXPECT_EQ(runs[2].dst_start_block, 30);
  EXPECT_EQ(runs[2].block_count, 2U);
}

TEST(ResidencyManagerTest, OverlapAdmissionBudgetRespectsPcieBandwidth) {
  OverlapBudgetConfig cfg;
  cfg.h2d_bandwidth_gbps = 24.0;      // 24,000 bytes/us
  cfg.dma_launch_overhead_us = 10.0;  // 10 us per coalesced run
  cfg.block_bytes = 64U * 1024U;      // 65,536 bytes (Qwen3-8B 16-token block)
  cfg.safety_factor = 1.0;

  ResidencyManager mgr(cfg);
  // 1000 us compute - 10 us launch = 990 us * 24,000 B/us = 23,760,000 B -> floor(362.5) = 362 blocks
  EXPECT_EQ(mgr.ComputeMaxPrefetchBlocks(1000.0, 1U), 362U);
  // Tiny compute shorter than launch overhead -> 0 admissible blocks
  EXPECT_EQ(mgr.ComputeMaxPrefetchBlocks(5.0, 1U), 0U);
}

TEST(AsyncHazardTest, EpochGuardPreventsUseAfterEvictWhileComputeInFlight) {
  MockAclConfig mock_cfg;
  mock_cfg.simulate_timing = false;
  auto backend = CreateDefaultAclBackend(mock_cfg);

  TieredPoolConfig pool_cfg;
  pool_cfg.hbm_num_blocks = 8;
  pool_cfg.host_num_blocks = 16;
  pool_cfg.block_bytes = 4096;
  TieredBlockAllocator alloc(backend.get(), pool_cfg);

  ResidencyManager residency;
  SchedulerConfig sched_cfg;
  DualStreamScheduler scheduler(backend.get(), &alloc, &residency, sched_cfg);

  // Register logical block 42 in HBM
  const int32_t hbm_id = alloc.Allocate(StorageTier::HBM);
  ASSERT_NE(hbm_id, kInvalidBlockId);
  ASSERT_TRUE(residency.RegisterBlock(42, 0, StorageTier::HBM, hbm_id));

  // Gate the compute kernel on a host latch to keep NPU execution actively in-flight
  std::mutex latch_mu;
  std::condition_variable latch_cv;
  bool kernel_started = false;
  bool allow_finish = false;

  scheduler.SubmitLayerCompute(0, nullptr, {42}, 0.0, [&]() {
    {
      std::lock_guard<std::mutex> lock(latch_mu);
      kernel_started = true;
    }
    latch_cv.notify_all();
    std::unique_lock<std::mutex> lock(latch_mu);
    latch_cv.wait(lock, [&]() { return allow_finish; });
  });

  // Wait until the simulated NPU kernel has actually started reading block 42
  {
    std::unique_lock<std::mutex> lock(latch_mu);
    latch_cv.wait(lock, [&]() { return kernel_started; });
  }

  // Host has ALREADY called UnpinAfterEpoch (pin_count == 0!), yet NPU compute is still running!
  ResidencyManager::BlockSnapshot snap;
  ASSERT_TRUE(residency.GetSnapshot(42, snap));
  EXPECT_EQ(snap.pin_count, 0U);
  EXPECT_FALSE(snap.evictable_now) << "Epoch guard MUST block eviction while compute is in-flight";
  EXPECT_TRUE(residency.SelectEvictionVictims(4).empty());

  // Release compute latch and synchronize -> block must now become safely evictable
  {
    std::lock_guard<std::mutex> lock(latch_mu);
    allow_finish = true;
  }
  latch_cv.notify_all();
  scheduler.SynchronizeAll();

  ASSERT_TRUE(residency.GetSnapshot(42, snap));
  EXPECT_TRUE(snap.evictable_now);
  const auto victims = residency.SelectEvictionVictims(4);
  ASSERT_EQ(victims.size(), 1U);
  EXPECT_EQ(victims[0], 42U);
}

TEST(DualStreamOverlapTest, PipelinedPrefetchPreservesByteIntegrityAndOverlaps) {
  MockAclConfig mock_cfg;
  mock_cfg.simulate_timing = true;
  mock_cfg.pcie_bandwidth_gbps = 1.0;  // Exaggerate timing slightly so sleep resolution is crisp
  mock_cfg.dma_launch_overhead_us = 200.0;
  auto backend = CreateDefaultAclBackend(mock_cfg);

  constexpr uint32_t kNumLayers = 4;
  constexpr uint32_t kBlocksPerLayer = 4;
  constexpr size_t kBlockBytes = 64U * 1024U;

  TieredPoolConfig pool_cfg;
  pool_cfg.hbm_num_blocks = 32;
  pool_cfg.host_num_blocks = 64;
  pool_cfg.block_bytes = kBlockBytes;
  TieredBlockAllocator alloc(backend.get(), pool_cfg);

  ResidencyManager residency;
  SchedulerConfig sched_cfg;
  sched_cfg.max_batch_size = 4;
  sched_cfg.max_blocks_per_seq = 16;
  DualStreamScheduler scheduler(backend.get(), &alloc, &residency, sched_cfg);

  // Populate cold KV blocks in HOST_PINNED memory with unique verifiable byte patterns
  std::vector<std::vector<uint64_t>> layer_blocks(kNumLayers);
  for (uint32_t layer = 0; layer < kNumLayers; ++layer) {
    std::vector<int32_t> host_slots;
    ASSERT_TRUE(alloc.AllocateContiguous(StorageTier::HOST_PINNED, kBlocksPerLayer, host_slots));
    for (uint32_t b = 0; b < kBlocksPerLayer; ++b) {
      const uint64_t logical_id = static_cast<uint64_t>(layer) * 100U + b;
      const uint8_t pattern = static_cast<uint8_t>(0x30U + layer * 10U + b);
      std::memset(alloc.GetBlockPtr(StorageTier::HOST_PINNED, host_slots[b]), pattern, kBlockBytes);
      ASSERT_TRUE(
          residency.RegisterBlock(logical_id, layer, StorageTier::HOST_PINNED, host_slots[b]));
      layer_blocks[layer].push_back(logical_id);
    }
  }

  std::atomic<uint32_t> integrity_errors{0};
  std::vector<int32_t> host_block_table(16, kInvalidBlockId);

  // Pipeline: Prefetch Layer 0 first, then overlap Compute(L) with Prefetch(L+1)
  auto cur_prefetch = scheduler.PrefetchAsync(layer_blocks[0], 0.0, &host_block_table);
  EXPECT_EQ(cur_prefetch.admitted_blocks, kBlocksPerLayer);
  EXPECT_EQ(cur_prefetch.coalesced_dma_runs, 1U) << "Contiguous blocks must coalesce into 1 DMA!";

  for (uint32_t layer = 0; layer < kNumLayers; ++layer) {
    PrefetchPlanStats next_prefetch{};
    if (layer + 1 < kNumLayers) {
      next_prefetch = scheduler.PrefetchAsync(layer_blocks[layer + 1], 0.0, &host_block_table);
      EXPECT_EQ(next_prefetch.coalesced_dma_runs, 1U);
    }

    const auto& cur_ids = layer_blocks[layer];
    scheduler.SubmitLayerCompute(
        layer, cur_prefetch.ready_event, cur_ids, 2000.0, [&, layer, cur_ids]() {
          // Verify every byte of every prefetched block arrived intact in HBM!
          for (uint32_t b = 0; b < cur_ids.size(); ++b) {
            ResidencyManager::BlockSnapshot snap;
            if (!residency.GetSnapshot(cur_ids[b], snap) || snap.hbm_block_id == kInvalidBlockId) {
              integrity_errors.fetch_add(1);
              continue;
            }
            const auto* ptr =
                static_cast<const uint8_t*>(alloc.GetBlockPtr(StorageTier::HBM, snap.hbm_block_id));
            const uint8_t expected = static_cast<uint8_t>(0x30U + layer * 10U + b);
            if (ptr[0] != expected || ptr[kBlockBytes - 1] != expected) {
              integrity_errors.fetch_add(1);
            }
          }
        });

    cur_prefetch = next_prefetch;
  }

  scheduler.SynchronizeAll();
  EXPECT_EQ(integrity_errors.load(), 0U);
  EXPECT_EQ(residency.CountByState(BlockState::HBM_RESIDENT), kNumLayers * kBlocksPerLayer);
}

}  // namespace
}  // namespace ascendkv
