#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "ascendkv/acl_backend.h"
#include "ascendkv/async_scheduler.h"
#include "ascendkv/residency_manager.h"
#include "ascendkv/tiered_allocator.h"

namespace {

using Clock = std::chrono::steady_clock;

double RunScenario(bool async_overlap,
                   uint32_t num_layers,
                   uint32_t cold_blocks_per_layer,
                   size_t block_bytes,
                   double layer_compute_us,
                   const std::string& trace_path) {
  ascendkv::MockAclConfig mock_cfg;
  mock_cfg.pcie_bandwidth_gbps = 24.0;
  mock_cfg.dma_launch_overhead_us = 10.0;
  mock_cfg.simulate_timing = true;
  mock_cfg.enable_trace = !trace_path.empty();

  auto backend = ascendkv::CreateDefaultAclBackend(mock_cfg);

  ascendkv::TieredPoolConfig pool_cfg;
  pool_cfg.hbm_num_blocks = num_layers * cold_blocks_per_layer + 64;
  pool_cfg.host_num_blocks = num_layers * cold_blocks_per_layer + 64;
  pool_cfg.block_bytes = block_bytes;
  ascendkv::TieredBlockAllocator alloc(backend.get(), pool_cfg);

  ascendkv::OverlapBudgetConfig budget_cfg;
  budget_cfg.h2d_bandwidth_gbps = mock_cfg.pcie_bandwidth_gbps;
  budget_cfg.dma_launch_overhead_us = mock_cfg.dma_launch_overhead_us;
  budget_cfg.block_bytes = block_bytes;
  ascendkv::ResidencyManager residency(budget_cfg);

  ascendkv::SchedulerConfig sched_cfg;
  ascendkv::DualStreamScheduler scheduler(backend.get(), &alloc, &residency, sched_cfg);

  std::vector<std::vector<uint64_t>> layer_blocks(num_layers);
  for (uint32_t layer = 0; layer < num_layers; ++layer) {
    std::vector<int32_t> host_ids;
    alloc.AllocateContiguous(ascendkv::StorageTier::HOST_PINNED, cold_blocks_per_layer, host_ids);
    for (uint32_t b = 0; b < cold_blocks_per_layer; ++b) {
      const uint64_t lid = static_cast<uint64_t>(layer) * 1000U + b;
      residency.RegisterBlock(lid, layer, ascendkv::StorageTier::HOST_PINNED, host_ids[b]);
      layer_blocks[layer].push_back(lid);
    }
  }

  const auto t0 = Clock::now();
  if (!async_overlap) {
    // Baseline: Synchronous Swap (CPU waits for H2D before launching compute!)
    for (uint32_t layer = 0; layer < num_layers; ++layer) {
      auto pf = scheduler.PrefetchAsync(layer_blocks[layer], 0.0);
      if (pf.ready_event != nullptr) {
        backend->SynchronizeEvent(pf.ready_event);
      }
      scheduler.SubmitLayerCompute(layer, nullptr, layer_blocks[layer], layer_compute_us);
      backend->SynchronizeStream(scheduler.ComputeStream());
    }
  } else {
    // Optimized: Dual-Stream Async Overlap (Layer L compute || Layer L+1 H2D prefetch)
    auto cur_pf = scheduler.PrefetchAsync(layer_blocks[0], 0.0);
    for (uint32_t layer = 0; layer < num_layers; ++layer) {
      ascendkv::PrefetchPlanStats next_pf{};
      if (layer + 1 < num_layers) {
        next_pf = scheduler.PrefetchAsync(layer_blocks[layer + 1], layer_compute_us);
      }
      scheduler.SubmitLayerCompute(layer, cur_pf.ready_event, layer_blocks[layer], layer_compute_us);
      cur_pf = next_pf;
    }
    scheduler.SynchronizeAll();
  }
  const auto t1 = Clock::now();

  if (!trace_path.empty()) {
    backend->ExportChromeTrace(trace_path);
  }
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string trace_out;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--trace-out") {
      trace_out = argv[i + 1];
    }
  }

  // Chunked Prefill / Prefix Cache reuse scenario on Qwen3-8B:
  // 16 layers, 64 cold blocks/layer (64 KB/block = 4 MB/layer H2D -> ~176 us @ 24 GB/s)
  // Wait: Use 256 blocks/layer (16 MB -> ~676 us @ 24 GB/s) vs 1200 us Prefill compute/layer
  constexpr uint32_t kLayers = 12;
  constexpr uint32_t kColdBlocksPerLayer = 256;
  constexpr size_t kBlockBytes = 64U * 1024U;
  constexpr double kLayerComputeUs = 1200.0;

  const double sync_ms =
      RunScenario(false, kLayers, kColdBlocksPerLayer, kBlockBytes, kLayerComputeUs, "");
  const double async_ms =
      RunScenario(true, kLayers, kColdBlocksPerLayer, kBlockBytes, kLayerComputeUs, trace_out);

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== AscendKV-Fusion Dual-Stream Overlap Simulation ===\n"
            << "Layers: " << kLayers << " | Cold KV/Layer: "
            << (kColdBlocksPerLayer * kBlockBytes / (1024.0 * 1024.0)) << " MB\n"
            << "Sync Swap Baseline     : " << sync_ms << " ms\n"
            << "Dual-Stream Async      : " << async_ms << " ms\n"
            << "End-to-End Speedup     : " << (sync_ms / async_ms) << "x\n";
  if (!trace_out.empty()) {
    std::cout << "Chrome Trace exported  : " << trace_out << "\n";
  }
  return 0;
}
