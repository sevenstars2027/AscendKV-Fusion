#include <benchmark/benchmark.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "ascendkv/acl_backend.h"
#include "ascendkv/tiered_allocator.h"

namespace ascendkv {
namespace {

constexpr uint32_t kBenchNumBlocks = 65536;
constexpr size_t kBenchBlockBytes = 64;  // Small payload in allocator latency microbenchmark

class AllocatorFixture : public benchmark::Fixture {
 public:
  using benchmark::Fixture::SetUp;
  using benchmark::Fixture::TearDown;

  void SetUp(const benchmark::State& state) override {
    if (state.thread_index() == 0) {
      backend_ = CreateDefaultAclBackend();
      const auto policy = static_cast<AllocatorPolicy>(state.range(0));
      pool_ = std::make_unique<FixedBlockPool>(backend_.get(), StorageTier::HOST_PINNED,
                                               kBenchNumBlocks, kBenchBlockBytes, policy, 16);
    }
  }

  void TearDown(const benchmark::State& state) override {
    if (pool_) {
      pool_->FlushThreadLocalCache();
    }
    if (state.thread_index() == 0) {
      pool_.reset();
      backend_.reset();
    }
  }

 protected:
  std::unique_ptr<AclBackend> backend_;
  std::unique_ptr<FixedBlockPool> pool_;
};

BENCHMARK_DEFINE_F(AllocatorFixture, AllocFreePairLatency)(benchmark::State& state) {
  std::vector<double> sample_ns;
  sample_ns.reserve(4096);

  uint64_t iter = 0;
  for (auto _ : state) {
    const bool sample = ((iter++ & 0x3FU) == 0);
    std::chrono::steady_clock::time_point t0;
    if (sample) {
      t0 = std::chrono::steady_clock::now();
    }

    int32_t id = pool_->AllocateOne();
    benchmark::DoNotOptimize(id);
    if (id != kInvalidBlockId) {
      pool_->FreeOne(id);
    }

    if (sample && sample_ns.size() < 4096) {
      const auto t1 = std::chrono::steady_clock::now();
      sample_ns.push_back(
          std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
  }

  if (!sample_ns.empty()) {
    std::sort(sample_ns.begin(), sample_ns.end());
    const auto pct = [&](double q) {
      const size_t idx =
          std::min(sample_ns.size() - 1, static_cast<size_t>(q * static_cast<double>(sample_ns.size())));
      return sample_ns[idx];
    };
    state.counters["p50_ns"] = benchmark::Counter(pct(0.50), benchmark::Counter::kAvgThreads);
    state.counters["p99_ns"] = benchmark::Counter(pct(0.99), benchmark::Counter::kAvgThreads);
    state.counters["p999_ns"] = benchmark::Counter(pct(0.999), benchmark::Counter::kAvgThreads);
  }
}

// Arg(0): 0 = GLOBAL_MUTEX, 1 = LOCK_FREE_TAGGED, 2 = SHARDED_TLS_SLAB
BENCHMARK_REGISTER_F(AllocatorFixture, AllocFreePairLatency)
    ->Arg(static_cast<int64_t>(AllocatorPolicy::GLOBAL_MUTEX))
    ->Arg(static_cast<int64_t>(AllocatorPolicy::LOCK_FREE_TAGGED))
    ->Arg(static_cast<int64_t>(AllocatorPolicy::SHARDED_TLS_SLAB))
    ->Threads(1)
    ->Threads(4)
    ->Threads(8)
    ->Threads(16)
    ->UseRealTime();

}  // namespace
}  // namespace ascendkv

BENCHMARK_MAIN();
