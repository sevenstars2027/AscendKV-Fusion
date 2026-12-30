#include "ascendkv/acl_backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace ascendkv {
namespace {

using SteadyClock = std::chrono::steady_clock;

void* AlignedAlloc64(size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  const size_t aligned_bytes = (bytes + 63U) & ~size_t{63U};
#ifdef _WIN32
  return _aligned_malloc(aligned_bytes, 64U);
#else
  return std::aligned_alloc(64U, aligned_bytes);
#endif
}

void AlignedFree64(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
#ifdef _WIN32
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

struct TraceRecord {
  std::string name;
  std::string cat;
  uint32_t tid = 0;
  double start_us = 0.0;
  double dur_us = 0.0;
};

struct MockEvent {
  std::mutex mu;
  std::condition_variable cv;
  uint64_t recorded_gen = 0;
  uint64_t completed_gen = 0;
};

struct MockStream {
  uint32_t id = 0;
  std::string name;
  std::mutex mu;
  std::condition_variable cv;
  std::queue<std::function<void()>> tasks;
  bool stop = false;
  std::thread worker;

  MockStream(uint32_t stream_id, std::string stream_name)
      : id(stream_id), name(std::move(stream_name)) {
    worker = std::thread([this]() { RunLoop(); });
  }

  ~MockStream() { StopAndJoin(); }

  void Enqueue(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (stop) {
        return;
      }
      tasks.push(std::move(fn));
    }
    cv.notify_one();
  }

  void Synchronize() {
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool done = false;
    Enqueue([&]() {
      {
        std::lock_guard<std::mutex> lock(done_mu);
        done = true;
      }
      done_cv.notify_one();
    });
    std::unique_lock<std::mutex> lock(done_mu);
    done_cv.wait(lock, [&]() { return done; });
  }

  void StopAndJoin() {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (stop) {
        return;
      }
      stop = true;
    }
    cv.notify_all();
    if (worker.joinable()) {
      worker.join();
    }
  }

 private:
  void RunLoop() {
    while (true) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&]() { return stop || !tasks.empty(); });
        if (stop && tasks.empty()) {
          return;
        }
        fn = std::move(tasks.front());
        tasks.pop();
      }
      fn();
    }
  }
};

class MockAclBackend final : public AclBackend {
 public:
  explicit MockAclBackend(const MockAclConfig& cfg)
      : cfg_(cfg), origin_time_(SteadyClock::now()) {}

  ~MockAclBackend() override {
    std::vector<std::unique_ptr<MockStream>> streams_to_stop;
    {
      std::lock_guard<std::mutex> lock(registry_mu_);
      for (auto& kv : streams_) {
        streams_to_stop.push_back(std::move(kv.second));
      }
      streams_.clear();
      events_.clear();
    }
    for (auto& s : streams_to_stop) {
      s->StopAndJoin();
    }
  }

  void* AllocateTierMemory(StorageTier /*tier*/, size_t bytes) override {
    return AlignedAlloc64(bytes);
  }

  void FreeTierMemory(StorageTier /*tier*/, void* ptr) override { AlignedFree64(ptr); }

  StreamHandle CreateStream(const char* name) override {
    std::lock_guard<std::mutex> lock(registry_mu_);
    const uint32_t id = next_stream_id_++;
    std::string stream_name = (name != nullptr) ? std::string(name) : ("stream_" + std::to_string(id));
    auto stream = std::make_unique<MockStream>(id, stream_name);
    MockStream* raw = stream.get();
    stream_names_.emplace_back(id, stream_name);
    streams_.emplace(raw, std::move(stream));
    return static_cast<StreamHandle>(raw);
  }

  void DestroyStream(StreamHandle handle) override {
    if (handle == nullptr) {
      return;
    }
    std::unique_ptr<MockStream> owned;
    {
      std::lock_guard<std::mutex> lock(registry_mu_);
      auto it = streams_.find(static_cast<MockStream*>(handle));
      if (it == streams_.end()) {
        return;
      }
      owned = std::move(it->second);
      streams_.erase(it);
    }
    owned->StopAndJoin();
  }

  EventHandle CreateEvent() override {
    std::lock_guard<std::mutex> lock(registry_mu_);
    auto ev = std::make_unique<MockEvent>();
    MockEvent* raw = ev.get();
    events_.emplace(raw, std::move(ev));
    return static_cast<EventHandle>(raw);
  }

  void DestroyEvent(EventHandle handle) override {
    if (handle == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(registry_mu_);
    events_.erase(static_cast<MockEvent*>(handle));
  }

  void MemcpyAsync(void* dst,
                   const void* src,
                   size_t bytes,
                   MemcpyKind kind,
                   StreamHandle stream_handle) override {
    auto* stream = static_cast<MockStream*>(stream_handle);
    if (stream == nullptr || bytes == 0) {
      return;
    }

    const double modeled_us = ComputeTransferDurationUs(bytes, kind);
    const char* kind_label = MemcpyKindName(kind);
    const uint32_t tid = stream->id;

    stream->Enqueue([this, dst, src, bytes, modeled_us, kind_label, tid]() {
      const double start_us = NowUs();
      if (dst != nullptr && src != nullptr && bytes > 0) {
        std::memcpy(dst, src, bytes);
      }
      if (cfg_.simulate_timing && modeled_us > 0.0) {
        SleepMicros(modeled_us);
      }
      const double end_us = NowUs();
      const double recorded_dur =
          cfg_.simulate_timing ? std::max(end_us - start_us, 1.0) : std::max(modeled_us, 1.0);
      RecordTrace(std::string("MemcpyAsync_") + kind_label + "_" + std::to_string(bytes / 1024U) + "KB",
                  "dma", tid, start_us, recorded_dur);
    });
  }

  void SubmitComputeTask(StreamHandle stream_handle,
                         const char* label,
                         std::function<void()> task,
                         double simulated_duration_us) override {
    auto* stream = static_cast<MockStream*>(stream_handle);
    if (stream == nullptr) {
      return;
    }
    std::string task_label = (label != nullptr) ? std::string(label) : "ComputeKernel";
    const uint32_t tid = stream->id;

    stream->Enqueue([this, task = std::move(task), task_label = std::move(task_label),
                     simulated_duration_us, tid]() {
      const double start_us = NowUs();
      if (task) {
        task();
      }
      if (cfg_.simulate_timing && simulated_duration_us > 0.0) {
        SleepMicros(simulated_duration_us);
      }
      const double end_us = NowUs();
      const double recorded_dur =
          cfg_.simulate_timing ? std::max(end_us - start_us, 1.0)
                               : std::max(simulated_duration_us, 1.0);
      RecordTrace(task_label, "compute", tid, start_us, recorded_dur);
    });
  }

  void RecordEvent(EventHandle event_handle, StreamHandle stream_handle) override {
    auto* ev = static_cast<MockEvent*>(event_handle);
    auto* stream = static_cast<MockStream*>(stream_handle);
    if (ev == nullptr || stream == nullptr) {
      return;
    }
    uint64_t target_gen = 0;
    {
      std::lock_guard<std::mutex> lock(ev->mu);
      target_gen = ++ev->recorded_gen;
    }
    stream->Enqueue([ev, target_gen]() {
      {
        std::lock_guard<std::mutex> lock(ev->mu);
        if (target_gen > ev->completed_gen) {
          ev->completed_gen = target_gen;
        }
      }
      ev->cv.notify_all();
    });
  }

  void StreamWaitEvent(StreamHandle stream_handle, EventHandle event_handle) override {
    auto* stream = static_cast<MockStream*>(stream_handle);
    auto* ev = static_cast<MockEvent*>(event_handle);
    if (stream == nullptr || ev == nullptr) {
      return;
    }
    uint64_t target_gen = 0;
    {
      std::lock_guard<std::mutex> lock(ev->mu);
      target_gen = ev->recorded_gen;
    }
    const uint32_t tid = stream->id;
    stream->Enqueue([this, ev, target_gen, tid]() {
      const double start_us = NowUs();
      {
        std::unique_lock<std::mutex> lock(ev->mu);
        ev->cv.wait(lock, [&]() { return ev->completed_gen >= target_gen; });
      }
      const double end_us = NowUs();
      RecordTrace("StreamWaitEvent", "sync", tid, start_us, std::max(end_us - start_us, 0.5));
    });
  }

  bool QueryEvent(EventHandle event_handle) override {
    auto* ev = static_cast<MockEvent*>(event_handle);
    if (ev == nullptr) {
      return true;
    }
    std::lock_guard<std::mutex> lock(ev->mu);
    return ev->completed_gen >= ev->recorded_gen;
  }

  void SynchronizeEvent(EventHandle event_handle) override {
    auto* ev = static_cast<MockEvent*>(event_handle);
    if (ev == nullptr) {
      return;
    }
    std::unique_lock<std::mutex> lock(ev->mu);
    const uint64_t target_gen = ev->recorded_gen;
    ev->cv.wait(lock, [&]() { return ev->completed_gen >= target_gen; });
  }

  void SynchronizeStream(StreamHandle stream_handle) override {
    auto* stream = static_cast<MockStream*>(stream_handle);
    if (stream == nullptr) {
      return;
    }
    stream->Synchronize();
  }

  bool ExportChromeTrace(const std::string& output_path) const override {
    std::ofstream ofs(output_path);
    if (!ofs.is_open()) {
      return false;
    }

    std::vector<std::pair<uint32_t, std::string>> names_copy;
    {
      std::lock_guard<std::mutex> lock(registry_mu_);
      names_copy = stream_names_;
    }
    std::vector<TraceRecord> traces_copy;
    {
      std::lock_guard<std::mutex> lock(trace_mu_);
      traces_copy = traces_;
    }

    ofs << "{\"traceEvents\":[\n";
    bool first = true;
    for (const auto& [tid, name] : names_copy) {
      if (!first) {
        ofs << ",\n";
      }
      first = false;
      ofs << "  {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << tid
          << ",\"args\":{\"name\":\"" << name << "\"}}";
    }
    ofs << std::fixed << std::setprecision(2);
    for (const auto& rec : traces_copy) {
      if (!first) {
        ofs << ",\n";
      }
      first = false;
      ofs << "  {\"name\":\"" << rec.name << "\",\"cat\":\"" << rec.cat
          << "\",\"ph\":\"X\",\"pid\":1,\"tid\":" << rec.tid << ",\"ts\":" << rec.start_us
          << ",\"dur\":" << rec.dur_us << "}";
    }
    ofs << "\n]}\n";
    return ofs.good();
  }

  const char* BackendName() const override { return "MockAclBackend"; }

 private:
  double NowUs() const {
    const auto now = SteadyClock::now();
    return std::chrono::duration<double, std::micro>(now - origin_time_).count();
  }

  static void SleepMicros(double us) {
    if (us <= 0.0) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(us)));
  }

  double ComputeTransferDurationUs(size_t bytes, MemcpyKind kind) const {
    double bw_gbps = cfg_.pcie_bandwidth_gbps;
    double extra_lat = 0.0;
    switch (kind) {
      case MemcpyKind::D2D:
        bw_gbps = cfg_.hbm_bandwidth_gbps;
        break;
      case MemcpyKind::R2D:
      case MemcpyKind::D2R:
        bw_gbps = cfg_.remote_ub_bandwidth_gbps;
        extra_lat = cfg_.remote_base_latency_us;
        break;
      case MemcpyKind::H2D:
      case MemcpyKind::D2H:
      case MemcpyKind::H2H:
      default:
        bw_gbps = cfg_.pcie_bandwidth_gbps;
        break;
    }
    // 1 GB/s = 1e9 bytes/sec = 1000 bytes/us
    const double transfer_us = static_cast<double>(bytes) / (bw_gbps * 1000.0);
    return cfg_.dma_launch_overhead_us + extra_lat + transfer_us;
  }

  static const char* MemcpyKindName(MemcpyKind kind) {
    switch (kind) {
      case MemcpyKind::H2D:
        return "H2D";
      case MemcpyKind::D2H:
        return "D2H";
      case MemcpyKind::D2D:
        return "D2D";
      case MemcpyKind::H2H:
        return "H2H";
      case MemcpyKind::R2D:
        return "R2D";
      case MemcpyKind::D2R:
        return "D2R";
    }
    return "UNK";
  }

  void RecordTrace(std::string name, std::string cat, uint32_t tid, double start_us, double dur_us) {
    if (!cfg_.enable_trace) {
      return;
    }
    std::lock_guard<std::mutex> lock(trace_mu_);
    traces_.push_back(TraceRecord{std::move(name), std::move(cat), tid, start_us, dur_us});
  }

  MockAclConfig cfg_;
  SteadyClock::time_point origin_time_;

  mutable std::mutex registry_mu_;
  uint32_t next_stream_id_ = 1;
  std::vector<std::pair<uint32_t, std::string>> stream_names_;
  std::unordered_map<MockStream*, std::unique_ptr<MockStream>> streams_;
  std::unordered_map<MockEvent*, std::unique_ptr<MockEvent>> events_;

  mutable std::mutex trace_mu_;
  std::vector<TraceRecord> traces_;
};

}  // namespace

std::unique_ptr<AclBackend> CreateDefaultAclBackend(const MockAclConfig& mock_cfg) {
  return std::make_unique<MockAclBackend>(mock_cfg);
}

}  // namespace ascendkv
