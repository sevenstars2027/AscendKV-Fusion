#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "ascendkv/kv_contract.h"

namespace ascendkv {

using StreamHandle = void*;
using EventHandle = void*;

enum class MemcpyKind : uint8_t {
  H2D = 0,
  D2H = 1,
  D2D = 2,
  H2H = 3,
  R2D = 4,  // Remote UnifiedBus pool -> Device HBM
  D2R = 5,  // Device HBM -> Remote UnifiedBus pool
};

/// Performance model configuration used by MockAclBackend for local development,
/// CI testing, and Dual-Stream Overlap Chrome Trace simulation.
struct MockAclConfig {
  double hbm_bandwidth_gbps = 1200.0;        // Ascend 910B HBM effective bandwidth
  double pcie_bandwidth_gbps = 24.0;         // PCIe 4.0 x16 effective bandwidth
  double remote_ub_bandwidth_gbps = 50.0;    // Simulated UnifiedBus pooled tier
  double dma_launch_overhead_us = 6.0;       // Per-MemcpyAsync Host/SDMA launch cost
  double remote_base_latency_us = 15.0;      // Extra fabric RTT for Tier 2
  bool simulate_timing = false;              // Sleep for modeled duration in bench/trace mode
  bool enable_trace = true;                  // Record Chrome Trace events
};

/// Unified hardware runtime interface abstracting Real AscendCL vs Local Mock ACL.
class AclBackend {
 public:
  virtual ~AclBackend() = default;

  virtual void* AllocateTierMemory(StorageTier tier, size_t bytes) = 0;
  virtual void FreeTierMemory(StorageTier tier, void* ptr) = 0;

  virtual StreamHandle CreateStream(const char* name) = 0;
  virtual void DestroyStream(StreamHandle stream) = 0;

  virtual EventHandle CreateEvent() = 0;
  virtual void DestroyEvent(EventHandle event) = 0;

  virtual void MemcpyAsync(void* dst,
                           const void* src,
                           size_t bytes,
                           MemcpyKind kind,
                           StreamHandle stream) = 0;

  virtual void SubmitComputeTask(StreamHandle stream,
                                 const char* label,
                                 std::function<void()> task,
                                 double simulated_duration_us = 0.0) = 0;

  virtual void RecordEvent(EventHandle event, StreamHandle stream) = 0;
  virtual void StreamWaitEvent(StreamHandle stream, EventHandle event) = 0;
  virtual bool QueryEvent(EventHandle event) = 0;
  virtual void SynchronizeEvent(EventHandle event) = 0;
  virtual void SynchronizeStream(StreamHandle stream) = 0;

  virtual bool ExportChromeTrace(const std::string& output_path) const = 0;
  virtual const char* BackendName() const = 0;
};

std::unique_ptr<AclBackend> CreateDefaultAclBackend(const MockAclConfig& mock_cfg = {});

}  // namespace ascendkv
