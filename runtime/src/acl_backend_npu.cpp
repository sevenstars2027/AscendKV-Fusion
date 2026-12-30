#include "ascendkv/acl_backend.h"

#include <stdexcept>
#include <string>

#include "acl/acl.h"

namespace ascendkv {
namespace {

inline void CheckAcl(aclError err, const char* op) {
  if (err != ACL_SUCCESS) {
    throw std::runtime_error(std::string("AscendCL error in ") + op +
                             ": code=" + std::to_string(static_cast<int>(err)));
  }
}

inline aclrtMemcpyKind ToAclMemcpyKind(MemcpyKind kind) {
  switch (kind) {
    case MemcpyKind::H2D:
    case MemcpyKind::R2D:
      return ACL_MEMCPY_HOST_TO_DEVICE;
    case MemcpyKind::D2H:
    case MemcpyKind::D2R:
      return ACL_MEMCPY_DEVICE_TO_HOST;
    case MemcpyKind::D2D:
      return ACL_MEMCPY_DEVICE_TO_DEVICE;
    case MemcpyKind::H2H:
      return ACL_MEMCPY_HOST_TO_HOST;
  }
  return ACL_MEMCPY_HOST_TO_DEVICE;
}

class NpuAclBackend final : public AclBackend {
 public:
  NpuAclBackend() = default;
  ~NpuAclBackend() override = default;

  void* AllocateTierMemory(StorageTier tier, size_t bytes) override {
    if (bytes == 0) {
      return nullptr;
    }
    void* ptr = nullptr;
    if (tier == StorageTier::HBM) {
      CheckAcl(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    } else {
      // HOST_PINNED and REMOTE_UB_SIM (placeholder for UnifiedBus RDMA/HCCL pool)
      CheckAcl(aclrtMallocHost(&ptr, bytes), "aclrtMallocHost");
    }
    return ptr;
  }

  void FreeTierMemory(StorageTier tier, void* ptr) override {
    if (ptr == nullptr) {
      return;
    }
    if (tier == StorageTier::HBM) {
      (void)aclrtFree(ptr);
    } else {
      (void)aclrtFreeHost(ptr);
    }
  }

  StreamHandle CreateStream(const char* /*name*/) override {
    aclrtStream stream = nullptr;
    CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
    return static_cast<StreamHandle>(stream);
  }

  void DestroyStream(StreamHandle stream) override {
    if (stream != nullptr) {
      (void)aclrtDestroyStream(static_cast<aclrtStream>(stream));
    }
  }

  EventHandle CreateEvent() override {
    aclrtEvent event = nullptr;
    CheckAcl(aclrtCreateEvent(&event), "aclrtCreateEvent");
    return static_cast<EventHandle>(event);
  }

  void DestroyEvent(EventHandle event) override {
    if (event != nullptr) {
      (void)aclrtDestroyEvent(static_cast<aclrtEvent>(event));
    }
  }

  void MemcpyAsync(void* dst,
                   const void* src,
                   size_t bytes,
                   MemcpyKind kind,
                   StreamHandle stream) override {
    if (bytes == 0) {
      return;
    }
    CheckAcl(aclrtMemcpyAsync(dst, bytes, src, bytes, ToAclMemcpyKind(kind),
                              static_cast<aclrtStream>(stream)),
             "aclrtMemcpyAsync");
  }

  void SubmitComputeTask(StreamHandle /*stream*/,
                         const char* /*label*/,
                         std::function<void()> task,
                         double /*simulated_duration_us*/) override {
    // On real AscendCL, `task` launches the Ascend C / aclnn kernel directly onto `stream`.
    if (task) {
      task();
    }
  }

  void RecordEvent(EventHandle event, StreamHandle stream) override {
    CheckAcl(aclrtRecordEvent(static_cast<aclrtEvent>(event), static_cast<aclrtStream>(stream)),
             "aclrtRecordEvent");
  }

  void StreamWaitEvent(StreamHandle stream, EventHandle event) override {
    CheckAcl(
        aclrtStreamWaitEvent(static_cast<aclrtStream>(stream), static_cast<aclrtEvent>(event)),
        "aclrtStreamWaitEvent");
  }

  bool QueryEvent(EventHandle event) override {
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    CheckAcl(aclrtQueryEventStatus(static_cast<aclrtEvent>(event), &status),
             "aclrtQueryEventStatus");
    return status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
  }

  void SynchronizeEvent(EventHandle event) override {
    CheckAcl(aclrtSynchronizeEvent(static_cast<aclrtEvent>(event)), "aclrtSynchronizeEvent");
  }

  void SynchronizeStream(StreamHandle stream) override {
    CheckAcl(aclrtSynchronizeStream(static_cast<aclrtStream>(stream)), "aclrtSynchronizeStream");
  }

  bool ExportChromeTrace(const std::string& /*output_path*/) const override {
    // On Ascend 910B, timeline traces are collected natively via msprof / torch_npu.profiler.
    return false;
  }

  const char* BackendName() const override { return "AscendCLNpuBackend"; }
};

}  // namespace

std::unique_ptr<AclBackend> CreateDefaultAclBackend(const MockAclConfig& /*mock_cfg*/) {
  return std::make_unique<NpuAclBackend>();
}

}  // namespace ascendkv
