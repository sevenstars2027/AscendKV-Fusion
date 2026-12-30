#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ascendkv/acl_backend.h"
#include "ascendkv/async_scheduler.h"
#include "ascendkv/kv_contract.h"
#include "ascendkv/residency_manager.h"
#include "ascendkv/tiered_allocator.h"
#include "tiling.h"

namespace py = pybind11;

namespace ascendkv {

/// Python-facing facade wrapping the C++20 Tiered Async KV Runtime.
/// On Ascend 910B + torch_npu, `hbm_pool_data_ptr()` can be wrapped via
/// `torch::from_blob` / `ctypes` / DLPack to provide ZERO-COPY tensor views
/// directly into the runtime-managed HBM KV pool.
class PyTieredKVRuntime {
 public:
  PyTieredKVRuntime(uint32_t hbm_blocks,
                    uint32_t host_blocks,
                    uint32_t remote_blocks,
                    size_t block_bytes,
                    double pcie_bandwidth_gbps) {
    MockAclConfig mock_cfg;
    mock_cfg.pcie_bandwidth_gbps = pcie_bandwidth_gbps;
    backend_ = CreateDefaultAclBackend(mock_cfg);

    TieredPoolConfig pool_cfg;
    pool_cfg.hbm_num_blocks = hbm_blocks;
    pool_cfg.host_num_blocks = host_blocks;
    pool_cfg.remote_num_blocks = remote_blocks;
    pool_cfg.block_bytes = block_bytes;
    allocator_ = std::make_unique<TieredBlockAllocator>(backend_.get(), pool_cfg);

    OverlapBudgetConfig budget_cfg;
    budget_cfg.h2d_bandwidth_gbps = pcie_bandwidth_gbps;
    budget_cfg.block_bytes = block_bytes;
    residency_ = std::make_unique<ResidencyManager>(budget_cfg);

    SchedulerConfig sched_cfg;
    scheduler_ = std::make_unique<DualStreamScheduler>(backend_.get(), allocator_.get(),
                                                       residency_.get(), sched_cfg);
  }

  uintptr_t HbmPoolDataPtr() const {
    return reinterpret_cast<uintptr_t>(allocator_->Pool(StorageTier::HBM)->BasePtr());
  }

  uintptr_t HostPoolDataPtr() const {
    return reinterpret_cast<uintptr_t>(allocator_->Pool(StorageTier::HOST_PINNED)->BasePtr());
  }

  uint32_t ComputeMaxPrefetchBlocks(double layer_compute_us, uint32_t estimated_runs) const {
    return residency_->ComputeMaxPrefetchBlocks(layer_compute_us, estimated_runs);
  }

  std::string BackendName() const { return backend_->BackendName(); }

  bool ExportChromeTrace(const std::string& path) const {
    return backend_->ExportChromeTrace(path);
  }

  void SynchronizeAll() { scheduler_->SynchronizeAll(); }

 private:
  std::unique_ptr<AclBackend> backend_;
  std::unique_ptr<TieredBlockAllocator> allocator_;
  std::unique_ptr<ResidencyManager> residency_;
  std::unique_ptr<DualStreamScheduler> scheduler_;
};

}  // namespace ascendkv

PYBIND11_MODULE(_ascendkv_ext, m) {
  m.doc() = "AscendKV-Fusion C++20 Tiered Async KV Runtime & Ascend C Tiling Bindings";

  py::enum_<ascendkv::KVLayout>(m, "KVLayout")
      .value("NHD", ascendkv::KVLayout::NHD)
      .value("HND", ascendkv::KVLayout::HND);

  py::enum_<ascendkv::DType>(m, "DType")
      .value("FP16", ascendkv::DType::FP16)
      .value("BF16", ascendkv::DType::BF16)
      .value("FP32", ascendkv::DType::FP32);

  py::enum_<ascendkv::TilingMode>(m, "TilingMode")
      .value("PREFILL_1D_TOKEN", ascendkv::TilingMode::PREFILL_1D_TOKEN)
      .value("DECODE_2D_TOKEN_HEAD", ascendkv::TilingMode::DECODE_2D_TOKEN_HEAD);

  py::class_<ascendkv::FusionKernelParams>(m, "FusionKernelParams")
      .def(py::init<>())
      .def_readwrite("num_tokens", &ascendkv::FusionKernelParams::num_tokens)
      .def_readwrite("num_q_heads", &ascendkv::FusionKernelParams::num_q_heads)
      .def_readwrite("num_kv_heads", &ascendkv::FusionKernelParams::num_kv_heads)
      .def_readwrite("head_dim", &ascendkv::FusionKernelParams::head_dim)
      .def_readwrite("block_size", &ascendkv::FusionKernelParams::block_size)
      .def_readwrite("num_blocks", &ascendkv::FusionKernelParams::num_blocks)
      .def_readwrite("total_aiv_cores", &ascendkv::FusionKernelParams::total_aiv_cores)
      .def_readwrite("enable_qk_norm", &ascendkv::FusionKernelParams::enable_qk_norm)
      .def_readwrite("enable_qkv_bias", &ascendkv::FusionKernelParams::enable_qkv_bias)
      .def_readwrite("use_double_buffer", &ascendkv::FusionKernelParams::use_double_buffer);

  py::class_<ascendkv::PyTieredKVRuntime>(m, "TieredKVRuntime")
      .def(py::init<uint32_t, uint32_t, uint32_t, size_t, double>(),
           py::arg("hbm_blocks") = 256, py::arg("host_blocks") = 1024, py::arg("remote_blocks") = 0,
           py::arg("block_bytes") = 65536, py::arg("pcie_bandwidth_gbps") = 24.0)
      .def("hbm_pool_data_ptr", &ascendkv::PyTieredKVRuntime::HbmPoolDataPtr)
      .def("host_pool_data_ptr", &ascendkv::PyTieredKVRuntime::HostPoolDataPtr)
      .def("compute_max_prefetch_blocks", &ascendkv::PyTieredKVRuntime::ComputeMaxPrefetchBlocks)
      .def("backend_name", &ascendkv::PyTieredKVRuntime::BackendName)
      .def("export_chrome_trace", &ascendkv::PyTieredKVRuntime::ExportChromeTrace)
      .def("synchronize_all", &ascendkv::PyTieredKVRuntime::SynchronizeAll);
}
