# AscendKV-Fusion

**昇腾（Ascend 910B）长上下文推理融合算子与分级异步 KV-Cache 运行时**

`AscendKV-Fusion` 面向大模型长上下文推理中的两大物理瓶颈——**访存墙（Memory Wall）**与**容量墙/同步换页阻塞（Capacity Wall & Sync Swap Stall）**，构建“**Ascend C 定制融合算子 + C++20 分级异步 KV 内存池运行时**”全栈软硬件协同方案：

1. **模块 A（Ascend C 定制融合算子）**：直击达芬奇微架构（Ascend 910B A2，AIC/AIV 分离，单 AIV 192 KB UB）。聚焦 Post-QKV 真融合算子 **`FusedQKNormRoPEKVWrite`**（原生适配 **Qwen3-8B/4B** QK-Norm，并通过统一 ABI 标志位兼容 **Qwen2.5-7B** `QKV Bias + RoPE + Paged KV Write`）与 Pre-QKV 算子 **`FusedAddRMSNorm`**，完整覆盖四代演进（`v1-naive` → `v2-aligned-tiling` → `v3-double-buffer` → `v4-multicore-roofline`）。
2. **模块 B（C++20 分级异步 KV-Cache 运行时）**：直击超节点分级内存池化（Local HBM → Host Pinned DRAM → Simulated Remote UnifiedBus Pool）。实现 **Thread-Local Slab + Sharded Central Pool** 连续优先分配器、**Contiguous Run Coalescing**（消除 32 KB 小包 DMA 发射墙）、**Epoch/Event 延迟回收机制**（根治异步 Use-After-Evict）、以及 **Dual-Stream Async Overlap + Ping-Pong 双缓冲设备页表**。
3. **模块 C（真实业务闭环与自动化验证）**：提供 Mock ACL / 真实 AscendCL 双后端编译、自动化差分 Fuzzing、910B UB 192 KB 预算校验、Roofline 物理极限建模、`msprof` 采集脚本与 Qwen3/Qwen2.5 推理挂载层。

---

## 系统架构

```mermaid
flowchart TB
    subgraph PyLayer["Module C: PyTorch-NPU / PyBind11 / Fuzzing & Profiling"]
        Qwen["Qwen3-8B / Qwen2.5-7B Layer Hook"]
        Fuzz["Differential Fuzzing & msprof Harness"]
        ZeroCopy["torch::from_blob / DLPack Zero-Copy View"]
    end

    subgraph Contract["Unified Physical Metadata Contract (include/ascendkv/kv_contract.h)"]
        BT["PagedKVBlockTable (Ping-Pong Double Buffered + version_epoch)"]
        TD["FusionTilingData (1D Prefill / 2D Decode + NHD/HND)"]
        BD["BlockDescriptor (BlockState + atomic pin_count + release_after_epoch)"]
    end

    subgraph ModuleA["Module A: Ascend C Custom Fused Kernels (910B AIV, 192 KB UB)"]
        PreOp["FusedAddRMSNorm (Pre-QKV)"]
        MainOp["FusedQKNormRoPEKVWrite (Post-QKV: v1 -> v2 -> v3 -> v4)"]
    end

    subgraph ModuleB["Module B: C++20 Tiered Async KV Runtime"]
        Alloc["TieredBlockAllocator (GlobalMutex / LockFree / ShardedTlsSlab)"]
        Mgr["ResidencyManager (LRU + Overlap Admission + Epoch Hazard Guard)"]
        Sched["DualStreamScheduler (compute_stream || transfer_stream + Run Coalescing)"]
        ACL["ACL Backend Abstraction (Real AscendCL / Local Mock ACL + Chrome Trace)"]
    end

    Qwen --> ZeroCopy --> MainOp
    Qwen --> PreOp
    Fuzz --> MainOp
    MainOp <--> Contract
    Sched <--> Contract
    Mgr <--> Contract
    Sched --> Alloc
    Sched --> Mgr
    Sched --> ACL
```

---

## 为什么选择 `FusedQKNormRoPEKVWrite`？（算子融合边界校验）

在标准 Transformer 层中，数据流为：

```text
x + residual ──▶ [Pre-QKV: FusedAddRMSNorm] ──▶ QKV Projection (Cube MatMul)
             ──▶ [Post-QKV: QK-Norm/Bias + RoPE + Paged KV Write] ──▶ PagedAttention
```

由于 `QKV Projection`（Cube GEMM）位于 `RMSNorm` 和 `RoPE/KV-Write` 之间，不能把 `Add+RMSNorm` 与 `RoPE+KVWrite` 硬融成单一 Vector 核。本仓库采用**严格物理可行的两段 Vector 融合**：
- **主力四代演进算子**：`FusedQKNormRoPEKVWrite`（针对 Qwen3 QK-Norm 链路，开启 `enable_qkv_bias=1, enable_qk_norm=0` 即可无缝切换至 Qwen2.5），一次性消除 4~5 次中间张量 GM 往返（约 2.5x~3.5x 流量压缩）与多次 Host 下发气泡，同时完整覆盖 **ReduceSum 归约、FP32 累加防溢出、RoPE 向量旋转、非连续 Paged GM 散写、NHD 1KB/2KB 突发写、1D/2D 动态 Tiling**。
- **配套 Pre-QKV 算子**：`FusedAddRMSNorm`，形成完整 Transformer 层的 Vector 融合闭环。

---

## 四代算子演进路线（Git Tags & `msprof` 证据链）

| 版本 Tag | 核心优化 | 关键验证指标 |
| :--- | :--- | :--- |
| `v1-naive` | 跑通 CopyIn → FP32 Compute → CopyOut 基本链路与 CPU 孪生调试 | 自动化差分 Fuzzing 100% 通过（FP16/BF16） |
| `v2-aligned-tiling` | 动态 Shape TilingData、非对齐尾块、`32B` 对齐与 `NHD` 布局突发写 | 消除标量 GM 读写，`NHD` vs `HND` 带宽对比 |
| `v3-double-buffer` | `TQue<BUFFER_NUM=2>` 三段流水重叠 + 192 KB UB 精确预算 + 同 Block 写聚合 | `msprof` Pipe 流水重叠率、MTE2/Vector/MTE3 占比 |
| `v4-multicore-roofline` | Prefill 1D + Decode 2D `(token, head)` 动态负载均衡（打满 40/48 AIV） | 实测有效 HBM 带宽 vs 910B 理论 Roofline 报告 |

---

## 仓库目录结构

```text
AscendKV-Fusion/
├── include/ascendkv/              # 跨层共享契约与运行时公共头文件
│   ├── kv_contract.h              # Device/Host 共享元数据契约、TilingData 与 UB 几何计算
│   ├── acl_backend.h              # Real AscendCL / Mock ACL 双后端抽象接口
│   ├── tiered_allocator.h         # 三种并发策略的分级块分配器 (Mutex/LockFree/TLS-Slab)
│   ├── residency_manager.h        # 冷热置换、Overlap 准入控制与 Epoch 异步安全回收
│   └── async_scheduler.h          # 双流异步重叠调度、Contiguous Run Coalescing 与双缓冲页表
├── runtime/                       # 模块 B：C++20 分级异步运行时实现
├── kernels/                       # 模块 A：Ascend C 算子核函数与 Host Tiling 实现
│   ├── fused_qk_norm_rope_kv_write/
│   ├── fused_add_rmsnorm/
│   └── paged_attention_decode/    # 可选 Week 6+ 扩展占位
├── python/                        # 模块 C：PyBind11 桥接、参考实现与 Qwen3/2.5 挂载层
├── tests/                         # C++ GoogleTest 单测 + Python 差分 Fuzzing 测试
├── benchmarks/                    # Google Benchmark 多线程分配延迟与双流重叠压测
├── scripts/                       # UB 192KB 预算校验、Roofline 建模、msprof 采集脚本
└── docs/                          # 深度架构设计文档与周粒度落地/社区 PR 计划
```

---

## 快速开始

### 1. 本地无 NPU 环境（Mock ACL 模式 + Python 差分验证）

```bash
# 1) 编译 C++20 运行时、单测与 Google Benchmark（无需 Ascend 硬件）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DASCENDKV_USE_MOCK_ACL=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# 2) 运行分配器 P50/P99/P999 并发压测与双流重叠仿真（输出 Chrome Trace）
./build/benchmarks/cpp/bench_allocator
./build/benchmarks/cpp/bench_async_overlap --trace-out chrome_trace_overlap.json

# 3) 运行 Python 差分 Fuzzing、910B UB 192KB 校验与 Roofline/Overlap 建模
PYTHONPATH=python pytest -v tests/python
PYTHONPATH=python python scripts/ub_budget_calculator.py --check
PYTHONPATH=python python scripts/roofline_analysis.py --model qwen3-8b
```

### 2. Ascend 910B 真机环境（CANN Toolkit + `torch_npu` + `msprof`）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

cmake -S . -B build-npu -DCMAKE_BUILD_TYPE=Release \
  -DASCENDKV_USE_MOCK_ACL=OFF \
  -DASCENDKV_BUILD_KERNELS=ON \
  -DASCENDKV_BUILD_PYTHON=ON
cmake --build build-npu --parallel

# 立项基线抓取（拆分散算子 vs 融合算子，同步 Swap vs 双流异步重叠）
msprof --output=prof_output/baseline --application="python scripts/profile_baseline.py --model qwen3-8b --seq-len 8192"
```

---

## 核心设计文档

- [架构深度设计与硬件数学推导](docs/ARCHITECTURE.md)
- [周粒度实施路线、Git Tag 规范与社区 PR 计划](docs/ROADMAP_AND_PR_PLAN.md)
