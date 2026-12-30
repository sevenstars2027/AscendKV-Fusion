# 实施路线图、Git Tag 规范与社区 PR 计划

## 1. 分阶段里程碑与 Git Tag 规范

所有核心性能演进均保留独立 Git Tag 与对应的 `msprof` / Google Benchmark 原始数据，确保面试可现场复盘。

| 阶段 | Git Tag | 交付物 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **W0 立项基线** | `v0-baseline` | 仓库骨架、Mock ACL 运行时、CI 绿灯、910B `msprof` 拆分散算子与同步 Swap 基线数据 | 明确量化访存墙（有效带宽占比、Host 气泡占比）与同步 Swap 停顿占比 |
| **W1 算子 v1** | `v1-naive` | `FusedQKNormRoPEKVWrite` v1（FP32 内部累加）+ `FusedAddRMSNorm` v1 | CANN CPU 孪生调试通过；Python 差分 Fuzzing（FP16/BF16, 非法 `-1` slot, 乱序映射）100% 通过 |
| **W2 算子 v2** | `v2-aligned-tiling` | 动态 Shape Host TilingData、非对齐尾块、32B 对齐搬运、`NHD` vs `HND` 实测 | 覆盖任意 `num_tokens`、`head_dim=64/128/256`；无多余标量 GM 访存 |
| **W3 算子 v3** | `v3-double-buffer` | `TQue<BUFFER_NUM=2>` 三段流水重叠、192KB UB 预算校验、同 Block 连续 Slot 写聚合 | `msprof` 显示 MTE2 / Vector / MTE3 明显流水重叠，端到端算子延迟显著下降 |
| **W4 算子 v4** | `v4-multicore-roofline` | Prefill 1D + Decode 2D `(token, head)` 动态切核 + Roofline 分析报告 | Decode `batch=4/8` 下全卡 40/48 AIV 满载；输出有效带宽逼近 910B HBM 理论上限曲线 |
| **W5 运行时闭环** | `v5-async-runtime` | C++20 分级分配器（三策略对比）、Run Coalescing、Epoch 安全回收、双流异步重叠 | Google Benchmark P50/P99/P999 对比图；910B `msprof` 双流重叠 Timeline 对比截图 |
| **W6 真实推理挂载** | `v6-e2e-qwen` | PyBind11 / `torch::from_blob` 零拷贝挂载 Qwen3-8B / Qwen2.5-7B 长上下文推理 | 输出 8K/16K/32K 场景下 TTFT、TPOT 与最大并发数提升报告 |
| **W7+ 社区背书** | `v7-upstream-pr` | 可选 Decode PagedAttention 极简核 + 1 个真实合并/审核中的开源 PR | 真实 GitHub PR 链接（推荐 `vllm-project/vllm-ascend` 或 `Ascend/cann-ops`） |

---

## 2. `msprof` 核心铁证采集清单

1. **立项痛点图**：Qwen3-8B / Qwen2.5-7B 单层拆分执行 `msprof` Timeline（标出 4~5 个小 Kernel 及中间 Host 发射空泡）。
2. **四代演进柱状图 & Roofline 曲线**：`v1 → v2 → v3 → v4` 在 Prefill (`T=1024/4096/8192`) 与 Decode (`B=1/8/32`) 下的耗时、有效带宽（GB/s）与 910B HBM 上限占比。
3. **双流异步重叠前后对比图**：
   - 优化前：同步 `aclrtMemcpy` 导致 NPU Compute Stream 出现大段 0% 空泡；
   - 优化后：`compute_stream` 与 `transfer_stream` 在 Timeline 上高度并行，`aclrtStreamWaitEvent` 仅呈现微秒级设备侧轻量栅栏。
4. **分配器并发尾延迟曲线**：1 / 4 / 8 / 16 / 32 线程下 `GlobalMutexPool` vs `LockFreeFreelistPool` vs `ShardedTlsSlabPool` 的 P50 / P99 / P999 延迟（ns）。

---

## 3. 真实社区 PR 锁定指南

优先跟踪以下活跃仓库中与本项目强相关的真实痛点：
- **`vllm-project/vllm-ascend`**：
  - 重点关注：Custom Ops 边界 Shape UT 缺失（如非对齐 `num_tokens`、`-1` padding slot、GQA 特殊头数）、KV Connector / Offload 异步换页路径、Qwen3 QK-Norm + RoPE 融合链路。
- **`Ascend/cann-ops` / `Ascend/MindSpeed`**：
  - 重点关注：Ascend C 算子 Tiling 边界越界、BF16 精度累加问题、文档与编译脚本修复。
