# AscendKV-Fusion 架构深度设计文档

本文档记录 `AscendKV-Fusion` 在达芬奇微架构（Ascend 910B / A2）与超节点分级内存池化场景下的关键物理边界、数学推导与工程契约。

---

## 1. 模块 A：Ascend C 融合算子架构设计

### 1.1 算子融合边界校验（Qwen3 vs Qwen2.5）

在 Decoder-Only Transformer 的 Attention 子层中，数据依赖图严格为：

1. **Pre-QKV Vector Stage**：`residual += x; hidden = RMSNorm(residual, w_in)` → 融合为 **`FusedAddRMSNorm`**。
2. **QKV Projection (Cube Stage)**：`qkv = hidden @ W_qkv^T`（运行在 910B AIC Cube 核上）。
3. **Post-QKV Vector Stage**：
   - **Qwen3-8B/4B**：`Split(Q,K,V) → Q/K Per-Head RMSNorm → RoPE(Q,K) → Scatter Paged KV-Cache Write(K,V)` → 融合为 **`FusedQKNormRoPEKVWrite`**（`enable_qk_norm=1, enable_qkv_bias=0`）。
   - **Qwen2.5-7B**：`QKV BiasAdd → Split(Q,K,V) → RoPE(Q,K) → Scatter Paged KV-Cache Write(K,V)` → 复用同一核函数 ABI（`enable_qk_norm=0, enable_qkv_bias=1`）。

> **物理收益分析（Roofline 视角）**
> Post-QKV 链路属于典型的低算术强度 **Memory-Bound** 负载（FP16 下 Arithmetic Intensity < 10 FLOPs/Byte，远低于 910B Vector 拐点）。
> - 拆分执行：QKV 中间激活值在 GM/HBM 上往返 **8~10 次**，且产生 4~5 次 Host Kernel 下发气泡。
> - 融合执行：每个 Token 仅从 GM 读一次 `qkv` + `cos/sin`，一次性写出 `q_out` 并将最终 `K/V` 直接散写进 Paged KV-Cache，**理论 GM 访存量降低 2.5x~3.5x**。

### 1.2 Ascend 910B（A2）192 KB UB 预算与数值稳定性

Ascend 910B 采用 **AIC/AIV 分离架构**（例如 910B3 为 20 AIC + 40 AIV，910B1/B2 为 24 AIC + 48 AIV），单 AIV 核片上 Unified Buffer（UB）容量为 **192 KB（196,608 Bytes）**，而非 910A 的 256 KB。

- **FP32 内部累加防溢出**：长上下文中 Qwen 激活值易出现 Outlier，RMSNorm 平方归约 (`ReduceSum`) 与 RoPE 旋转乘加必须 `Cast<float>` 到 FP32 计算后再 `Cast<half/bfloat16>` 写回。
- **Double Buffer（`BUFFER_NUM = 2`）精确 UB 预算**：
  以 Qwen3-8B（`num_q_heads=32, num_kv_heads=8, head_dim=128, total_heads=48, FP16`）为例：
  - 单 Token `qkv` 大小：`48 * 128 * 2 B = 12,288 B (12 KB)`；
  - 单 Token `cos + sin`：`2 * 128 * 2 B = 512 B`；
  - 单 Token `outQ + outK + outV`：`12,288 B (12 KB)`；
  - 开启 `BUFFER_NUM = 2` 后，单次迭代 `tile_tokens = 3` 的队列总占用：`2 * 3 * (12 + 0.5 + 12) KB = 147 KB`，加上 FP32 临时 `TBuf` 与权重（~4 KB）总计 **~151 KB < 192 KB**（留出 ~41 KB 安全裕量供编译器对齐与栈帧使用）。
  - 在 Decode 2D Tiling 模式下（按 Head 切分），每个 Work Item 仅处理单 Head（`128 * 2B = 256B`），UB 占用 < 20 KB，可开大 `tile_heads` 拉满 MTE2/MTE3 流水。
  - 上述预算已固化到 `include/ascendkv/kv_contract.h::estimate_fusion_ub_bytes()` 与 `scripts/ub_budget_calculator.py` 自动断言检查。

### 1.3 KV-Cache 布局选型（`NHD` vs `HND`）与 MTE3 写突发效率

- **`NHD` 布局（默认推荐）**：`[num_blocks, block_size, num_kv_heads, head_dim]`
  - Qwen2.5-7B (`num_kv_heads=4, head_dim=128, FP16`)：单 Token 的 K 或 V 物理连续占 **1,024 Bytes（32 个 32B block）**；
  - Qwen3-8B (`num_kv_heads=8, head_dim=128, FP16`)：单 Token 物理连续占 **2,048 Bytes（64 个 32B block）**；
  - 每次 `DataCopy` 即可完成单 Token 全量 KV 突发写，极大提升 MTE3 与 HBM 写带宽利用率。
- **`HND` 布局（消融对照）**：`[num_blocks, num_kv_heads, block_size, head_dim]`
  - 同 Token 不同 Head 之间跨距为 `block_size * head_dim * 2B`，迫使每个 Token 拆成 `num_kv_heads` 次 256B 散写，作为 v2/v3 性能对比基准。

### 1.4 Prefill 1D 与 Decode 2D 动态多核负载均衡（v4）

- **Prefill 阶段（`num_tokens >= total_aiv_cores`）**：按 `token` 维度做 1D 均匀切分，前 `remainder = num_tokens % active_cores` 个核多处理 1 个 token，保证负载均衡且局部 `cos/sin` 复用率高。
- **Decode 阶段（`num_tokens < total_aiv_cores`）**：若只按 token 切分，`batch=8` 时 40 个 AIV 中有 32 个（80%）空转！
  - 自动切换至 **`DECODE_2D_TOKEN_HEAD`** 模式，总工作项为 `num_tokens * (num_q_heads + 2 * num_kv_heads)`：
    - 例如 Qwen3-8B `batch=4` → `4 * 48 = 192` 个 heads，均匀切分到 48 个 AIV 核上（每核正好 4 个 heads），**Decode 小 Batch 依然 100% 核利用**！

---

## 2. 模块 B：C++20 分级异步 KV-Cache 运行时架构设计

### 2.1 PCIe vs HBM 带宽账本与 Overlap 物理准入不等式

| 模型 | 单 Token 单层 (K+V, FP16) | 16-Token Block 大小 | 64-Token Block 大小 | 32K 上下文单层 KV |
| :--- | :--- | :--- | :--- | :--- |
| Qwen2.5-7B (4 KV heads) | 2 KB | 32 KB | 128 KB | 64 MB |
| Qwen3-8B (8 KV heads) | 4 KB | 64 KB | 256 KB | 128 MB |

由于 PCIe 4.0 x16 有效带宽（~24 GB/s）与 910B HBM 带宽（~1.2–1.6 TB/s）存在约 **50x 差距**，纯 Decode 阶段不可能把整层全量 KV 每步都从 Host 搬入 HBM。

因此，`ResidencyManager` 内置**基于物理带宽预算的准入控制器（Overlap Admission Controller）**：

$$T_{\text{DMA}}(L+1) = T_{\text{launch}} \cdot N_{\text{runs}} + \frac{N_{\text{miss}} \cdot S_{\text{block}}}{BW_{\text{H2D}}} \le T_{\text{compute}}(L)$$

其中 $N_{\text{runs}}$ 为经过 **Contiguous Run Coalescing** 合并后的实际 DMA 发射次数（而非散块总数 $N_{\text{miss}}$）。本运行时重点优化并验证三类物理可重叠场景：
1. **Chunked Prefill / Prefix Cache 异步换入**（$T_{\text{compute}}(L)$ 在毫秒~数十毫秒级，可完全盖住大批量 Prefix KV 预取）；
2. **冷热混合驻留 / 稀疏 Top-K 页预取**（热页常驻 HBM，仅换入预算内的冷页 $N_{\text{miss}} \le N_{\text{budget}}$）；
3. **Request 级异步 Swap-in / Swap-out**（Batch A 计算与 Batch B 换页流水重叠）。

### 2.2 分配器并发架构与 Contiguous Run Coalescing

为同时解决**高并发锁竞争**与**32KB/64KB 小包 DMA 发射墙**，`TieredBlockAllocator` 提供三种可切换策略供 Google Benchmark 横向对比：
1. `GlobalMutexPool`：单全局互斥锁空闲表（基线）；
2. `LockFreeFreelistPool`：64-bit Tagged Index (`version:32 | head:32`) CAS 无锁栈（杜绝 ABA，展示高争用下的 CAS 重试尾延迟）；
3. `ShardedTlsSlabPool`（默认推荐）：**Thread-Local Slab Cache + Sharded Central Pool**，支持 **Contiguous Extent 分配**（批量申请时优先返回连续物理块段）。

配合 `DualStreamScheduler::CoalesceTransfers()`：在发射 `aclrtMemcpyAsync` 前，按 `(src_tier, dst_tier, src_block_id)` 排序并将相邻连续的 `(src_id + k, dst_id + k)` 合并成单次大包传输，将数百次 32KB 小包压缩为数次 MB 级突发 DMA。

### 2.3 异步生命周期安全（Async Hazard Prevention）

在异步流编程中，最隐蔽的崩溃根因是 **Use-After-Evict**：Host 侧提交完 `compute_stream` 算子后立刻将 Block Unpin，但此时 NPU 尚未真正执行完该算子，`transfer_stream` 若立刻复用/覆盖该物理 HBM Block 就会造成静默精度污染。

本运行时通过双重护栏彻底根治：
1. **引用计数 + Epoch 延迟回收**：每个 `BlockDescriptor` 维护 `std::atomic<uint32_t> pin_count` 与 `release_after_epoch`。Host 侧提交计算后调用 `UnpinAfterEpoch(block_id, submit_epoch)`，在 `compute_stream` 上记录轻量 `Event`；仅当 `completed_compute_epoch >= release_after_epoch` 且 `pin_count == 0` 时，该块才进入可置换集合。
2. **Ping-Pong 双缓冲设备侧页表**：`PagedKVBlockTable` 在设备侧保留 `slot[0]` 与 `slot[1]` 两份缓冲，搭配 Host Pinned Staging Buffer。当 `transfer_stream` 完成冷块预取后，在同一条 `transfer_stream` 上异步更新下一个缓冲槽的 `d_block_tables` 并 `RecordEvent`，`compute_stream` 仅做设备侧 `StreamWaitEvent`，热路径**零 CPU 阻塞等待**且保证页表视图与数据严格原子一致。

### 2.4 面向灵衢（UnifiedBus）超节点的三级存储抽象

`AclBackend` 与 `StorageTier` 将存储介质抽象为三级：
- `Tier 0 (HBM)`：本地 910B 显存；
- `Tier 1 (HOST_PINNED)`：Host 锁页内存（PCIe DMA）；
- `Tier 2 (REMOTE_UB_SIM)`：可配置延迟/带宽的远端池化内存模拟后端（对应灵衢超节点跨节点内存池化），调度器与页表契约无需修改即可扩展至跨节点远程 KV 池。
