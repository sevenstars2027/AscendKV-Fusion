# Optional Post-Week-6 Extension: Minimal Decode PagedAttention Kernel

This directory is reserved for the optional Week 6+ bonus operator: a minimal Decode-stage PagedAttention Ascend C kernel directly consuming the shared `PagedKVBlockTable` contract (`include/ascendkv/kv_contract.h`) with `NHD` KV-Cache layout.

Do not let this block the primary v1–v4 `FusedQKNormRoPEKVWrite` + C++20 Tiered Async Runtime critical path.
