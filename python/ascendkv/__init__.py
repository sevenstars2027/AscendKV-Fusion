"""AscendKV-Fusion Python package: reference operators, fuzzing, and Qwen layer hooks."""

from ascendkv.reference import (
    ModelSpec,
    QWEN25_7B,
    QWEN3_4B,
    QWEN3_8B,
    fused_add_rmsnorm_ref,
    fused_qk_norm_rope_kv_write_ref,
    to_bf16_sim,
)

__all__ = [
    "ModelSpec",
    "QWEN3_8B",
    "QWEN3_4B",
    "QWEN25_7B",
    "fused_add_rmsnorm_ref",
    "fused_qk_norm_rope_kv_write_ref",
    "to_bf16_sim",
]
