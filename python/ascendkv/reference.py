"""Exact FP32-accumulated reference models for AscendKV-Fusion operators.

Mirrors the Ascend C kernel ABI (`include/ascendkv/kv_contract.h`) in pure NumPy
so differential fuzzing and contract checks run locally without NPU hardware,
and cross-check directly against PyTorch-NPU / Ascend C outputs on Ascend 910B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

KVLayoutStr = Literal["NHD", "HND"]
DTypeStr = Literal["fp16", "bf16", "fp32"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    enable_qk_norm: bool
    enable_qkv_bias: bool
    rms_eps: float = 1e-6

    @property
    def total_qkv_heads(self) -> int:
        return self.num_q_heads + 2 * self.num_kv_heads

    def kv_block_bytes(self, block_size: int = 16, elem_bytes: int = 2) -> int:
        return 2 * block_size * self.num_kv_heads * self.head_dim * elem_bytes


QWEN3_8B = ModelSpec(
    name="Qwen3-8B",
    num_layers=36,
    hidden_size=4096,
    num_q_heads=32,
    num_kv_heads=8,
    head_dim=128,
    enable_qk_norm=True,
    enable_qkv_bias=False,
)

QWEN3_4B = ModelSpec(
    name="Qwen3-4B",
    num_layers=36,
    hidden_size=2560,
    num_q_heads=32,
    num_kv_heads=8,
    head_dim=128,
    enable_qk_norm=True,
    enable_qkv_bias=False,
)

QWEN25_7B = ModelSpec(
    name="Qwen2.5-7B",
    num_layers=28,
    hidden_size=3584,
    num_q_heads=28,
    num_kv_heads=4,
    head_dim=128,
    enable_qk_norm=False,
    enable_qkv_bias=True,
)


def to_bf16_sim(arr: np.ndarray) -> np.ndarray:
    """IEEE-754 BFloat16 round-to-nearest-even simulation in pure NumPy (returned as float32)."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits (matching DaVinci CAST_RINT)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def cast_io(arr: np.ndarray, dtype: DTypeStr) -> np.ndarray:
    if dtype == "fp16":
        return np.asarray(arr, dtype=np.float16)
    if dtype == "bf16":
        return to_bf16_sim(arr)
    if dtype == "fp32":
        return np.asarray(arr, dtype=np.float32)
    raise ValueError(f"Unsupported dtype: {dtype}")


def _rmsnorm_last_dim_fp32(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    w32 = weight.astype(np.float32)
    mean_sq = np.mean(x32 * x32, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + np.float32(eps))
    return x32 * inv_rms * w32


def _rotate_half_rope_fp32(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray
) -> np.ndarray:
    """Qwen/Llama Rotate-Half RoPE in FP32.

    x:   [T, H, D]
    cos: [T, 1, D]
    sin: [T, 1, D]
    """
    x32 = x.astype(np.float32)
    half = x32.shape[-1] // 2
    x1 = x32[..., :half]
    x2 = x32[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return x32 * cos.astype(np.float32) + rot * sin.astype(np.float32)


def fused_qk_norm_rope_kv_write_ref(
    qkv: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    slot_mapping: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    *,
    q_norm_weight: Optional[np.ndarray] = None,
    k_norm_weight: Optional[np.ndarray] = None,
    qkv_bias: Optional[np.ndarray] = None,
    rms_eps: float = 1e-6,
    kv_layout: KVLayoutStr = "NHD",
    dtype: DTypeStr = "fp16",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact reference for Post-QKV `FusedQKNormRoPEKVWrite`.

    Supports both Qwen3 (q_norm_weight/k_norm_weight) and Qwen2.5 (qkv_bias),
    NHD and HND paged layouts, and `-1` padding slots in `slot_mapping`.
    """
    num_tokens = qkv.shape[0]
    total_heads = num_q_heads + 2 * num_kv_heads
    assert qkv.shape == (num_tokens, total_heads * head_dim), f"Bad qkv shape: {qkv.shape}"
    assert cos.shape == (num_tokens, head_dim) and sin.shape == (num_tokens, head_dim)
    assert slot_mapping.shape == (num_tokens,)

    x32 = qkv.astype(np.float32)
    if qkv_bias is not None:
        assert qkv_bias.shape == (total_heads * head_dim,)
        x32 = x32 + qkv_bias.astype(np.float32)[None, :]

    q_end = num_q_heads * head_dim
    k_end = q_end + num_kv_heads * head_dim

    q = x32[:, :q_end].reshape(num_tokens, num_q_heads, head_dim)
    k = x32[:, q_end:k_end].reshape(num_tokens, num_kv_heads, head_dim)
    v = x32[:, k_end:].reshape(num_tokens, num_kv_heads, head_dim)

    if q_norm_weight is not None:
        q = _rmsnorm_last_dim_fp32(q, q_norm_weight, rms_eps)
    if k_norm_weight is not None:
        k = _rmsnorm_last_dim_fp32(k, k_norm_weight, rms_eps)

    cos32 = cos[:, None, :].astype(np.float32)
    sin32 = sin[:, None, :].astype(np.float32)
    q = _rotate_half_rope_fp32(q, cos32, sin32)
    k = _rotate_half_rope_fp32(k, cos32, sin32)

    q_out = cast_io(q, dtype)
    k_cast = cast_io(k, dtype)
    v_cast = cast_io(v, dtype)

    k_cache_out = k_cache.copy()
    v_cache_out = v_cache.copy()

    for tok in range(num_tokens):
        slot = int(slot_mapping[tok])
        if slot < 0:
            # -1 padding slot: must leave KV-Cache untouched
            continue
        block_id = slot // block_size
        block_off = slot % block_size
        if kv_layout == "NHD":
            # [num_blocks, block_size, num_kv_heads, head_dim]
            k_cache_out[block_id, block_off, :, :] = k_cast[tok]
            v_cache_out[block_id, block_off, :, :] = v_cast[tok]
        elif kv_layout == "HND":
            # [num_blocks, num_kv_heads, block_size, head_dim]
            k_cache_out[block_id, :, block_off, :] = k_cast[tok]
            v_cache_out[block_id, :, block_off, :] = v_cast[tok]
        else:
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")

    return q_out, k_cache_out, v_cache_out


def fused_add_rmsnorm_ref(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    rms_eps: float = 1e-6,
    dtype: DTypeStr = "fp16",
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP32-accumulated reference for companion Pre-QKV `FusedAddRMSNorm`."""
    res32 = x.astype(np.float32) + residual.astype(np.float32)
    norm32 = _rmsnorm_last_dim_fp32(res32, weight, rms_eps)
    return cast_io(norm32, dtype), cast_io(res32, dtype)
