"""Drop-in Qwen3 / Qwen2.5 Attention Layer Hook for Ascend 910B (`torch_npu`).

Connects Module A (FusedAddRMSNorm + FusedQKNormRoPEKVWrite) and Module B
(C++20 Tiered Async KV Runtime via zero-copy HBM pool view) into real
open-source HuggingFace / vLLM-Ascend transformer layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    import torch
except ImportError:  # pragma: no cover - allows offline inspection without PyTorch
    torch = None  # type: ignore[assignment]


@dataclass
class InferenceHookConfig:
    model_family: str = "qwen3"  # "qwen3" (QK-Norm) or "qwen2.5" (QKV-Bias)
    block_size: int = 16
    kv_layout: str = "NHD"
    enable_async_prefetch: bool = True
    pcie_bandwidth_gbps: float = 24.0


def unfused_post_qkv_torch(
    qkv: "torch.Tensor",
    cos: "torch.Tensor",
    sin: "torch.Tensor",
    slot_mapping: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    q_norm_weight: Optional["torch.Tensor"] = None,
    k_norm_weight: Optional["torch.Tensor"] = None,
    qkv_bias: Optional["torch.Tensor"] = None,
    rms_eps: float = 1e-6,
) -> "torch.Tensor":
    """Unfused PyTorch / torch_npu baseline for msprof comparison & Fuzzing oracle."""
    if torch is None:
        raise RuntimeError("PyTorch is required to run unfused_post_qkv_torch")

    num_tokens = qkv.shape[0]
    if qkv_bias is not None:
        qkv = qkv + qkv_bias

    q_end = num_q_heads * head_dim
    k_end = q_end + num_kv_heads * head_dim
    q = qkv[:, :q_end].view(num_tokens, num_q_heads, head_dim)
    k = qkv[:, q_end:k_end].view(num_tokens, num_kv_heads, head_dim)
    v = qkv[:, k_end:].view(num_tokens, num_kv_heads, head_dim)

    def _rms(t: "torch.Tensor", w: "torch.Tensor") -> "torch.Tensor":
        t32 = t.float()
        inv = torch.rsqrt(t32.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
        return (t32 * inv * w.float()).to(t.dtype)

    if q_norm_weight is not None:
        q = _rms(q, q_norm_weight)
    if k_norm_weight is not None:
        k = _rms(k, k_norm_weight)

    def _rope(t: "torch.Tensor") -> "torch.Tensor":
        t32 = t.float()
        half = head_dim // 2
        rot = torch.cat((-t32[..., half:], t32[..., :half]), dim=-1)
        out = t32 * cos.float().unsqueeze(1) + rot * sin.float().unsqueeze(1)
        return out.to(t.dtype)

    q = _rope(q)
    k = _rope(k)

    # Scatter write into NHD Paged KV-Cache [num_blocks, block_size, num_kv_heads, head_dim]
    valid_mask = slot_mapping >= 0
    if valid_mask.any():
        valid_slots = slot_mapping[valid_mask].long()
        block_ids = torch.div(valid_slots, block_size, rounding_mode="floor")
        block_offs = valid_slots % block_size
        k_cache[block_ids, block_offs] = k[valid_mask]
        v_cache[block_ids, block_offs] = v[valid_mask]

    return q
