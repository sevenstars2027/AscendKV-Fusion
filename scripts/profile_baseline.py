"""Ascend 910B `msprof` Baseline Measurement Harness.

Run on an Ascend 910B host with CANN + torch_npu installed to capture hard baseline
metrics prior to kernel fusion and async offloading:
  msprof --output=prof_output/baseline --application="python scripts/profile_baseline.py --model qwen3-8b --seq-len 8192"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from ascendkv.reference import QWEN25_7B, QWEN3_4B, QWEN3_8B  # noqa: E402

MODELS = {
    "qwen3-8b": QWEN3_8B,
    "qwen3-4b": QWEN3_4B,
    "qwen2.5-7b": QWEN25_7B,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Ascend 910B msprof baseline profiler")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="qwen3-8b")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    try:
        import torch
        from ascendkv.qwen_layer_hook import unfused_post_qkv_torch
    except ImportError as exc:
        print(f"PyTorch not available in this environment ({exc}). "
              "Run this script on an Ascend 910B host with torch + torch_npu.", file=sys.stderr)
        return 0

    try:
        import torch_npu  # noqa: F401
        device = torch.device("npu:0")
        sync = torch.npu.synchronize
    except ImportError:
        device = torch.device("cpu")
        sync = lambda: None  # noqa: E731

    spec = MODELS[args.model]
    num_tokens = args.seq_len
    num_blocks = (num_tokens // args.block_size) + 16
    dtype = torch.float16 if device.type == "npu" else torch.float32

    qkv = torch.randn((num_tokens, spec.total_qkv_heads * spec.head_dim), device=device, dtype=dtype)
    cos = torch.randn((num_tokens, spec.head_dim), device=device, dtype=dtype)
    sin = torch.randn((num_tokens, spec.head_dim), device=device, dtype=dtype)
    slot_mapping = torch.randperm(num_blocks * args.block_size, device=device)[:num_tokens].to(torch.int32)
    k_cache = torch.zeros((num_blocks, args.block_size, spec.num_kv_heads, spec.head_dim), device=device, dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    qw = torch.ones((spec.head_dim,), device=device, dtype=dtype) if spec.enable_qk_norm else None
    kw = torch.ones((spec.head_dim,), device=device, dtype=dtype) if spec.enable_qk_norm else None
    bias = torch.zeros((spec.total_qkv_heads * spec.head_dim,), device=device, dtype=dtype) if spec.enable_qkv_bias else None

    for _ in range(args.warmup):
        _ = unfused_post_qkv_torch(
            qkv, cos, sin, slot_mapping, k_cache, v_cache,
            spec.num_q_heads, spec.num_kv_heads, spec.head_dim, args.block_size,
            q_norm_weight=qw, k_norm_weight=kw, qkv_bias=bias,
        )
    sync()

    t0 = time.perf_counter()
    for _ in range(args.iters):
        _ = unfused_post_qkv_torch(
            qkv, cos, sin, slot_mapping, k_cache, v_cache,
            spec.num_q_heads, spec.num_kv_heads, spec.head_dim, args.block_size,
            q_norm_weight=qw, k_norm_weight=kw, qkv_bias=bias,
        )
    sync()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

    print(f"[Baseline Unfused Post-QKV] device={device} model={spec.name} "
          f"tokens={num_tokens} avg_latency={avg_ms:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
