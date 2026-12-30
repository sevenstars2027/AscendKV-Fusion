"""Ascend 910B Roofline Ceiling & PCIe/HBM Overlap Physical Boundary Analyzer.

Quantifies:
1. Unfused vs Fused Post-QKV GM memory traffic & physically defensible speedup ceiling.
2. Decode 1D vs 2D AIV utilization on 910B3 (40 AIV) / 910B1-B2 (48 AIV).
3. PCIe 4.0 vs HBM bandwidth budget: exact cold blocks admissible per layer without stalling NPU.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from ascendkv.reference import ModelSpec, QWEN25_7B, QWEN3_4B, QWEN3_8B  # noqa: E402

MODELS = {
    "qwen3-8b": QWEN3_8B,
    "qwen3-4b": QWEN3_4B,
    "qwen2.5-7b": QWEN25_7B,
}


def post_qkv_traffic_bytes(spec: ModelSpec, num_tokens: int, elem_bytes: int = 2) -> tuple[int, int]:
    """Compare GM bytes moved in Unfused vs Fused Post-QKV Vector stage."""
    q_b = num_tokens * spec.num_q_heads * spec.head_dim * elem_bytes
    kv_b = num_tokens * spec.num_kv_heads * spec.head_dim * elem_bytes  # K or V
    qkv_b = q_b + 2 * kv_b
    cs_b = 2 * num_tokens * spec.head_dim * elem_bytes

    # Fused: read qkv + cos/sin once; write q_out + scatter-write k_cache + v_cache once
    fused_b = qkv_b + cs_b + q_b + 2 * kv_b

    # Unfused chain:
    # 1. Optional Bias/Split: read qkv (+bias), write q, k, v => 2 * qkv_b
    # 2. Optional QK-Norm: read q, k, write q, k => 2 * (q_b + kv_b)
    # 3. RoPE: read q, k, cos, sin, write q, k => 2 * (q_b + kv_b) + cs_b
    # 4. ReshapeAndCache: read k, v, write k_cache, v_cache => 4 * kv_b
    unfused_b = 2 * qkv_b + (2 * (q_b + kv_b) if spec.enable_qk_norm else 0) + (2 * (q_b + kv_b) + cs_b) + 4 * kv_b
    return unfused_b, fused_b


def main() -> int:
    parser = argparse.ArgumentParser(description="Ascend 910B Roofline & Overlap Analyzer")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="qwen3-8b")
    parser.add_argument("--hbm-bw-gbps", type=float, default=1400.0, help="910B effective HBM BW (GB/s)")
    parser.add_argument("--pcie-bw-gbps", type=float, default=24.0, help="PCIe 4.0 x16 effective BW (GB/s)")
    parser.add_argument("--aiv-cores", type=int, default=48, help="48 for 910B1/B2, 40 for 910B3")
    parser.add_argument("--check", action="store_true", help="Assert physical bounds for CI")
    args = parser.parse_args()

    spec = MODELS[args.model]
    print(f"=== Ascend 910B Roofline & Overlap Report ({spec.name}) ===")
    print(f"Config: L={spec.num_layers}, Hq={spec.num_q_heads}, Hkv={spec.num_kv_heads}, "
          f"D={spec.head_dim}, QK-Norm={spec.enable_qk_norm}, QKV-Bias={spec.enable_qkv_bias}\n")

    print("[1] Post-QKV Memory Traffic Compression (Memory-Bound Roofline Ceiling)")
    print(f"{'Tokens':<8} | {'Unfused (MB)':<13} | {'Fused (MB)':<11} | {'Traffic Cut':<12} | {'Fused Ideal @ HBM (us)':<22}")
    print("-" * 76)
    ratios = []
    for tok in (1, 8, 64, 1024, 4096, 8192):
        unfused_b, fused_b = post_qkv_traffic_bytes(spec, tok)
        ratio = unfused_b / fused_b
        ratios.append(ratio)
        ideal_us = fused_b / (args.hbm_bw_gbps * 1e3)  # GB/s = 1e3 bytes/us
        print(f"{tok:<8} | {unfused_b / 1e6:<13.3f} | {fused_b / 1e6:<11.3f} | {ratio:<11.2f}x | {ideal_us:<22.2f}")

    print("\n[2] Decode Small-Batch AIV Utilization: Naive 1D vs Dual-Mode 2D Tiling")
    print(f"{'Batch':<8} | {'1D Active AIV':<15} | {'1D Util (%)':<12} | {'2D Active AIV':<15} | {'2D Util (%)':<12}")
    print("-" * 72)
    for batch in (1, 2, 4, 8, 16, 32):
        aiv_1d = min(batch, args.aiv_cores)
        aiv_2d = min(batch * spec.total_qkv_heads, args.aiv_cores)
        print(f"{batch:<8} | {aiv_1d:<15} | {100.0 * aiv_1d / args.aiv_cores:<12.1f} | "
              f"{aiv_2d:<15} | {100.0 * aiv_2d / args.aiv_cores:<12.1f}")

    block_bytes = spec.kv_block_bytes(block_size=16, elem_bytes=2)
    print(f"\n[3] Dual-Stream Async Overlap Admission Table (16-tok block = {block_bytes // 1024} KB, PCIe = {args.pcie_bw_gbps} GB/s)")
    print(f"{'Scenario':<28} | {'Layer Compute (us)':<18} | {'Max Admissible Blocks':<21} | {'Max Cold Tokens':<15}")
    print("-" * 92)
    scenarios = [
        ("Decode Small Batch (B=8)", 500.0),
        ("Decode Large Batch (B=64)", 1200.0),
        ("Chunked Prefill (T=1024)", 3500.0),
        ("Long Prefill (T=4096)", 14000.0),
    ]
    for name, comp_us in scenarios:
        # 90% safety factor, 10 us coalesced launch overhead
        usable_us = max(0.0, comp_us * 0.90 - 10.0)
        max_blocks = int(math.floor((usable_us * args.pcie_bw_gbps * 1e3) / block_bytes))
        print(f"{name:<28} | {comp_us:<18.1f} | {max_blocks:<21} | {max_blocks * 16:<15}")

    if args.check:
        min_expected = 2.5 if spec.enable_qk_norm else 2.0
        assert min(ratios) >= min_expected, (
            f"Expected >={min_expected:.1f}x GM traffic reduction, got {min(ratios):.2f}x"
        )
        assert min(4 * spec.total_qkv_heads, args.aiv_cores) == args.aiv_cores
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
