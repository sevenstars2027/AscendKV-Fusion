"""Ascend 910B (A2, 192 KB UB per AIV) Memory Budget Verifier.

Mirrors `estimate_fusion_ub_bytes()` in `include/ascendkv/kv_contract.h` and checks
all target Qwen3 / Qwen2.5 configurations under single & double buffering.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from ascendkv.reference import ModelSpec, QWEN25_7B, QWEN3_4B, QWEN3_8B  # noqa: E402

ASCEND_910B_UB_BYTES = 192 * 1024
SAFE_UB_LIMIT_BYTES = ASCEND_910B_UB_BYTES - 16 * 1024  # 176 KB safe limit
ALIGN_BYTES = 32


def align_up(value: int, alignment: int = ALIGN_BYTES) -> int:
    return (value + alignment - 1) // alignment * alignment


def estimate_ub_bytes(
    spec: ModelSpec,
    tile_tokens: int,
    buffer_num: int,
    elem_bytes: int = 2,
) -> int:
    qkv_tile_b = align_up(tile_tokens * spec.total_qkv_heads * spec.head_dim * elem_bytes)
    cos_sin_b = 2 * align_up(tile_tokens * spec.head_dim * elem_bytes)
    queue_b = buffer_num * (qkv_tile_b + cos_sin_b + qkv_tile_b)

    fp32_scratch_b = 5 * align_up(spec.head_dim * 4)
    norm_w_b = 2 * align_up(spec.head_dim * 4) if spec.enable_qk_norm else 0
    bias_b = align_up(spec.total_qkv_heads * spec.head_dim * elem_bytes) if spec.enable_qkv_bias else 0
    return queue_b + fp32_scratch_b + norm_w_b + bias_b


def max_safe_tile_tokens(spec: ModelSpec, buffer_num: int, elem_bytes: int = 2) -> tuple[int, int]:
    best_t, best_ub = 0, 0
    for t in range(1, 33):
        ub = estimate_ub_bytes(spec, t, buffer_num, elem_bytes)
        if ub <= SAFE_UB_LIMIT_BYTES:
            best_t, best_ub = t, ub
        else:
            break
    return best_t, best_ub


def main() -> int:
    parser = argparse.ArgumentParser(description="Ascend 910B 192 KB UB budget checker")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any model fails UB fit")
    args = parser.parse_args()

    print(f"Ascend 910B Single-AIV UB Limit: {ASCEND_910B_UB_BYTES / 1024:.0f} KB "
          f"(Safe Budget: {SAFE_UB_LIMIT_BYTES / 1024:.0f} KB)\n")
    print(f"{'Model':<12} | {'Mode':<14} | {'Max tile_tokens':<15} | {'UB Used (KB)':<13} | {'Headroom (KB)':<13}")
    print("-" * 78)

    ok = True
    for spec in (QWEN3_8B, QWEN3_4B, QWEN25_7B):
        for buf_num, label in ((1, "v1/v2 (BUF=1)"), (2, "v3/v4 (BUF=2)")):
            best_t, ub_b = max_safe_tile_tokens(spec, buf_num)
            headroom_kb = (ASCEND_910B_UB_BYTES - ub_b) / 1024.0
            print(f"{spec.name:<12} | {label:<14} | {best_t:<15} | {ub_b / 1024.0:<13.2f} | {headroom_kb:<13.2f}")
            if best_t < 1:
                ok = False

    if args.check and not ok:
        print("\nERROR: One or more models failed Ascend 910B 192 KB UB safety check!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
