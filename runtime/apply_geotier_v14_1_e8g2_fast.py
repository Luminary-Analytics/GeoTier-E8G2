#!/usr/bin/env python3
"""
GeoTier v14.1 Small-Batch E8G2 Fast Attention CUDA Patcher (`apply_geotier_v14_1_e8g2_fast.py`).

Integrates Steve Heller's third MIT-licensed CUDA kernel patch
(`contrib/e8g2_fast_v13/e8g2_fast.patch`, Copyright (c) 2026 StreamingKV LLC):

  - Adds `mul_mat_vec_e8g2_rotated_fast_kernel<dst_t, NCOLS, NR0, AHEAD, PAIRS>`
    to `ggml/src/ggml-cuda/e8g2.cu` on top of `apply_geotier_v13_2_prerot.py` for
    plain `MUL_MAT` (`!HAS_GATE && ids == nullptr && ncols in 1..8`, e.g., Kimi
    attention decode projections).
  - Bit-identical arithmetic (exact same FP32 FMA & warp-shuffle order; verified
    81/81 cases bit-identical on RTX 3090 & RTX 5090 Laptop, 16/16 test-backend-ops).
  - Uses single-multiply FP16 sign extraction, tuned `NR0 = 5..7` rows/warp, and
    per-`ncols` lookahead/paired-block unrolling (`1.0x-1.61x` single-call speedup
    on RTX 3090 Kimi attention shapes).
  - Runtime toggle: `GGML_CUDA_E8G2_FAST=0` disables it cleanly (falling back to
    `mul_mat_vec_e8g2_rotated_kernel`); `GGML_CUDA_E8G2_ROTATE_ONCE=0` disables both.
  - Extends `tests/test-e8g2-rotate-once.cpp` to verify bit-identical output across
    all three settings (`rotate per pair`, `rotate once`, `fast`).

Usage:
    python3 apply_geotier_v14_1_e8g2_fast.py /path/to/llama-cpp-e8g2
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PATCH_FILE = (
    Path(__file__).resolve().parent
    / "contrib/e8g2_fast_v13/e8g2_fast.patch"
)


def apply(repo: Path) -> None:
    assert PATCH_FILE.exists(), f"Missing Steve Heller patch: {PATCH_FILE}"
    e8g2_cu = repo / "ggml/src/ggml-cuda/e8g2.cu"
    txt = e8g2_cu.read_text(encoding="utf-8")

    if "mul_mat_vec_e8g2_rotated_fast_kernel" in txt:
        print("[skip] Steve Heller's e8g2_fast.patch already applied")
        return

    if "launch_mul_mat_vec_e8g2_rotated" not in txt:
        raise RuntimeError(
            "apply_geotier_v14_1_e8g2_fast.py requires apply_geotier_v13_2_prerot.py "
            "to be applied first (missing launch_mul_mat_vec_e8g2_rotated in e8g2.cu)"
        )

    print("[1/1] Applying Steve Heller's e8g2_fast.patch (StreamingKV LLC, MIT)...")
    subprocess.run(["git", "-C", str(repo), "apply", str(PATCH_FILE)], check=True)
    print("\nSUCCESS: GeoTier v14.1 Small-Batch E8G2 Fast Attention kernel applied cleanly!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_geotier_v14_1_e8g2_fast.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
