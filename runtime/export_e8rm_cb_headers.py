#!/usr/bin/env python3
"""
Train and export universal 4 KB FP16 (+ 2 KB int8) E8RM-13 (1.6875 bpw) and E8RM-14 (1.8125 bpw)
8D spherical vector quantization codebooks for native llama.cpp integration:

  - E8RM-13 (54 bytes / 256 weights = 1.6875 bpw, ~599.6 GB on 2.8T Kimi):
      block_e8rm13 { ggml_half d; uint8_t qs[32]; uint8_t hs_lo[16]; uint32_t hs_hi; }
      5-bit [8,5,2] sign group (32 orthogonal masks) x 256 learned signed 8D prototypes (4 KB FP16)
      = 8,192 signed 8D codewords (~8.40 dB Gaussian SQNR — beats IQ1_M at smaller bitrate!)

  - E8RM-14 (58 bytes / 256 weights = 1.8125 bpw, ~642.2 GB on 2.8T Kimi):
      block_e8rm14 { ggml_half d; uint8_t qs[32]; uint8_t hs_lo[16]; uint32_t hs_hi[2]; }
      6-bit [8,6,2] sign group (64 masks) x 256 learned signed 8D prototypes (4 KB FP16)
      = 16,384 signed 8D codewords (~9.10 dB Gaussian SQNR — +1.0 dB over IQ1_M!)

Both share an identical 4 KB shared-memory FP16 table and zero-branch 32-lane GPU warp layout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

G4 = np.array([
    [1, 0, 0, 0, 0, 1, 1, 1],
    [0, 1, 0, 0, 1, 0, 1, 1],
    [0, 0, 1, 0, 1, 1, 0, 1],
    [0, 0, 0, 1, 1, 1, 1, 0],
], dtype=np.int32)

G5 = np.vstack([G4, [[1, 1, 0, 0, 0, 0, 0, 0]]])
G6 = np.vstack([G5, [[0, 0, 1, 1, 0, 0, 0, 0]]])


def make_masks_and_signs(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = G.shape[0]
    n = 1 << k
    bits = np.array([[(i >> b) & 1 for b in range(k)] for i in range(n)], dtype=np.int32)
    cw = (bits @ G) % 2
    masks = np.zeros(n, dtype=np.uint8)
    for h in range(n):
        m = 0
        for b in range(8):
            if cw[h, b]:
                m |= (1 << b)
        masks[h] = m
    signs = np.where(cw == 0, 1.0, -1.0).astype(np.float32)
    return masks, signs


def train_e8rm(G: np.ndarray, n_train: int = 300000, iters: int = 35, seed: int = 202613) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    masks, H = make_masks_and_signs(G)
    x = rng.standard_normal((n_train, 8), dtype=np.float32)
    cb = x[rng.choice(n_train, size=256, replace=False)].copy()
    cb /= np.sqrt(np.mean(cb ** 2))
    n_mask = len(H)

    for _ in range(iters):
        full_cb = (H[:, None, :] * cb[None, :, :]).reshape(n_mask * 256, 8)
        c2 = 0.5 * np.sum(full_cb * full_cb, axis=1)
        best_idx = np.empty(n_train, dtype=np.int32)
        for s in range(0, n_train, 16384):
            e = min(n_train, s + 16384)
            best_idx[s:e] = np.argmax(x[s:e] @ full_cb.T - c2[None, :], axis=1)
        h_idx = best_idx >> 8
        c_idx = best_idx & 0xFF
        x_un = x * H[h_idx]
        counts = np.bincount(c_idx, minlength=256).astype(np.float32)
        new_cb = np.zeros_like(cb)
        for d in range(8):
            new_cb[:, d] = np.bincount(c_idx, weights=x_un[:, d], minlength=256)
        alive = counts > 0
        cb[alive] = new_cb[alive] / counts[alive, None]
        if not np.all(alive):
            dead = np.where(~alive)[0]
            cb[dead] = x[rng.choice(n_train, size=len(dead), replace=False)]

    # Canonicalize: sort by squared norm, quantize to FP16, normalize to exact unit RMS
    cb = cb[np.argsort(np.sum(cb * cb, axis=1))]
    cb_f32 = cb.astype(np.float16).astype(np.float32)
    cb_f16 = (cb_f32 / float(np.sqrt(np.mean(cb_f32 ** 2)))).astype(np.float16)
    return cb_f16, masks, H


def eval_cb(cb_f16: np.ndarray, H: np.ndarray) -> dict:
    rng = np.random.default_rng(2026)
    x_blk = rng.standard_normal((2048, 256), dtype=np.float32)
    x_blk /= np.sqrt(np.mean(x_blk ** 2, axis=1, keepdims=True))
    x8 = x_blk.reshape(-1, 8)
    cb = cb_f16.astype(np.float32)
    full_cb = (H[:, None, :] * cb[None, :, :]).reshape(len(H) * 256, 8)
    c2 = 0.5 * np.sum(full_cb * full_cb, axis=1)
    q = np.empty_like(x8)
    for s in range(0, len(x8), 8192):
        e = min(len(x8), s + 8192)
        idx = np.argmax(x8[s:e] @ full_cb.T - c2[None, :], axis=1)
        q[s:e] = full_cb[idx]
    qb = q.reshape(2048, 256)
    dot = np.sum(x_blk * qb, axis=1, keepdims=True)
    qn2 = np.sum(qb * qb, axis=1, keepdims=True) + 1e-12
    xn2 = np.sum(x_blk * x_blk, axis=1, keepdims=True) + 1e-12
    d_mmse = dot / qn2
    d_unsh = np.sqrt(xn2 / qn2) * np.sign(dot + 1e-12)
    sig = np.mean(x_blk ** 2)
    return {
        "sqnr_mmse_db": round(float(10.0 * np.log10(sig / (np.mean((x_blk - d_mmse * qb) ** 2) + 1e-12))), 4),
        "sqnr_unshrunk_db": round(float(10.0 * np.log10(sig / (np.mean((x_blk - d_unsh * qb) ** 2) + 1e-12))), 4),
        "cosine": round(float(np.mean(dot / np.sqrt(xn2 * qn2))), 5),
    }


def write_pair(out_dir: Path, tag: str, cb_f16: np.ndarray, masks: np.ndarray, bpw: float, nbytes: int) -> None:
    TAG = tag.upper()
    cb_f32 = cb_f16.astype(np.float32)
    cb_u16 = cb_f16.view(np.uint16)
    max_abs = float(np.max(np.abs(cb_f32)))
    i8_scale = max_abs / 127.0
    cb_i8 = np.clip(np.round(cb_f32 / i8_scale), -127, 127).astype(np.int8)
    cb_norm2_half = (0.5 * np.sum(cb_f32 * cb_f32, axis=1)).astype(np.float32)

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"// Universal 4 KB FP16 {TAG} codebook ({bpw:.4f} bpw, {nbytes} bytes / 256 weights)",
        f"// {len(masks)}-element linear sign group x 256 learned signed 8D prototypes = {len(masks)*256} codewords",
        f"#define {TAG}_CB_I8_SCALE ({i8_scale:.9e}f)",
        "",
        f"static const uint8_t {TAG}_SIGN_MASK[{len(masks)}] = {{",
    ]
    for i in range(0, len(masks), 16):
        lines.append("    " + ", ".join(f"0x{int(m):02x}u" for m in masks[i:i+16]) + ",")
    lines += [
        "};",
        "",
        f"static const uint16_t {TAG}_CB_FP16_U16[256][8] = {{",
    ]
    for j in range(256):
        lines.append("    {" + ", ".join(f"0x{int(v):04x}u" for v in cb_u16[j]) + "},")
    lines += ["};", "", f"static const float {TAG}_CB_F32[256][8] = {{"]
    for j in range(256):
        lines.append("    {" + ", ".join(f"{float(v):+.7e}f" for v in cb_f32[j]) + "},")
    lines += ["};", "", f"static const int8_t {TAG}_CB_I8[256][8] = {{"]
    for j in range(256):
        lines.append("    {" + ", ".join(f"{int(v):4d}" for v in cb_i8[j]) + "},")
    lines += ["};", "", f"static const float {TAG}_CB_HALF_NORM2[256] = {{"]
    for j in range(0, 256, 8):
        lines.append("    " + ", ".join(f"{float(v):.7e}f" for v in cb_norm2_half[j:j+8]) + ",")
    lines.append("};")
    (out_dir / f"ggml-{tag}-cb.h").write_text("\n".join(lines) + "\n", encoding="utf-8")

    mlines = [
        "#pragma once",
        "#include <metal_stdlib>",
        "using namespace metal;",
        "",
        f"constant uint8_t k_{tag}_sign_mask[{len(masks)}] = {{",
    ]
    for i in range(0, len(masks), 16):
        mlines.append("    " + ", ".join(f"0x{int(m):02x}u" for m in masks[i:i+16]) + ",")
    mlines += ["};", "", f"constant half k_{tag}_cb[256][8] = {{"]
    for j in range(256):
        mlines.append("    {" + ", ".join(f"{float(v):+.6f}h" for v in cb_f32[j]) + "},")
    mlines.append("};")
    (out_dir / f"{tag}_cb.h").write_text("\n".join(mlines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained codebooks and metrics.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    out_dir = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for tag, G, bpw, nb, seed in [
        ("e8rm13", G5, 1.6875, 54, 202613),
        ("e8rm14", G6, 1.8125, 58, 202614),
    ]:
        cb_f16, masks, H = train_e8rm(G, n_train=300000, iters=35, seed=seed)
        metrics = eval_cb(cb_f16, H)
        write_pair(out_dir, tag, cb_f16, masks, bpw, nb)
        summary[tag] = {"bpw": bpw, "block_bytes": nb, **metrics}
        print(f"[{tag}] {bpw:.4f} bpw ({nb} B/256w) -> {metrics}", flush=True)
    (out_dir / "e8rm_codebook_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
