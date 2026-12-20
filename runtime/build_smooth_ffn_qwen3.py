#!/usr/bin/env python3
"""
Smooth-ffn_norm (AWQ / SmoothQuant-style zero-overhead invariant channel pre-scaling)
for Qwen3-30B-A3B MoE quantization into pure E8G2 and GeoTier-Ultra165 (IQ1_S + E8G2).

Mathematical invariance (exact, zero extra bytes, zero runtime kernel changes):
  In Qwen3-MoE, `x = RMSNorm(h) * blk.L.ffn_norm.weight` feeds ONLY:
    - blk.L.ffn_gate_inp.weight  (router)
    - blk.L.ffn_gate_exps.weight (128 experts)
    - blk.L.ffn_up_exps.weight   (128 experts)
  For any positive channel scale vector s[0..2047]:
    ffn_norm[j]          <- ffn_norm[j] / s[j]
    ffn_gate_inp[:, j]   <- ffn_gate_inp[:, j] * s[j]
    ffn_gate_exps[:,:,j] <- ffn_gate_exps[:,:,j] * s[j]
    ffn_up_exps[:,:,j]   <- ffn_up_exps[:,:,j] * s[j]
    imatrix in_sum2[e,j] <- in_sum2[e,j] / (s[j]^2)
  This preserves every router logit and SwiGLU activation bit-for-bit before quantization,
  while transferring 100x-1000x residual-stream channel outliers from activations into weights
  so block-256 RHT-256 E8G2 and 1.56-bpw IQ1_S allocate higher SNR to critical channels!
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def dequant_q8_0(raw_u8: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Exact Q8_0 dequantization (block = 32: fp16 scale d + 32 int8 qs = 34 bytes)."""
    n_elems = int(np.prod(shape))
    n_blocks = n_elems // 32
    blk = raw_u8.reshape(n_blocks, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blocks, 1]
    qs = blk[:, 2:].view(np.int8).astype(np.float32)           # [n_blocks, 32]
    return (d * qs).reshape(shape)


def quant_q8_0(arr_f32: np.ndarray) -> np.ndarray:
    """Exact Q8_0 quantization (34 bytes per 32 floats)."""
    n_elems = arr_f32.size
    n_blocks = n_elems // 32
    x = arr_f32.reshape(n_blocks, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = amax / 127.0
    d_f16 = d.astype(np.float16)
    d_rec = d_f16.astype(np.float32)
    inv_d = np.where(d_rec > 0, 1.0 / d_rec, 0.0)
    qs = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--src-q8", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--out-q8", required=True)
    ap.add_argument("--out-imatrix", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--clamp-max", type=float, default=4.0)
    args = ap.parse_args()

    sys.path.insert(0, args.gguf_py)
    import gguf

    t0 = time.time()
    print(f"Copying {args.src_q8} -> {args.out_q8} ...", flush=True)
    shutil.copyfile(args.src_q8, args.out_q8)
    shutil.copyfile(args.imatrix, args.out_imatrix)

    # 1. Load imatrix channel activation energies H_j for each layer L
    im_reader = gguf.GGUFReader(args.out_imatrix, mode="r+")
    im_tensors = {t.name: t for t in im_reader.tensors}

    scales_by_layer: dict[int, np.ndarray] = {}
    for l in range(48):
        s2_t = im_tensors[f"blk.{l}.ffn_gate_exps.weight.in_sum2"]
        cnt_t = im_tensors[f"blk.{l}.ffn_gate_exps.weight.counts"]
        s2 = np.array(s2_t.data, dtype=np.float32)   # [128, 2048] or [2048*128]
        cnt = np.array(cnt_t.data, dtype=np.float32) # [128]
        # Reshape robustly to [n_exp, d_model]
        d_model = 2048
        s2_2d = s2.reshape(-1, d_model)
        cnt_1d = np.maximum(cnt.reshape(-1, 1), 1.0)
        # Weighted average E[x_j^2] across all routed tokens in layer l
        tot_tok = float(np.sum(cnt_1d))
        h_j = np.sum(s2_2d, axis=0) / max(tot_tok, 1.0)  # [2048]
        rms_j = np.sqrt(np.maximum(h_j, 1e-12))
        med = float(np.median(rms_j))
        s = np.clip((rms_j / max(med, 1e-8)) ** args.alpha, 1.0 / args.clamp_max, args.clamp_max).astype(np.float32)
        scales_by_layer[l] = s

        # Update imatrix in_sum2 for gate, up, and gate_inp consistently: in_sum2[j] /= s[j]^2
        inv_s2 = (1.0 / (s * s)).astype(np.float32)
        for suffix in ("ffn_gate_exps.weight.in_sum2", "ffn_up_exps.weight.in_sum2", "ffn_gate_inp.weight.in_sum2"):
            k = f"blk.{l}.{suffix}"
            if k in im_tensors:
                arr = np.array(im_tensors[k].data, dtype=np.float32)
                arr_2d = arr.reshape(-1, d_model) * inv_s2[None, :]
                im_tensors[k].data[:] = arr_2d.reshape(im_tensors[k].data.shape)

    im_reader.data.flush()
    del im_reader
    print(f"Computed & updated smoothed imatrix across 48 layers (alpha={args.alpha}, clamp={args.clamp_max}) in {time.time()-t0:.1f}s", flush=True)
    for l in (0, 12, 24, 36, 47):
        s = scales_by_layer[l]
        print(f"  L{l:02d}: scale min={s.min():.3f} med={np.median(s):.3f} p95={np.percentile(s,95):.3f} max={s.max():.3f}", flush=True)

    # 2. Apply exact invariant scaling to ffn_norm, ffn_gate_inp, ffn_gate_exps, ffn_up_exps
    r = gguf.GGUFReader(args.out_q8, mode="r+")
    tmap = {t.name: t for t in r.tensors}
    for l in range(48):
        s = scales_by_layer[l]
        # ffn_norm: F32 [2048] -> divide by s
        tn = tmap[f"blk.{l}.ffn_norm.weight"]
        assert tn.tensor_type == gguf.GGMLQuantizationType.F32
        vn = np.array(tn.data, dtype=np.float32)
        tn.data[:] = (vn / s).astype(np.float32)

        # ffn_gate_inp: F32 [128, 2048] (gguf shape [2048, 128]) -> multiply input dim 2048 by s
        tg = tmap[f"blk.{l}.ffn_gate_inp.weight"]
        assert tg.tensor_type == gguf.GGMLQuantizationType.F32
        vg = np.array(tg.data, dtype=np.float32).reshape(-1, 2048)
        tg.data[:] = (vg * s[None, :]).reshape(tg.data.shape).astype(np.float32)

        # ffn_gate_exps & ffn_up_exps: Q8_0 [128, 768, 2048] -> multiply last dim (2048) by s
        for pname in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
            te = tmap[f"blk.{l}.{pname}"]
            assert te.tensor_type == gguf.GGMLQuantizationType.Q8_0
            raw = np.array(te.data, dtype=np.uint8)
            w = dequant_q8_0(raw, (128, 768, 2048))
            w *= s[None, None, :]
            te.data[:] = quant_q8_0(w).reshape(te.data.shape)

        if (l + 1) % 8 == 0:
            print(f"  Smoothed layers 0..{l} ({time.time()-t0:.1f}s)", flush=True)

    r.data.flush()
    del r
    print(f"DONE building Smooth-ffn_norm Q8_0 -> {args.out_q8} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
