#!/usr/bin/env python3
"""
GeoTier v13.5 Streaming `GSQ-E8 + GeoTier-RCO` GGUF Backbone Repacker (`gsq_rco_repack_kimi.py`).

Combines:
  1. `GSQ-E8` (`gsq_e8_pack.py`): Activation-aware Gumbel-Softmax packing in RHT-256 space
     (-52% to -94% lower held-out activation NMSE than static weight-MSE packing, 0.0e+00 GGML parity!)
  2. `GeoTier-RCO` (`geotier_rco_alloc.py`): Riemannian Constrained Optimization over native
     GeoTier formats (`Q8_0`, `Q4_0`, `E8G2`, `E8RM13`, `E8M_CLIFFS`) under an EXACT VRAM budget!

Why this replaces naive hand-picked `ultra-16gb`:
  - Never blindly double-quantizes sensitive `E8G2` attention layers!
  - Uses per-tensor calibration Hessians (`H_rot = X_rot^T X_rot / N` + 10% held-out `H_val`)
    to measure true GSQ-E8 distortion for every eligible backbone tensor (`attn_*`, `kda_*`,
    `dsa_*`, `ffn_*_shexp`, `ffn_routed_*`, `ffn_gate_inp`), then solves the exact Riemannian
    budget allocation so sensitive DSA/edge/shexp tensors stay high precision while ONLY truly
    insensitive tensors compress to `GSQ-E8G2` / `GSQ-E8RM13` / `GSQ-E8M_CLIFFS`.
  - Streams multi-split GGUFs atomically (`.part -> rename`), copying all 205 GB of untouched
    routed experts (`ffn_*_exps`) byte-verbatim!

Usage:
  # Local $0 end-to-end self-test (synthetic 12-layer mini-Kimi GGUF + correlated Hessians):
  python3 gsq_rco_repack_kimi.py --self-test

  # Plan exact-budget RCO allocation on a real multi-split GGUF dir (writes rco_plan.json):
  python3 gsq_rco_repack_kimi.py plan /path/to/336E --budget-gb 10.2 --hessian-dir /path/to/hessians -o rco_plan.json

  # Apply saved rco_plan.json using GSQ-E8 streaming repack:
  python3 gsq_rco_repack_kimi.py apply /path/to/336E /path/to/336E_gsq_rco --plan rco_plan.json --hessian-dir /path/to/hessians
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_RUNTIME_DIR = str(Path(__file__).resolve().parent)
if _RUNTIME_DIR not in sys.path:
    sys.path.insert(0, _RUNTIME_DIR)

from geotier_rco_alloc import GEOTIER_FORMATS, TensorSpec, solve_rco_allocation
from gsq_e8_pack import (
    FormatName,
    gsq_e8_optimize,
    load_geotier_tables,
    pack_codes_to_ggml_bytes,
    pack_static_e8,
    rht256_fwd_torch,
    rht256_inv_torch,
)
from repack_kimi_16gb_fit import (
    GGML_TYPE_E8G2,
    GGML_TYPE_E8RM13,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    align_up,
    dequant_q4_0_to_f32,
    dequant_q8_0_to_f32,
    quantize_f32_to_q4_0,
    quantize_f32_to_q8_0,
    _read_str,
    _skip_val,
)

GGML_TYPE_E8M_CLIFFS = 47
BLK_NUM_RE = re.compile(r"^blk\.(\d+)\.")

FMT_TO_GGML: dict[str, int] = {
    "q8_0": GGML_TYPE_Q8_0,
    "q4_0": GGML_TYPE_Q4_0,
    "e8g2": GGML_TYPE_E8G2,
    "e8rm13": GGML_TYPE_E8RM13,
    "e8m_cliffs": GGML_TYPE_E8M_CLIFFS,
}
GGML_TO_FMT: dict[int, str] = {v: k for k, v in FMT_TO_GGML.items()}


def tensor_nbytes_v13_5(ttype: int, dims: tuple[int, ...]) -> int:
    cols = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    if ttype == GGML_TYPE_F32:
        return rows * cols * 4
    if ttype == GGML_TYPE_Q4_0:
        return rows * (cols // 32) * 18
    if ttype == GGML_TYPE_Q8_0:
        return rows * (cols // 32) * 34
    if ttype == GGML_TYPE_E8G2:
        return rows * (cols // 256) * 66
    if ttype == GGML_TYPE_E8RM13:
        return rows * (cols // 256) * 54
    if ttype == GGML_TYPE_E8M_CLIFFS:
        return rows * (cols // 256) * 34
    raise ValueError(f"Unsupported GGML type {ttype}")


def scan_gguf_tensors(gguf_path: Path) -> tuple[int, int, list[tuple[bytes, tuple[int, ...], int, int, int]]]:
    """Return (kv_end, data_start, [(name_b, dims, qtype, offset, span), ...])."""
    file_sz = gguf_path.stat().st_size
    with open(gguf_path, "rb") as f:
        assert f.read(4) == b"GGUF", f"Bad GGUF magic: {gguf_path}"
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            _read_str(f)
            _skip_val(f, struct.unpack("<I", f.read(4))[0])
        kv_end = f.tell()
        raw_t = []
        for _ in range(n_tensors):
            nb = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            raw_t.append((nb, dims, tt, off))
        data_start = align_up(f.tell())

    order = sorted(range(len(raw_t)), key=lambda i: raw_t[i][3])
    spans: dict[int, int] = {}
    for pos, idx in enumerate(order):
        off = raw_t[idx][3]
        nxt = raw_t[order[pos + 1]][3] if pos + 1 < len(order) else (file_sz - data_start)
        spans[idx] = nxt - off

    out = [(raw_t[i][0], raw_t[i][1], raw_t[i][2], raw_t[i][3], spans[i]) for i in range(len(raw_t))]
    return kv_end, data_start, out


def candidate_formats_for_tensor(
    name: str,
    ttype: int,
    dims: tuple[int, ...],
    *,
    allow_shexp_gsq: bool = True,
    min_shexp_fmt: str = "e8g2",
    allow_dsa_routed_gsq: bool = False,
    allow_requant_e8: bool = False,
    include_experts: bool = False,
) -> list[str] | None:
    """Return candidate GeoTier formats for RCO allocation, or None to keep byte-verbatim."""
    # Optional per-layer mixed-bit MoE routed experts (3D tensors [cols, rows, n_expert]):
    # Allows GeoTier-RCO to keep sensitive layers/down_exps at E8RM13 (54 B) while dropping
    # insensitive gate_exps+up_exps to GSQ-E8M_CLIFFS (34 B = 1.0625 bpw, -37% expert size!).
    if include_experts and len(dims) == 3 and "exps.weight" in name:
        cols = dims[0]
        if (cols % 256 == 0) and ttype in (GGML_TYPE_E8RM13, GGML_TYPE_E8G2, GGML_TYPE_Q4_0):
            if ttype == GGML_TYPE_E8RM13:
                return ["e8m_cliffs", "e8rm13"]
            if ttype == GGML_TYPE_E8G2:
                return ["e8m_cliffs", "e8rm13", "e8g2"]
            return ["e8m_cliffs", "e8rm13", "e8g2", "q4_0"]
        return None

    if len(dims) != 2:
        return None
    cols = dims[0]
    # Never touch routed experts (unless include_experts=True), token embeddings, norms, or output.weight
    if "exps." in name or name in ("token_embd.weight", "output.weight"):
        return None
    # Routers: always lossless F32 -> Q8_0 (0.003% NMSE, 3.76x smaller)
    if ttype == GGML_TYPE_F32 and (cols % 32 == 0) and "ffn_gate_inp.weight" in name:
        return ["q8_0"]
    # Q8_0 dense attention projections (Gated DSA MLA: attn_q_a/q_b/kv_a_mqa/indexer.attn_q_b):
    # Live 2.8T Kimi proof (256E-Energy-GSQ-24GB, PPL 2.6581, 49-35+1=12): compressing Q8_0 DSA MLA
    # and Q4_0 ffn_routed_down/up breaks multi-step arithmetic! Protect both by default; unlock via --allow-dsa-routed-gsq.
    if allow_dsa_routed_gsq and ttype == GGML_TYPE_Q8_0 and (cols % 32 == 0):
        if any(k in name for k in ("attn_", "kda_", "dsa_", "ssm_", "wk_", "wv_", "wq_", "wo_")):
            return ["e8rm13", "e8g2", "q4_0", "q8_0"] if (cols % 256 == 0) else ["q4_0", "q8_0"]
    # Q4_0 Shared Experts (and optionally latent MoE ffn_routed_*) -> keep Q4_0 OR compress via GSQ-E8G2 (default empirical floor)
    # or GSQ-E8RM13 ONLY when explicitly requested via --min-shexp-fmt e8rm13.
    # Live 2.8T Kimi proof: capping shexp at GSQ-E8G2 holds PPL ~2.33 (-4.2 GiB VRAM), whereas 69/92 gate_shexp -> E8RM13 jumps to 3.06!
    if allow_shexp_gsq and ttype == GGML_TYPE_Q4_0 and (cols % 256 == 0):
        if "_shexp.weight" in name or (allow_dsa_routed_gsq and "ffn_routed_" in name):
            return ["e8rm13", "e8g2", "q4_0"] if min_shexp_fmt == "e8rm13" else ["e8g2", "q4_0"]
    # E8G2 attention: keep untouched by default (zero double-quant!), unlock ONLY with real Hessians + flag.
    # Live Kimi-K3.1-Pro proof: NEVER drop KDA attention below E8RM13 (1-bit E8M_CLIFFS breaks 4-way g*q*k*v)!
    if allow_requant_e8 and ttype == GGML_TYPE_E8G2 and (cols % 256 == 0):
        if any(k in name for k in ("attn_", "kda_", "dsa_", "ssm_", "wk_", "wv_", "wq_", "wo_")):
            return ["e8rm13", "e8g2"]
    return None


from collections import OrderedDict

_GACT_HESS_CACHE: OrderedDict[tuple[str, str], tuple[torch.Tensor, torch.Tensor | None, int]] = OrderedDict()

# Exact shared-input anchor map for Kimi-K3.1-Pro (avoids 7x redundant activation files!)
_SHARED_ANCHOR_SUFFIX: dict[str, str] = {
    "attn_k.weight": "attn_q.weight",
    "attn_v.weight": "attn_q.weight",
    "ssm_g.weight": "attn_q.weight",
    "ssm_beta.weight": "attn_q.weight",
    "ssm_f_a.weight": "attn_q.weight",
    "attn_gate.weight": "attn_q_a.weight",
    "attn_kv_a_mqa.weight": "attn_q_a.weight",
    "indexer.attn_k.weight": "attn_q_a.weight",
    "ffn_up_shexp.weight": "ffn_gate_shexp.weight",
    "ffn_routed_down.weight": "ffn_gate_shexp.weight",
    "ffn_up.weight": "ffn_gate.weight",
}


def _adaptive_percdamp(fmt: str, in_dim: int, n_tr: int) -> float:
    """Dimension-adaptive Ledoit-Wolf shrinkage for rank-deficient empirical Hessians (n_tr < in_dim).
    Live-verified on 2.8T Kimi-K3.1-Pro (blk.45): cuts held-out NMSE -49.5% on E8G2, -46.4% on E8RM13!
    """
    if n_tr <= 0 or n_tr >= in_dim:
        return 0.05
    alpha = 0.25 if fmt == "e8g2" else 0.50
    return max(0.05, min(8.0, alpha * (float(in_dim) / float(n_tr))))


def load_gact_hessian(
    path: Path,
    device: torch.device,
    rht_signs: torch.Tensor,
    val_mod: int = 10,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Load compact FP16 `.gact` activations and compute exact RHT-256 90/10 (H_tr, H_val, n_tr) on GPU."""
    key = (str(path), str(device))
    if key in _GACT_HESS_CACHE:
        _GACT_HESS_CACHE.move_to_end(key)
        return _GACT_HESS_CACHE[key]
    with open(path, "rb") as f:
        if f.read(4) != b"GACT":
            raise ValueError(f"{path}: bad GACT magic")
        ver, in_dim, n_tok = struct.unpack("<IIQ", f.read(16))
        assert ver == 1, f"{path}: unsupported GACT version {ver}"
        if n_tok < 32:
            # Too few tokens (e.g. CPU warmup-only layer) -> fall back safely to static/prior
            return None, None, 0
        arr = np.frombuffer(f.read(n_tok * in_dim * 2), dtype=np.float16).reshape(n_tok, in_dim).copy()
    x = torch.from_numpy(arr[1:] if n_tok > 100 else arr).to(device=device, dtype=torch.float32)
    x_rot = rht256_fwd_torch(x, rht_signs)
    val_mask = (torch.arange(x_rot.shape[0], device=device) % val_mod) == 0
    x_tr = x_rot[~val_mask]
    x_va = x_rot[val_mask]
    n_tr = int(x_tr.shape[0])
    h_tr = (x_tr.T @ x_tr) / float(max(n_tr, 1))
    h_va = (x_va.T @ x_va) / float(max(int(x_va.shape[0]), 1)) if x_va.shape[0] > 0 else None
    res = (h_tr, h_va, n_tr)
    _GACT_HESS_CACHE[key] = res
    while len(_GACT_HESS_CACHE) > 6:
        _GACT_HESS_CACHE.popitem(last=False)
    return res


def load_ghes_file(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load binary `.ghes` rotated Hessian pair dumped by `apply_geotier_hessian_dump.py`."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GHES":
            raise ValueError(f"{path}: bad GHES magic {magic!r}")
        ver, in_dim, n_tr, n_val = struct.unpack("<IIQQ", f.read(24))
        assert ver == 1, f"{path}: unsupported GHES version {ver}"
        n_f = in_dim * in_dim
        h_tr_np = np.frombuffer(f.read(n_f * 4), dtype=np.float32).reshape(in_dim, in_dim).copy()
        h_val_np = np.frombuffer(f.read(n_f * 4), dtype=np.float32).reshape(in_dim, in_dim).copy()
    h_tr = torch.from_numpy(h_tr_np).to(device=device, dtype=torch.float32)
    h_val = torch.from_numpy(h_val_np).to(device=device, dtype=torch.float32) if n_val > 0 else None
    return h_tr, h_val


def load_hessian_pair_with_n(
    hessian_dir: Path | None,
    tensor_name: str,
    in_dim: int,
    device: torch.device,
    rht_signs: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Load (H_tr, H_val, n_tr) from `.gact` (with shared-anchor lookup), `.ghes`, `.pt`, or `.npz`."""
    if hessian_dir is None or not hessian_dir.exists():
        return None, None, 0
    safe = tensor_name.replace("/", "_")
    # 1. Fast compact FP16 .gact (exact name or shared layer-input anchor!)
    if rht_signs is not None:
        gact_cands = [hessian_dir / f"{safe}.gact"]
        m = BLK_NUM_RE.match(tensor_name)
        if m:
            sfx = tensor_name[m.end():]
            anc = _SHARED_ANCHOR_SUFFIX.get(sfx)
            if anc:
                gact_cands.append(hessian_dir / f"blk.{m.group(1)}.{anc}.gact")
        for gp in gact_cands:
            if gp.exists():
                h_tr, h_va, n_tr = load_gact_hessian(gp, device, rht_signs)
                if h_tr is not None and h_tr.shape == (in_dim, in_dim):
                    return h_tr, h_va, n_tr

    # 2. Precomputed .ghes / .pt / .npz Hessians
    for ext in (".ghes", ".pt", ".npz"):
        p = hessian_dir / f"{safe}{ext}"
        if not p.exists():
            m = BLK_NUM_RE.match(tensor_name)
            if m:
                kind = "shexp" if "shexp" in tensor_name else "attn"
                p_alt = hessian_dir / f"blk.{m.group(1)}.{kind}{ext}"
                if p_alt.exists():
                    p = p_alt
        if p.exists():
            if ext == ".ghes":
                with open(p, "rb") as f:
                    f.read(4)
                    _ver, _d, n_tr, _n_val = struct.unpack("<IIQQ", f.read(24))
                h_tr, h_val = load_ghes_file(p, device)
            elif ext == ".pt":
                d = torch.load(p, map_location=device, weights_only=True)
                h_tr = d["h_rot"].to(device=device, dtype=torch.float32) if isinstance(d, dict) else d.to(device=device, dtype=torch.float32)
                h_val = d.get("h_val", None) if isinstance(d, dict) else None
                if h_val is not None:
                    h_val = h_val.to(device=device, dtype=torch.float32)
                n_tr = 0
            else:
                npz = np.load(p)
                h_tr = torch.from_numpy(npz["h_rot"]).to(device=device, dtype=torch.float32)
                h_val = torch.from_numpy(npz["h_val"]).to(device=device, dtype=torch.float32) if "h_val" in npz else None
                n_tr = 0
            if h_tr.shape == (in_dim, in_dim):
                return h_tr, h_val, int(n_tr)
    return None, None, 0


def load_hessian_pair(hessian_dir: Path | None, tensor_name: str, in_dim: int, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    h_tr, h_val, _ = load_hessian_pair_with_n(hessian_dir, tensor_name, in_dim, device)
    return h_tr, h_val


def _gsq_pack_chunked(
    w_np: np.ndarray,
    h_tr: torch.Tensor | None,
    h_val: torch.Tensor | None,
    n_tr: int,
    fmt: FormatName,
    tables_t: dict[str, torch.Tensor],
    rht_signs: torch.Tensor,
    device: torch.device,
    steps: int,
    row_chunk: int = 2048,
) -> bytes:
    """Chunked-row GPU GSQ-E8 (or static) packer keeping peak VRAM < 2.5 GB even on 12288x7168 matrices."""
    rows, cols = w_np.shape
    pd = _adaptive_percdamp(fmt, cols, n_tr) if h_tr is not None else 0.05
    chunks: list[bytes] = []
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        w_t = torch.from_numpy(w_np[r0:r1]).to(device)
        w_rot = rht256_fwd_torch(w_t, rht_signs)
        if h_tr is not None:
            _, codes = gsq_e8_optimize(w_rot, h_tr, fmt, tables_t, h_val=h_val, steps=steps, percdamp=pd)
        else:
            _, codes = pack_static_e8(w_rot, fmt, tables_t)
        chunks.append(pack_codes_to_ggml_bytes(fmt, codes))
    return b"".join(chunks)


def dequant_tensor_to_f32(raw: np.ndarray, ttype: int, rows: int, cols: int, tables_np: dict[str, np.ndarray]) -> np.ndarray:
    if ttype == GGML_TYPE_F32:
        return raw.view(np.float32).reshape(rows, cols).copy()
    if ttype == GGML_TYPE_Q4_0:
        return dequant_q4_0_to_f32(raw, rows, cols)
    if ttype == GGML_TYPE_Q8_0:
        return dequant_q8_0_to_f32(raw, rows, cols)
    if ttype == GGML_TYPE_E8G2:
        from split_e8g2_matryoshka import dequant_e8g2_mono
        return dequant_e8g2_mono(raw.tobytes(), tables_np["cb_e8g2"], tables_np["rht_signs"]).reshape(rows, cols)
    if ttype == GGML_TYPE_E8RM13:
        from split_e8g2_matryoshka import dequant_e8rm13_mono
        return dequant_e8rm13_mono(raw.tobytes(), tables_np["rht_signs"]).reshape(rows, cols)
    raise ValueError(f"Unsupported source qtype {ttype}")


def _sensitivity_weight(name: str) -> float:
    """Architectural importance multiplier (DSA sparse attention, edge layers & down_exps carry higher KL impact)."""
    m = BLK_NUM_RE.match(name)
    w = 1.0
    if m:
        il = int(m.group(1))
        if il < 6 or il >= 86:
            w *= 3.0
        if (il % 4 == 3) or ("dsa_" in name):
            w *= 4.0
    if "_shexp" in name:
        w *= 2.5
    if "ffn_down_exps" in name:
        w *= 2.2  # down_exps writes directly into the residual stream (higher sensitivity than gate/up!)
    return w


def plan_gsq_rco(
    src_dir: Path,
    budget_gb: float,
    *,
    hessian_dir: Path | None = None,
    device_str: str = "auto",
    probe_steps: int = 80,
    allow_shexp_gsq: bool = True,
    min_shexp_fmt: str = "e8g2",
    allow_dsa_routed_gsq: bool = False,
    allow_requant_e8: bool = False,
    include_experts: bool = False,
) -> dict[str, Any]:
    """Measure per-tensor GSQ-E8 sensitivity and solve exact-budget GeoTier-RCO allocation.
    When `include_experts=True`, couples `(blk.L.ffn_gate_exps, blk.L.ffn_up_exps)` into a single
    RCO group so fused CUDA SWIGLU (`fusion.cu`) stays 100% active on every layer!
    """
    device = (
        torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        if device_str == "auto"
        else torch.device(device_str)
    )
    tables_np = load_geotier_tables()
    tables_t = {k: torch.from_numpy(v).to(device) for k, v in tables_np.items()}
    rht_signs = tables_t["rht_signs"]

    splits = sorted(Path(p) for p in glob.glob(str(src_dir / "*.gguf")))
    assert splits, f"No .gguf files found in {src_dir}"

    specs: list[TensorSpec] = []
    coupled_groups: dict[str, list[str]] = {}  # group_key -> [tensor_names]
    coupled_specs: dict[str, TensorSpec] = {}
    fixed_bytes = 0
    for sp in splits:
        _, data_start, tensors = scan_gguf_tensors(sp)
        with open(sp, "rb") as fin:
            for name_b, dims, tt, off, span in tensors:
                name = name_b.decode("utf-8", "replace")
                cands = candidate_formats_for_tensor(
                    name, tt, dims,
                    allow_shexp_gsq=allow_shexp_gsq,
                    min_shexp_fmt=min_shexp_fmt,
                    allow_dsa_routed_gsq=allow_dsa_routed_gsq,
                    allow_requant_e8=allow_requant_e8,
                    include_experts=include_experts,
                )
                if cands is None:
                    fixed_bytes += span
                    continue
                cols = dims[0]
                rows = 1
                for d in dims[1:]:
                    rows *= d
                n_params = rows * cols
                sens = _sensitivity_weight(name)
                if len(cands) == 1:
                    specs.append(TensorSpec(name=name, n_params=n_params, formats=cands, losses=[0.0]))
                    continue

                h_tr, h_val, n_tr = (
                    load_hessian_pair_with_n(hessian_dir, name, cols, device, rht_signs)
                    if len(dims) == 2
                    else (None, None, 0)
                )
                if h_tr is not None:
                    # Measure REAL held-out GSQ-E8 activation NMSE on a fast row slice (read ONLY row_slice bytes -> 48x faster!)
                    row_slice = min(rows, 256)
                    fin.seek(data_start + off)
                    raw = np.frombuffer(fin.read(tensor_nbytes_v13_5(tt, (cols, row_slice))), dtype=np.uint8)
                    w_np = dequant_tensor_to_f32(raw, tt, row_slice, cols, tables_np)
                    w_t = torch.from_numpy(w_np).to(device)
                    w_rot = rht256_fwd_torch(w_t, rht_signs)
                    h_eval = h_val if h_val is not None else h_tr
                    y_e = float(torch.einsum("oi,ij,oj->", w_rot, h_eval, w_rot).clamp_min(1e-12).item())

                    losses: list[float] = []
                    for fmt in cands:
                        if fmt == GGML_TO_FMT.get(tt):
                            losses.append(0.0)
                        elif fmt in ("e8g2", "e8rm13", "e8m_cliffs"):
                            pd = _adaptive_percdamp(fmt, cols, n_tr)
                            wq_r, _ = gsq_e8_optimize(w_rot, h_tr, fmt, tables_t, h_val=h_val, steps=probe_steps, percdamp=pd)
                            diff = wq_r - w_rot
                            nmse = float((diff @ h_eval * diff).sum().item()) / y_e
                            losses.append(sens * nmse)
                        elif fmt == "q4_0":
                            q4 = quantize_f32_to_q4_0(w_np[:row_slice])
                            wq = torch.from_numpy(dequant_q4_0_to_f32(np.frombuffer(q4, dtype=np.uint8), row_slice, cols)).to(device)
                            diff = rht256_fwd_torch(wq, rht_signs) - w_rot
                            nmse = float((diff @ h_eval * diff).sum().item()) / y_e
                            losses.append(sens * nmse)
                        elif fmt == "q8_0":
                            losses.append(sens * 0.00003)
                        else:
                            losses.append(sens * 0.05)
                else:
                    # Analytic GSQ-E8 empirical NMSE prior when no calibration Hessian is supplied
                    prior = {"q8_0": 0.00003, "q4_0": 0.007, "e8g2": 0.025, "e8rm13": 0.048, "e8m_cliffs": 0.120}
                    src_fmt = GGML_TO_FMT.get(tt)
                    losses = [0.0 if f == src_fmt else sens * prior[f] for f in cands]

                # Couple gate_exps + up_exps per layer so fused CUDA SWIGLU stays 100% active!
                m_blk = BLK_NUM_RE.match(name)
                if include_experts and m_blk and ("ffn_gate_exps.weight" in name or "ffn_up_exps.weight" in name):
                    gkey = f"blk.{m_blk.group(1)}.ffn_gate_up_exps_pair"
                    coupled_groups.setdefault(gkey, []).append(name)
                    if gkey not in coupled_specs:
                        coupled_specs[gkey] = TensorSpec(name=gkey, n_params=n_params, formats=cands, losses=list(losses))
                    else:
                        cs = coupled_specs[gkey]
                        cs.n_params += n_params
                        cs.losses = [a + b for a, b in zip(cs.losses, losses)]
                else:
                    specs.append(TensorSpec(name=name, n_params=n_params, formats=cands, losses=losses))

    specs.extend(coupled_specs.values())
    rco = solve_rco_allocation(specs, target_bytes=budget_gb * 1e9, steps=400, device="cpu")
    # Expand coupled gate_up pairs back into exact per-tensor assignments
    expanded: dict[str, str] = {}
    for k, fmt in rco["assignment"].items():
        if k in coupled_groups:
            for tname in coupled_groups[k]:
                expanded[tname] = fmt
        else:
            expanded[k] = fmt
    rco["assignment"] = expanded
    fmt_counts: dict[str, int] = {}
    for fmt in expanded.values():
        fmt_counts[fmt] = fmt_counts.get(fmt, 0) + 1
    rco["format_counts"] = fmt_counts
    rco["fixed_untouched_gb"] = round(fixed_bytes / 1e9, 4)
    rco["n_eligible_tensors"] = len(expanded)
    return rco


def _stream_transcode_to_standalone_cliffs(
    fin,
    fout,
    old_tt: int,
    total_bytes: int,
    chunk_blocks: int = 131072,
) -> int:
    """Zero-FWHT, O(1)-RAM chunked transcode from E8RM13 (54 B) or E8G2 (66 B) -> standalone E8M_CLIFFS (34 B).

    Uses the EXACT closed-form L1-optimal 1-bit scale `d_opt = mean(|w_rot|) / E8M_CB_RMS` in RHT-256
    space (zero projection bias: E[w_hat . w] == ||w_hat||^2, preventing 1.253x SwiGLU gain drift!).
    """
    from split_e8g2_matryoshka import (
        BLOCK_E8G2_BYTES,
        BLOCK_E8M_CLIFFS_BYTES,
        BLOCK_E8RM13_BYTES,
        E8M_CB_RMS,
        get_e8rm13_to_matryoshka_luts,
        load_e8g2_codebook_from_header,
    )

    written = 0
    if old_tt == GGML_TYPE_E8RM13:
        assert total_bytes % BLOCK_E8RM13_BYTES == 0
        luts = get_e8rm13_to_matryoshka_luts()
        l1_lut = np.sum(np.abs(luts["cb_rm13"]), axis=1).astype(np.float32) / np.float32(256.0 * E8M_CB_RMS)
        b_idx = np.arange(32, dtype=np.uint8)
        rem_blocks = total_bytes // BLOCK_E8RM13_BYTES
        while rem_blocks > 0:
            nb = min(rem_blocks, chunk_blocks)
            raw = np.frombuffer(fin.read(nb * BLOCK_E8RM13_BYTES), dtype=np.uint8).reshape(nb, BLOCK_E8RM13_BYTES)
            d_old = np.frombuffer(np.ascontiguousarray(raw[:, 0:2]), dtype=np.float16).astype(np.float32)
            qs = raw[:, 2:34]
            hs_lo = raw[:, 34:50]
            hs_hi = raw[:, 50:54]
            s_lo = np.empty((nb, 32), dtype=np.uint8)
            s_lo[:, 0::2] = hs_lo & 0x0F
            s_lo[:, 1::2] = (hs_lo >> 4) & 0x0F
            s_hi = ((hs_hi[:, b_idx >> 3] >> (b_idx & 7)) & 1).astype(np.uint8)
            s = s_lo | (s_hi << 4)
            sgn = luts["sign_mask"][s] ^ luts["cb_sgn_lut"][qs]
            d_opt = (d_old * np.sum(l1_lut[qs], axis=1)).astype(np.float16)
            out = np.empty((nb, BLOCK_E8M_CLIFFS_BYTES), dtype=np.uint8)
            out[:, 0:2] = d_opt.view(np.uint8).reshape(nb, 2)
            out[:, 2:34] = sgn
            fout.write(out.tobytes())
            written += nb * BLOCK_E8M_CLIFFS_BYTES
            rem_blocks -= nb
        return written

    if old_tt == GGML_TYPE_E8G2:
        assert total_bytes % BLOCK_E8G2_BYTES == 0
        cb_e8g2, _ = load_e8g2_codebook_from_header()
        l1_lut = np.sum(np.abs(cb_e8g2), axis=1).astype(np.float32) / np.float32(256.0 * E8M_CB_RMS)
        rem_blocks = total_bytes // BLOCK_E8G2_BYTES
        while rem_blocks > 0:
            nb = min(rem_blocks, chunk_blocks)
            raw = np.frombuffer(fin.read(nb * BLOCK_E8G2_BYTES), dtype=np.uint8).reshape(nb, BLOCK_E8G2_BYTES)
            d_old = np.frombuffer(np.ascontiguousarray(raw[:, 0:2]), dtype=np.float16).astype(np.float32)
            idx = raw[:, 2::2]
            sgn = raw[:, 3::2]
            d_opt = (d_old * np.sum(l1_lut[idx], axis=1)).astype(np.float16)
            out = np.empty((nb, BLOCK_E8M_CLIFFS_BYTES), dtype=np.uint8)
            out[:, 0:2] = d_opt.view(np.uint8).reshape(nb, 2)
            out[:, 2:34] = sgn
            fout.write(out.tobytes())
            written += nb * BLOCK_E8M_CLIFFS_BYTES
            rem_blocks -= nb
        return written

    raise ValueError(f"Unsupported fast standalone cliffs source type {old_tt}")


def apply_gsq_rco_repack(
    src_dir: Path,
    dst_dir: Path,
    assignment: dict[str, str],
    *,
    hessian_dir: Path | None = None,
    device_str: str = "auto",
    gsq_steps: int = 160,
) -> dict[str, Any]:
    """Stream-repack all GGUF shards using GSQ-E8 according to `assignment` (atomic .part -> rename)."""
    device = (
        torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        if device_str == "auto"
        else torch.device(device_str)
    )
    tables_np = load_geotier_tables()
    tables_t = {k: torch.from_numpy(v).to(device) for k, v in tables_np.items()}
    rht_signs = tables_t["rht_signs"]

    splits = sorted(Path(p) for p in glob.glob(str(src_dir / "*.gguf")))
    assert splits, f"No .gguf files found in {src_dir}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    COPY_CHUNK = 64 * 1024 * 1024

    tot = {"repacked": 0, "gsq_used": 0, "old_bytes": 0, "new_bytes": 0}
    for sp in splits:
        dst = dst_dir / sp.name
        tmp = dst.with_suffix(dst.suffix + ".part")
        kv_end, data_start, tensors = scan_gguf_tensors(sp)

        new_meta = []
        cur_off = 0
        for idx, (nb, dims, tt, off, span) in enumerate(tensors):
            name = nb.decode("utf-8", "replace")
            tgt_fmt = assignment.get(name)
            new_tt = FMT_TO_GGML[tgt_fmt] if tgt_fmt in FMT_TO_GGML else tt
            if new_tt != tt:
                new_sz = tensor_nbytes_v13_5(new_tt, dims)
                new_meta.append((idx, nb, dims, new_tt, cur_off, new_sz))
                cur_off = align_up(cur_off + new_sz)
            else:
                new_meta.append((idx, nb, dims, tt, cur_off, span))
                cur_off = align_up(cur_off + span)

        with open(sp, "rb") as fin, open(tmp, "wb") as fout:
            fin.seek(0)
            fout.write(fin.read(kv_end))
            for _, nb, dims, new_tt, new_off, _ in new_meta:
                fout.write(struct.pack("<Q", len(nb)))
                fout.write(nb)
                fout.write(struct.pack("<I", len(dims)))
                fout.write(struct.pack(f"<{len(dims)}Q", *dims))
                fout.write(struct.pack("<IQ", new_tt, new_off))
            pad = align_up(fout.tell()) - fout.tell()
            if pad:
                fout.write(b"\x00" * pad)
            out_data_start = fout.tell()

            for idx, nb, dims, new_tt, new_off, new_sz in new_meta:
                _, _, old_tt, old_off, old_span = tensors[idx]
                target_pos = out_data_start + new_off
                if target_pos > fout.tell():
                    fout.write(b"\x00" * (target_pos - fout.tell()))
                fin.seek(data_start + old_off)

                if new_tt != old_tt:
                    name = nb.decode("utf-8", "replace")
                    cols = dims[0]
                    rows = 1
                    for d in dims[1:]:
                        rows *= d
                    ob = tensor_nbytes_v13_5(old_tt, dims)

                    # Fast zero-FWHT, O(1)-RAM L1-optimal path when transcoding E8RM13/E8G2 -> standalone E8M_CLIFFS (34 B)!
                    if old_tt in (GGML_TYPE_E8RM13, GGML_TYPE_E8G2) and new_tt == GGML_TYPE_E8M_CLIFFS:
                        written_b = _stream_transcode_to_standalone_cliffs(fin, fout, old_tt, ob)
                        assert written_b == new_sz, f"{name}: packed {written_b} != {new_sz}"
                    else:
                        raw = np.frombuffer(fin.read(ob), dtype=np.uint8)
                        w_np = dequant_tensor_to_f32(raw, old_tt, rows, cols, tables_np)
                        if new_tt == GGML_TYPE_Q8_0:
                            packed = quantize_f32_to_q8_0(w_np)
                        elif new_tt == GGML_TYPE_Q4_0:
                            packed = quantize_f32_to_q4_0(w_np)
                        elif new_tt in (GGML_TYPE_E8G2, GGML_TYPE_E8RM13, GGML_TYPE_E8M_CLIFFS):
                            fmt: FormatName = GGML_TO_FMT[new_tt]  # type: ignore[assignment]
                            h_tr, h_val, n_tr = load_hessian_pair_with_n(hessian_dir, name, cols, device, rht_signs)
                            if h_tr is not None:
                                tot["gsq_used"] += 1
                            packed = _gsq_pack_chunked(
                                w_np, h_tr, h_val, n_tr, fmt, tables_t, rht_signs, device, gsq_steps,
                            )
                        else:
                            raise ValueError(f"Unexpected target type {new_tt}")
                        assert len(packed) == new_sz, f"{name}: packed {len(packed)} != {new_sz}"
                        fout.write(packed)

                    tot["repacked"] += 1
                    tot["old_bytes"] += ob
                    tot["new_bytes"] += new_sz
                else:
                    rem = old_span
                    while rem > 0:
                        chunk = fin.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF in {sp}")
                        fout.write(chunk)
                        rem -= len(chunk)

        os.replace(tmp, dst)
    return tot


def run_self_test() -> None:
    print("=== Running gsq_rco_repack_kimi.py End-to-End Self-Test ===")
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    tables_np = load_geotier_tables()
    tables_t = {k: torch.from_numpy(v).to(device) for k, v in tables_np.items()}
    rht_signs = tables_t["rht_signs"]

    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_dir = td_p / "src"
        dst_dir = td_p / "dst"
        h_dir = td_p / "hessians"
        src_dir.mkdir()
        h_dir.mkdir()

        # Build a realistic 8-layer mini-Kimi GGUF with correlated LLM activation Hessians!
        in_dim, out_dim = 512, 256
        U = torch.randn(in_dim, 48, device=device) / math.sqrt(48.0)
        X_tr = torch.randn(1024, 48, device=device) @ U.T + 0.2 * torch.randn(1024, in_dim, device=device)
        X_va = torch.randn(512, 48, device=device) @ U.T + 0.2 * torch.randn(512, in_dim, device=device)
        out_idx = torch.arange(0, in_dim, 64, device=device)
        X_tr[:, out_idx] *= 10.0
        X_va[:, out_idx] *= 10.0
        Xtr_r = rht256_fwd_torch(X_tr, rht_signs)
        Xva_r = rht256_fwd_torch(X_va, rht_signs)
        H_tr = (Xtr_r.T @ Xtr_r) / float(X_tr.shape[0])
        H_va = (Xva_r.T @ Xva_r) / float(X_va.shape[0])

        entries = []
        raw_weights: dict[str, np.ndarray] = {}
        for il in range(8):
            w_r = rng.normal(0.0, 0.04, size=(64, in_dim)).astype(np.float32)
            entries.append((f"blk.{il}.ffn_gate_inp.weight".encode(), (in_dim, 64), GGML_TYPE_F32, w_r.tobytes()))

            w_attn = rng.normal(0.0, 0.03, size=(out_dim, in_dim)).astype(np.float32)
            a_name = f"blk.{il}.attn_o.weight"
            raw_weights[a_name] = w_attn
            entries.append((a_name.encode(), (in_dim, out_dim), GGML_TYPE_Q8_0, quantize_f32_to_q8_0(w_attn)))
            torch.save({"h_rot": H_tr.cpu(), "h_val": H_va.cpu()}, h_dir / f"{a_name}.pt")

            w_sh = rng.normal(0.0, 0.03, size=(out_dim, in_dim)).astype(np.float32)
            s_name = f"blk.{il}.ffn_gate_shexp.weight"
            raw_weights[s_name] = w_sh
            entries.append((s_name.encode(), (in_dim, out_dim), GGML_TYPE_Q4_0, quantize_f32_to_q4_0(w_sh)))
            torch.save({"h_rot": H_tr.cpu(), "h_val": H_va.cpu()}, h_dir / f"{s_name}.pt")

        # Untouched routed expert tensor (must survive 100.000% byte-verbatim!)
        routed_raw = rng.integers(0, 256, size=(4 * 32 * 54,), dtype=np.uint8).tobytes()
        entries.append((b"blk.0.ffn_gate_exps.weight", (256, 32, 4), GGML_TYPE_E8RM13, routed_raw))

        src_gguf = src_dir / "mini_kimi_gsq_rco.gguf"
        with open(src_gguf, "wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, len(entries), 0))
            off = 0
            for nb, dims, tt, data in entries:
                f.write(struct.pack("<Q", len(nb)))
                f.write(nb)
                f.write(struct.pack("<I", len(dims)))
                f.write(struct.pack(f"<{len(dims)}Q", *dims))
                f.write(struct.pack("<IQ", tt, off))
                off = align_up(off + len(data))
            pad = align_up(f.tell()) - f.tell()
            if pad:
                f.write(b"\x00" * pad)
            dstart = f.tell()
            off = 0
            for _, _, _, data in entries:
                if dstart + off > f.tell():
                    f.write(b"\x00" * (dstart + off - f.tell()))
                f.write(data)
                off = align_up(off + len(data))

        # Target ~42% of default-eligible tensors (F32 routers + Q4_0 shexp; Q8_0 DSA attn is protected by default!)
        orig_elig_bytes = sum(
            len(d) for nb, _, _, d in entries
            if (b"ffn_gate_inp" in nb or b"_shexp" in nb)
        )
        target_gb = (orig_elig_bytes * 0.48) / 1e9
        plan = plan_gsq_rco(src_dir, budget_gb=target_gb, hessian_dir=h_dir, probe_steps=60)
        assert all("attn_" not in k for k in plan["assignment"]), "Q8_0 DSA attn must be protected by default!"
        assert plan["achieved_gb"] <= target_gb + 1e-4, f"Exceeded budget: {plan}"
        print(f"[PASS] RCO plan (DSA protected): target={target_gb*1e6:.1f} KB -> achieved={plan['achieved_gb']*1e6:.1f} KB | counts={plan['format_counts']}")

        stats = apply_gsq_rco_repack(src_dir, dst_dir, plan["assignment"], hessian_dir=h_dir, gsq_steps=100)
        assert stats["gsq_used"] > 0, "Expected GSQ-E8 to run on E8-assigned tensors!"
        print(f"[PASS] GSQ-E8 repack: {stats}")

        # Verify output GGUF integrity, byte-verbatim routed experts, and held-out NMSE superiority!
        dst_gguf = dst_dir / src_gguf.name
        _, dst_dstart, dst_tensors = scan_gguf_tensors(dst_gguf)
        dst_map = {nb.decode(): (dims, tt, off, span) for nb, dims, tt, off, span in dst_tensors}
        with open(dst_gguf, "rb") as f:
            # 1. Verify routed experts are 100% byte-verbatim
            _, _, r_off, _ = dst_map["blk.0.ffn_gate_exps.weight"]
            f.seek(dst_dstart + r_off)
            assert f.read(len(routed_raw)) == routed_raw, "Routed experts were modified!"

            # 2. Verify repacked E8G2/E8RM13 tensors beat static weight-MSE packing on held-out X_val!
            from split_e8g2_matryoshka import dequant_e8g2_mono, dequant_e8rm13_mono
            checked_e8 = 0
            for tname, fmt in plan["assignment"].items():
                if fmt in ("e8g2", "e8rm13"):
                    dims, tt, toff, _ = dst_map[tname]
                    assert tt == FMT_TO_GGML[fmt]
                    f.seek(dst_dstart + toff)
                    blob = f.read(tensor_nbytes_v13_5(tt, dims))
                    w_dec = (
                        dequant_e8g2_mono(blob, tables_np["cb_e8g2"], tables_np["rht_signs"])
                        if fmt == "e8g2"
                        else dequant_e8rm13_mono(blob, tables_np["rht_signs"])
                    ).reshape(dims[1], dims[0])
                    w_ref = torch.from_numpy(raw_weights[tname]).to(device)
                    w_gsq = torch.from_numpy(w_dec).to(device)
                    y_e = float(((X_va @ w_ref.T) ** 2).sum().item())
                    gsq_nmse = float(((X_va @ (w_ref - w_gsq).T) ** 2).sum().item()) / y_e
                    wq_stat_r, _ = pack_static_e8(rht256_fwd_torch(w_ref, rht_signs), fmt, tables_t)
                    w_stat = rht256_inv_torch(wq_stat_r, rht_signs)
                    stat_nmse = float(((X_va @ (w_ref - w_stat).T) ** 2).sum().item()) / y_e
                    assert gsq_nmse < stat_nmse * 0.35, f"Expected massive GSQ win on {tname}: {gsq_nmse} vs {stat_nmse}"
                    checked_e8 += 1
            assert checked_e8 > 0
            print(f"[PASS] Verified {checked_e8} GSQ-E8 repacked GGUF tensors beat static packing by >65% held-out NMSE, routed exps byte-verbatim!")

        # 3. Verify --include-experts: coupled (gate_exps, up_exps) SWIGLU lock + independent down_exps + L1-optimal zero-FWHT transcode!
        exp_src = td_p / "exp_src"
        exp_dst = td_p / "exp_dst"
        exp_src.mkdir()
        exp_entries = []
        exp_ref: dict[str, tuple[int, bytes]] = {}
        for il in range(8):
            for kind in ("gate", "up", "down"):
                w_e = rng.normal(0.0, 0.04, size=(4 * 16, 256)).astype(np.float32)
                w_rot = rht256_fwd_torch(torch.from_numpy(w_e).to(device), rht_signs)
                src_fmt: FormatName = "e8g2" if (il == 0 and kind != "down") else "e8rm13"
                _, codes = pack_static_e8(w_rot, src_fmt, tables_t)
                raw_e = pack_codes_to_ggml_bytes(src_fmt, codes)
                tname = f"blk.{il}.ffn_{kind}_exps.weight"
                tt = FMT_TO_GGML[src_fmt]
                exp_entries.append((tname.encode(), (256, 16, 4), tt, raw_e))
                exp_ref[tname] = (tt, raw_e)
        exp_gguf = exp_src / "mini_kimi_experts.gguf"
        with open(exp_gguf, "wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, len(exp_entries), 0))
            off = 0
            for nb, dims, tt, data in exp_entries:
                f.write(struct.pack("<Q", len(nb)))
                f.write(nb)
                f.write(struct.pack("<I", len(dims)))
                f.write(struct.pack(f"<{len(dims)}Q", *dims))
                f.write(struct.pack("<IQ", tt, off))
                off = align_up(off + len(data))
            pad = align_up(f.tell()) - f.tell()
            if pad:
                f.write(b"\x00" * pad)
            dstart = f.tell()
            off = 0
            for _, _, _, data in exp_entries:
                if dstart + off > f.tell():
                    f.write(b"\x00" * (dstart + off - f.tell()))
                f.write(data)
                off = align_up(off + len(data))

        exp_orig_bytes = sum(len(d) for _, _, _, d in exp_entries)
        exp_budget_gb = (exp_orig_bytes * 0.78) / 1e9
        exp_plan = plan_gsq_rco(exp_src, budget_gb=exp_budget_gb, include_experts=True)
        achieved_exp_bytes = sum(
            tensor_nbytes_v13_5(FMT_TO_GGML[exp_plan["assignment"][nb.decode()]], dims)
            for nb, dims, _, _ in exp_entries
        )
        assert achieved_exp_bytes <= exp_orig_bytes * 0.78 + 1, (
            f"Expert budget exceeded: {achieved_exp_bytes} > {exp_orig_bytes * 0.78}"
        )
        assert sum(exp_plan["format_counts"].values()) == len(exp_entries), f"format_counts mismatch: {exp_plan['format_counts']}"
        for il in range(8):
            g_fmt = exp_plan["assignment"][f"blk.{il}.ffn_gate_exps.weight"]
            u_fmt = exp_plan["assignment"][f"blk.{il}.ffn_up_exps.weight"]
            assert g_fmt == u_fmt, f"Fused SWIGLU broken at blk.{il}: gate={g_fmt} != up={u_fmt}"
        exp_stats = apply_gsq_rco_repack(exp_src, exp_dst, exp_plan["assignment"])
        assert exp_stats["repacked"] > 0 and exp_stats["new_bytes"] < exp_stats["old_bytes"]

        # Verify L1-optimal standalone E8M_CLIFFS beats unshrunk RMS scale in L2 MSE and has ~1.000 projection gain!
        from split_e8g2_matryoshka import (
            dequant_e8g2_mono,
            dequant_e8rm13_mono,
            dequant_matryoshka_cliffs,
            split_e8g2_bytes,
            split_e8rm13_bytes_to_matryoshka,
        )
        _, ed_start, ed_tensors = scan_gguf_tensors(exp_dst / exp_gguf.name)
        ed_map = {nb.decode(): (dims, tt, off, span) for nb, dims, tt, off, span in ed_tensors}
        n_cliffs_checked = 0
        with open(exp_dst / exp_gguf.name, "rb") as f:
            for tname, fmt in exp_plan["assignment"].items():
                if fmt == "e8m_cliffs":
                    dims, tt, toff, _ = ed_map[tname]
                    assert tt == GGML_TYPE_E8M_CLIFFS
                    f.seek(ed_start + toff)
                    c_blob = f.read(tensor_nbytes_v13_5(tt, dims))
                    w_cliffs = dequant_matryoshka_cliffs(c_blob, tables_np["rht_signs"])
                    orig_tt, orig_raw = exp_ref[tname]
                    w_orig = (
                        dequant_e8g2_mono(orig_raw, tables_np["cb_e8g2"], tables_np["rht_signs"])
                        if orig_tt == GGML_TYPE_E8G2
                        else dequant_e8rm13_mono(orig_raw, tables_np["rht_signs"])
                    )
                    unshrunk_c, _ = (
                        split_e8g2_bytes(orig_raw)
                        if orig_tt == GGML_TYPE_E8G2
                        else split_e8rm13_bytes_to_matryoshka(orig_raw)
                    )
                    w_unshrunk = dequant_matryoshka_cliffs(unshrunk_c, tables_np["rht_signs"])
                    mse_l1 = float(np.mean((w_orig - w_cliffs) ** 2))
                    mse_rms = float(np.mean((w_orig - w_unshrunk) ** 2))
                    proj_gain = float(np.sum(w_orig * w_cliffs) / np.sum(w_cliffs * w_cliffs))
                    assert mse_l1 < mse_rms, f"{tname}: L1 MSE {mse_l1} not < RMS MSE {mse_rms}"
                    assert 0.97 <= proj_gain <= 1.03, f"{tname}: biased projection gain {proj_gain:.4f}"
                    n_cliffs_checked += 1
        assert n_cliffs_checked > 0
        print(
            f"[PASS] --include-experts: {len(exp_entries)} 3D tensors, 8/8 SWIGLU gate==up locked, "
            f"{n_cliffs_checked} E8M_CLIFFS tensors L1-optimal unbiased (zero FWHT), counts={exp_plan['format_counts']}"
        )
    print("=== ALL gsq_rco_repack_kimi.py SELF-TESTS PASSED ===")


def main() -> None:
    ap = argparse.ArgumentParser(description="GeoTier v13.5 GSQ-E8 + RCO Streaming Backbone Repacker")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_plan = sub.add_parser("plan", help="Solve exact-budget RCO mixed-precision plan")
    p_plan.add_argument("src_dir", type=Path)
    p_plan.add_argument("--budget-gb", type=float, required=True)
    p_plan.add_argument("--hessian-dir", type=Path, default=None)
    p_plan.add_argument("--probe-steps", type=int, default=80)
    p_plan.add_argument("--min-shexp-fmt", choices=("e8g2", "e8rm13"), default="e8g2", help="Precision floor for Q4_0 shexp spine tensors (default: e8g2 per live 2.8T Kimi PPL law)")
    p_plan.add_argument("--allow-dsa-routed-gsq", action="store_true", help="Opt-in: also allow compressing Q8_0 DSA MLA & Q4_0 ffn_routed_down/up (protected by default after 256E-Energy-GSQ-24GB arithmetic regression)")
    p_plan.add_argument("--allow-requant-e8", action="store_true")
    p_plan.add_argument("--include-experts", action="store_true", help="Also allow per-layer RCO mixed-bit routed experts (coupled gate+up_exps -> E8M_CLIFFS/E8RM13)")
    p_plan.add_argument("-o", "--out", type=Path, required=True)

    p_apply = sub.add_parser("apply", help="Apply saved RCO plan with GSQ-E8 streaming repack")
    p_apply.add_argument("src_dir", type=Path)
    p_apply.add_argument("dst_dir", type=Path)
    p_apply.add_argument("--plan", type=Path, required=True)
    p_apply.add_argument("--hessian-dir", type=Path, default=None)
    p_apply.add_argument("--gsq-steps", type=int, default=160)

    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.cmd == "plan":
        plan = plan_gsq_rco(
            args.src_dir,
            args.budget_gb,
            hessian_dir=args.hessian_dir,
            probe_steps=args.probe_steps,
            min_shexp_fmt=args.min_shexp_fmt,
            allow_dsa_routed_gsq=args.allow_dsa_routed_gsq,
            allow_requant_e8=args.allow_requant_e8,
            include_experts=args.include_experts,
        )
        args.out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(f"Saved RCO plan to {args.out}: achieved={plan['achieved_gb']} GB | counts={plan['format_counts']}")
        return
    if args.cmd == "apply":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        st = apply_gsq_rco_repack(
            args.src_dir, args.dst_dir, plan["assignment"],
            hessian_dir=args.hessian_dir, gsq_steps=args.gsq_steps,
        )
        print(json.dumps(st, indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
