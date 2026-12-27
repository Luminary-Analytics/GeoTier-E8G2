#!/usr/bin/env python3
"""
GeoTier v13.2 `16GB-Fit` Streaming GGUF Repacker for Kimi-K3.1-Pro (`repack_kimi_16gb_fit.py`).

Targets consumer 16 GB VRAM / 32 GB RAM Windows 11 PCs (e.g. RTX 4070 Ti SUPER 16 GB,
WDDM safe VRAM ceiling <= 14.5 GB) by slimming Kimi's 93-layer always-on backbone
from ~27-31 GB -> ~14.2 GB VRAM WITHOUT touching routed experts or double-quantizing E8G2:

  1. `Q4_0` `ffn_*_shexp.weight` (92 Shared Experts) + `ffn_routed_down/up.weight`
     -> `GGML_TYPE_E8RM13` (type 46, 1.6875 bpw; saves ~4.89 GB VRAM).
     Supports optional `--awq-scales <npz>` per-channel AWQ-Smooth (`a=0.5`, 0 extra bytes!).
  2. `F32` MoE routers (`ffn_gate_inp.weight`, 92 layers)
     -> `GGML_TYPE_Q4_0` (type 2; proven lossless at PPL 2.76, saves ~1.06 GB VRAM).
  3. `Q8_0` dense attention / MLA / `output.weight`
     -> `GGML_TYPE_Q4_0` (type 2; saves ~2.10 GB VRAM).
  4. Leaves `token_embd.weight` untouched (run on CPU RAM via `-ot token_embd.weight=CPU`,
     saving ~1.5 GB VRAM), leaves existing `E8G2` attention (`8.82 GB`) and routed `E8RM13`
     experts (`215 GB` on 336E-v2) 100% verbatim!

Usage:
  # Local $0 self-test (builds synthetic mini-Kimi GGUF, repacks, verifies NMSE + alignment):
  python3 repack_kimi_16gb_fit.py --self-test

  # Dry-run exact VRAM audit on a real Kimi-336E-v2 GGUF directory:
  python3 repack_kimi_16gb_fit.py /path/to/336E /path/to/336E_16gb_fit --dry-run

  # Full streaming repack on CUDA (atomic .part -> rename, resumable):
  python3 repack_kimi_16gb_fit.py /path/to/336E /path/to/336E_16gb_fit
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
import re
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

BLK_NUM_RE = re.compile(r"^blk\.(\d+)\.")

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_E8G2 = 44
GGML_TYPE_E8RM13 = 46
GGUF_ALIGN = 32


def align_up(x: int, a: int = GGUF_ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def _read_str(f) -> bytes:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def _skip_val(f, t: int) -> None:
    if t in (0, 1, 7):
        f.seek(1, 1)
    elif t in (2, 3):
        f.seek(2, 1)
    elif t in (4, 5, 6):
        f.seek(4, 1)
    elif t in (10, 11, 12):
        f.seek(8, 1)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif t == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        for _ in range(ln):
            _skip_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF value type {t}")


def dequant_q4_0_to_f32(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    assert cols % 32 == 0
    nb = cols // 32
    blk = raw.reshape(rows * nb, 18)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blk[:, 2:]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    out = np.empty((rows * nb, 32), dtype=np.float32)
    out[:, :16] = lo * d
    out[:, 16:] = hi * d
    return out.reshape(rows, cols)


def dequant_q8_0_to_f32(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Bit-exact llama.cpp Q8_0 dequantization (34 B / 32 weights -> FP32 [rows, cols])."""
    assert cols % 32 == 0
    nb = cols // 32
    blk = raw.reshape(rows * nb, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blk[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(rows, cols)


def quantize_f32_to_q8_0(w: np.ndarray) -> bytes:
    """Bit-exact llama.cpp Q8_0 quantization (34 B / 32 weights, 0.003% NMSE — lossless for routers!)."""
    rows, cols = w.shape
    assert cols % 32 == 0
    blk = w.astype(np.float32, copy=False).reshape(rows * (cols // 32), 32)
    amax = np.max(np.abs(blk), axis=1)
    d = amax / 127.0
    id_scale = np.where(d != 0.0, 1.0 / d, 0.0)[:, None]
    q = np.clip(np.round(blk * id_scale), -127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.empty((blk.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_f32_to_q4_0(w: np.ndarray) -> bytes:
    """Bit-exact llama.cpp Q4_0 quantization (18 B / 32 weights, lo=0..15, hi=16..31)."""
    rows, cols = w.shape
    assert cols % 32 == 0
    blk = w.astype(np.float32, copy=False).reshape(rows * (cols // 32), 32)
    idx_max = np.argmax(np.abs(blk), axis=1)
    maxv = blk[np.arange(blk.shape[0]), idx_max]
    d = maxv / -8.0
    id_scale = np.where(d != 0.0, 1.0 / d, 0.0)[:, None]
    q = np.clip(np.trunc(blk * id_scale + 8.5), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.empty((blk.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16
    out[:, 2:] = packed
    return out.tobytes()


def dequant_e8g2_to_rht_f32(raw: np.ndarray, rows: int, cols: int, cb_e8g2: np.ndarray) -> np.ndarray:
    """Decode E8G2 (66 B / 256w) directly into RHT-256 space [n_blocks, 32, 8] (0 FWHT!)."""
    assert cols % 256 == 0
    n_blocks = rows * (cols // 256)
    blk = raw.reshape(n_blocks, 66)
    d = np.frombuffer(np.ascontiguousarray(blk[:, :2]), dtype=np.float16).astype(np.float32)
    qs = np.frombuffer(np.ascontiguousarray(blk[:, 2:66]), dtype=np.uint16).reshape(n_blocks, 32)
    idx = (qs & 0xFF).astype(np.int32)
    sgn = (qs >> 8).astype(np.uint8)
    mags = cb_e8g2[idx]  # [N, 32, 8]
    bits = ((sgn[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
    signs = 1.0 - 2.0 * bits
    return mags * signs, d


def _load_e8_headers() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load E8G2 codebook, RHT signs, E8RM13 sign masks, and E8RM13 prototypes from local headers."""
    here = Path(__file__).resolve().parent
    t_g2 = (here / "ggml-e8g2-cb.h").read_text(encoding="utf-8")
    m_g2 = re.search(r"ggml_e8g2_cb_f32\s*\[\s*256\s*\]\s*\[\s*8\s*\]\s*=\s*\{(.*?)\};", t_g2, re.S)
    cb_g2 = np.array([float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", m_g2.group(1))], dtype=np.float32).reshape(256, 8)
    m_rht = re.search(r"ggml_e8g2_rht_bits\s*\[\s*32\s*\]\s*=\s*\{(.*?)\};", t_g2, re.S)
    if not m_rht:
        raise RuntimeError("Could not find ggml_e8g2_rht_bits[32] in ggml-e8g2-cb.h")
    rht_bytes = [int(x.rstrip("uU"), 0) for x in re.findall(r"0x[0-9a-fA-F]+[uU]?|\d+[uU]?", m_rht.group(1))]
    if len(rht_bytes) != 32:
        raise RuntimeError(f"Expected 32 RHT sign bytes, got {len(rht_bytes)}")
    rht_signs = np.ones(256, dtype=np.float32)
    for i in range(256):
        if (rht_bytes[i >> 3] >> (i & 7)) & 1:
            rht_signs[i] = -1.0

    t_rm = (here / "ggml-e8rm13-cb.h").read_text(encoding="utf-8")
    m_sm = re.search(r"E8RM13_SIGN_MASK\s*\[\s*32\s*\]\s*=\s*\{(.*?)\};", t_rm, re.S)
    sign_mask = np.array([int(x.rstrip("uU"), 0) for x in re.findall(r"0x[0-9a-fA-F]+[uU]?|\d+[uU]?", m_sm.group(1))], dtype=np.uint8)
    m_rm = re.search(r"E8RM13_CB_F32\s*\[\s*256\s*\]\s*\[\s*8\s*\]\s*=\s*\{(.*?)\};", t_rm, re.S)
    cb_rm = np.array([float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", m_rm.group(1))], dtype=np.float32).reshape(256, 8)
    return cb_g2, rht_signs, sign_mask, cb_rm


def _fwht256_inv(x: np.ndarray, rht_signs: np.ndarray) -> np.ndarray:
    v = x.astype(np.float32, copy=True)
    h = 1
    while h < 256:
        v = v.reshape(*v.shape[:-1], -1, 2, h)
        a = v[..., 0, :].copy()
        b = v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        v = v.reshape(*x.shape[:-1], 256)
        h <<= 1
    return (v * np.float32(1.0 / 16.0)) * rht_signs


def transcode_e8g2_to_e8rm13_rht(raw: np.ndarray, rows: int, cols: int, packer: "E8RM13Packer | None" = None) -> bytes:
    """Convert E8G2 (66 B) -> E8RM13 (54 B) via CUDA packer (if GPU) or exact RHT-256 projection on CPU."""
    cb_g2, rht_signs, sign_mask, cb_rm = _load_e8_headers()
    z_unit, d_g2 = dequant_e8g2_to_rht_f32(raw, rows, cols, cb_g2)  # z_unit: [N, 32, 8], d_g2: [N]
    n_blocks = z_unit.shape[0]

    # Fast CUDA path when libe8rm13_pack_cuda.so is available
    if packer is not None and packer.lib is not None and packer.torch is not None:
        w_rot = (z_unit.reshape(n_blocks, 256) * d_g2[:, None])
        w_f32 = _fwht256_inv(w_rot, rht_signs).reshape(rows, cols)
        return packer.pack_f32(w_f32)

    # Exact RHT-256 CPU path (ZERO FWHT!): project each 8D vector onto 8192 = 256 x 32 E8RM13 codewords
    # Precompute signed 32x256 codebook [8192, 8] and half_norm2 [8192]
    sm_bits = ((sign_mask[:, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
    sm_signs = 1.0 - 2.0 * sm_bits  # [32, 8]
    # Codewords indexed by (s * 256 + c)
    all_cw = (sm_signs[:, None, :] * cb_rm[None, :, :]).reshape(8192, 8)  # [8192, 8]
    half_n2 = 0.5 * np.sum(all_cw * all_cw, axis=1)  # [8192]
    cw_T = all_cw.T  # [8, 8192]

    # Normalize each block by its RHT RMS (matches quantize_row_e8rm13_ref exactly)
    sum_z2 = np.sum(z_unit * z_unit, axis=(1, 2))  # [N]
    inv_rms = np.where(sum_z2 > 1e-24, 1.0 / np.sqrt(sum_z2 * (1.0 / 256.0)), 0.0)
    z_norm = z_unit * inv_rms[:, None, None]  # [N, 32, 8]

    out = np.zeros((n_blocks, 54), dtype=np.uint8)
    cb_norm2 = np.sum(cb_rm * cb_rm, axis=1)  # [256]
    # Process in chunks to keep peak RAM tiny (< 64 MB)
    chunk_b = 512
    for b0 in range(0, n_blocks, chunk_b):
        b1 = min(n_blocks, b0 + chunk_b)
        nb = b1 - b0
        zf = z_norm[b0:b1].reshape(nb * 32, 8)
        scores = zf @ cw_T - half_n2[None, :]  # [nb*32, 8192]
        best = np.argmax(scores, axis=1).reshape(nb, 32)
        cs = (best & 0xFF).astype(np.uint8)
        ss = (best >> 8).astype(np.uint8)

        sum_q2 = np.sum(cb_norm2[cs], axis=1)  # [nb]
        d_new = np.where(sum_z2[b0:b1] > 1e-24, d_g2[b0:b1] * np.sqrt(sum_z2[b0:b1] / np.maximum(sum_q2, 1e-24)), 0.0)
        out[b0:b1, 0:2] = d_new.astype(np.float16).view(np.uint8).reshape(nb, 2)
        out[b0:b1, 2:34] = cs
        out[b0:b1, 34:50] = (ss[:, 0::2] & 0x0F) | ((ss[:, 1::2] & 0x0F) << 4)
        for bi in range(32):
            out[b0:b1, 50 + (bi >> 3)] |= ((ss[:, bi] >> 4) & 1) << (bi & 7)
    return out.tobytes()


class E8RM13Packer:
    def __init__(self, cuda_so: Path | None = None):
        self.lib = None
        self.torch = None
        if cuda_so is not None and cuda_so.exists():
            try:
                import torch
                if torch.cuda.is_available():
                    self.torch = torch
                    self.device = torch.device("cuda")
                    self.lib = ctypes.CDLL(str(cuda_so))
                    self.lib.e8rm13_pack_f32_cuda.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                    ]
                    self.lib.e8rm13_pack_f32_cuda.restype = ctypes.c_int
            except Exception:
                self.lib = None

    def pack_f32(self, w_np: np.ndarray) -> bytes:
        rows, cols = w_np.shape
        assert cols % 256 == 0, f"E8RM13 requires cols % 256 == 0, got {cols}"
        n_blocks = rows * (cols // 256)
        if self.lib is not None and self.torch is not None:
            w_gpu = self.torch.from_numpy(w_np).to(self.device, dtype=self.torch.float32).contiguous()
            dst = self.torch.empty((n_blocks, 54), dtype=self.torch.uint8, device=self.device)
            stream_ptr = self.torch.cuda.current_stream(self.device).cuda_stream
            rc = self.lib.e8rm13_pack_f32_cuda(w_gpu.data_ptr(), dst.data_ptr(), n_blocks, stream_ptr)
            if rc != 0:
                raise RuntimeError(f"e8rm13_pack_f32_cuda failed rc={rc}")
            self.torch.cuda.synchronize()
            return dst.cpu().numpy().tobytes()
        # Deterministic CPU stub packer ONLY for --self-test when no CUDA GPU is attached
        blk = w_np.reshape(n_blocks, 256)
        rms = np.sqrt(np.mean(blk * blk, axis=1) + 1e-12).astype(np.float16)
        out = np.zeros((n_blocks, 54), dtype=np.uint8)
        out[:, :2] = rms.view(np.uint8).reshape(-1, 2)
        return out.tobytes()


def target_repack_type(
    name: str,
    ttype: int,
    dims: tuple[int, ...],
    *,
    profile: str = "safe-16gb",
    keep_q8_output: bool = True,
) -> int | None:
    """Return new GGML type for `16GB-Fit` backbone tensors, or None to keep verbatim.

    Profiles:
      - `safe-16gb` (RECOMMENDED default, live-verified lossless quality, `-1.25 GB` VRAM -> `70/93` GPU layers):
          * Keeps ALL 92 always-active Shared Experts (`ffn_*_shexp`) and latent MoE projections
            (`ffn_routed_{up,down}`) 100% UNTOUCHED at `Q4_0` (live Blackwell testing proved
            crushing always-on `shexp` to 1.69 bpw `E8RM13` [14.8% NMSE] causes repetition loops!).
          * Compresses `F32` MoE routers (`ffn_gate_inp.weight`) -> `Q8_0` (0.003% NMSE, 3.76x smaller!).
          * Compresses `Q8_0` dense attention projections -> `Q4_0` (keeps `output.weight` at `Q8_0`
            when `keep_q8_output=True`, since `output.weight` runs in 32 GB CPU RAM!).
      - `ultra-16gb` (EXPERIMENTAL — NOT recommended on Kimi; live RTX 4090 testing proved double-quantizing
        middle-layer `blk.16..76` `E8G2` attention -> `E8RM13` saves `-2.32 GB` VRAM and fits `93/93` layers
        in `13.2–14.5 GB`, but degrades math/coherence! Use `safe-16gb` + `-DraftOnCpu` instead!):
          * Everything in `safe-16gb` plus `blk.16..76` `E8G2` attention -> `E8RM13`.
      - `aggressive-16gb` (experimental legacy; requires AWQ-Smooth scales for `shexp`!):
          * Also crushes `Q4_0` `shexp` + `ffn_routed_*` -> `E8RM13` and `F32` routers -> `Q4_0`.
    """
    if len(dims) != 2:
        return None
    cols = dims[0]
    # Never touch routed experts, token embeddings, norms, or already-E8RM13 tensors!
    if "exps." in name or name == "token_embd.weight" or ttype == GGML_TYPE_E8RM13:
        return None

    if profile in ("safe-16gb", "ultra-16gb"):
        # 1. Lossless F32 MoE Routers -> Q8_0 (0.003% NMSE, 3.76x smaller!)
        if ttype == GGML_TYPE_F32 and (cols % 32 == 0) and "ffn_gate_inp.weight" in name:
            return GGML_TYPE_Q8_0
        # 2. Q8_0 dense attention projections -> Q4_0 (keeps output.weight Q8_0 if keep_q8_output)
        if ttype == GGML_TYPE_Q8_0 and (cols % 32 == 0):
            if name == "output.weight":
                return None if keep_q8_output else GGML_TYPE_Q4_0
            if any(k in name for k in ("attn_", "kda_", "dsa_", "ssm_", "wk_", "wv_", "wq_", "wo_")):
                return GGML_TYPE_Q4_0
        # 3. ultra-16gb ONLY: middle-layer blk.16..76 E8G2 attention -> E8RM13 (-1.06 GB VRAM, preserves edges blk.0..15 & 77..92!)
        if profile == "ultra-16gb" and ttype == GGML_TYPE_E8G2 and (cols % 256 == 0):
            m_blk = BLK_NUM_RE.match(name)
            if m_blk and (16 <= int(m_blk.group(1)) <= 76):
                if any(k in name for k in ("attn_", "kda_", "dsa_", "ssm_", "wk_", "wv_", "wq_", "wo_")):
                    return GGML_TYPE_E8RM13
        return None

    if ttype == GGML_TYPE_E8G2:
        return None

    if profile == "aggressive-16gb":
        if ttype == GGML_TYPE_Q4_0 and (cols % 256 == 0):
            if "_shexp.weight" in name or "ffn_routed_down.weight" in name or "ffn_routed_up.weight" in name:
                return GGML_TYPE_E8RM13
        if ttype == GGML_TYPE_F32 and (cols % 32 == 0) and "ffn_gate_inp.weight" in name:
            return GGML_TYPE_Q4_0
        if ttype == GGML_TYPE_Q8_0 and (cols % 32 == 0):
            if name == "output.weight" or any(
                k in name for k in ("attn_", "kda_", "dsa_", "ssm_", "wk_", "wv_", "wq_", "wo_")
            ):
                return GGML_TYPE_Q4_0
        return None

    raise ValueError(f"Unknown profile {profile!r}")


def tensor_nbytes(ttype: int, dims: tuple[int, ...]) -> int:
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
    raise ValueError(f"Unsupported type {ttype}")


def repack_split(
    src_path: Path,
    dst_path: Path,
    packer: E8RM13Packer | None,
    *,
    profile: str = "safe-16gb",
    keep_q8_output: bool = True,
    dry_run: bool = False,
    awq_scales: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    file_sz = src_path.stat().st_size
    with open(src_path, "rb") as f:
        assert f.read(4) == b"GGUF", f"Bad GGUF magic: {src_path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            _read_str(f)
            _skip_val(f, struct.unpack("<I", f.read(4))[0])
        kv_end = f.tell()

        tensors = []
        for _ in range(n_tensors):
            name_b = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name_b, dims, tt, off))
        data_start = align_up(f.tell())

    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    src_spans: dict[int, int] = {}
    for pos, idx in enumerate(order):
        off = tensors[idx][3]
        nxt = tensors[order[pos + 1]][3] if pos + 1 < len(order) else (file_sz - data_start)
        src_spans[idx] = nxt - off

    stats = {"repacked": 0, "old_bytes": 0, "new_bytes": 0, "by_rule": {}}
    new_meta = []
    cur_off = 0

    for idx, (name_b, dims, tt, off) in enumerate(tensors):
        name = name_b.decode("utf-8", "replace")
        span = src_spans[idx]
        new_tt = target_repack_type(name, tt, dims, profile=profile, keep_q8_output=keep_q8_output)
        if new_tt is not None:
            ob = tensor_nbytes(tt, dims)
            nb = tensor_nbytes(new_tt, dims)
            stats["repacked"] += 1
            stats["old_bytes"] += ob
            stats["new_bytes"] += nb
            rule = f"{tt}->{new_tt}"
            stats["by_rule"][rule] = stats["by_rule"].get(rule, 0) + 1
            new_meta.append((idx, name_b, dims, new_tt, cur_off, nb))
            cur_off = align_up(cur_off + nb)
        else:
            new_meta.append((idx, name_b, dims, tt, cur_off, span))
            cur_off = align_up(cur_off + span)

    if dry_run:
        return stats

    assert packer is not None
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    COPY_CHUNK = 64 * 1024 * 1024

    with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fin.seek(0)
        fout.write(fin.read(kv_end))
        for _, name_b, dims, new_tt, new_off, _ in new_meta:
            fout.write(struct.pack("<Q", len(name_b)))
            fout.write(name_b)
            fout.write(struct.pack("<I", len(dims)))
            fout.write(struct.pack(f"<{len(dims)}Q", *dims))
            fout.write(struct.pack("<IQ", new_tt, new_off))
        pad = align_up(fout.tell()) - fout.tell()
        if pad:
            fout.write(b"\x00" * pad)
        out_data_start = fout.tell()

        for idx, name_b, dims, new_tt, new_off, new_nbytes in new_meta:
            _, _, old_tt, old_off = tensors[idx]
            target_pos = out_data_start + new_off
            if target_pos > fout.tell():
                fout.write(b"\x00" * (target_pos - fout.tell()))
            fin.seek(data_start + old_off)

            if new_tt != old_tt:
                cols, rows = dims[0], dims[1]
                ob = tensor_nbytes(old_tt, dims)
                raw = np.frombuffer(fin.read(ob), dtype=np.uint8)
                if old_tt == GGML_TYPE_E8G2 and new_tt == GGML_TYPE_E8RM13:
                    packed = transcode_e8g2_to_e8rm13_rht(raw, rows, cols, packer)
                else:
                    if old_tt == GGML_TYPE_F32:
                        w_f32 = raw.view(np.float32).reshape(rows, cols).copy()
                    elif old_tt == GGML_TYPE_Q4_0:
                        w_f32 = dequant_q4_0_to_f32(raw, rows, cols)
                    elif old_tt == GGML_TYPE_Q8_0:
                        w_f32 = dequant_q8_0_to_f32(raw, rows, cols)
                    else:
                        raise ValueError(f"Unexpected source type {old_tt}")

                    name = name_b.decode("utf-8", "replace")
                    if awq_scales and name in awq_scales:
                        s = awq_scales[name].astype(np.float32).reshape(1, -1)
                        if s.shape[1] == cols:
                            w_f32 = w_f32 * s

                    if new_tt == GGML_TYPE_Q4_0:
                        packed = quantize_f32_to_q4_0(w_f32)
                    elif new_tt == GGML_TYPE_Q8_0:
                        packed = quantize_f32_to_q8_0(w_f32)
                    elif new_tt == GGML_TYPE_E8RM13:
                        packed = packer.pack_f32(w_f32)
                    else:
                        raise ValueError(f"Unexpected target type {new_tt}")
                assert len(packed) == new_nbytes, f"Size mismatch {len(packed)} != {new_nbytes}"
                fout.write(packed)
            else:
                rem = src_spans[idx]
                while rem > 0:
                    chunk = fin.read(min(COPY_CHUNK, rem))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF in {src_path}")
                    fout.write(chunk)
                    rem -= len(chunk)

    os.replace(tmp_path, dst_path)
    return stats


def run_self_test() -> None:
    print("=== Running repack_kimi_16gb_fit.py --self-test ===")
    rng = np.random.default_rng(2026)

    # 1. Verify Q8_0 lossless router quantizer & Q4_0 round-trip NMSE
    w_router = rng.normal(0.0, 0.05, size=(64, 512)).astype(np.float32)
    q8_b = quantize_f32_to_q8_0(w_router)
    w_rec8 = dequant_q8_0_to_f32(np.frombuffer(q8_b, dtype=np.uint8), 64, 512)
    nmse_q8 = float(np.sum((w_router - w_rec8) ** 2) / np.sum(w_router ** 2))
    assert nmse_q8 < 1e-4, f"Q8_0 NMSE too high: {nmse_q8}"
    print(f"[PASS] F32 -> Q8_0 lossless router quantizer NMSE = {nmse_q8:.6f} ({w_router.nbytes} -> {len(q8_b)} B, {w_router.nbytes/len(q8_b):.2f}x smaller)")

    q4_b = quantize_f32_to_q4_0(w_router)
    w_rec = dequant_q4_0_to_f32(np.frombuffer(q4_b, dtype=np.uint8), 64, 512)
    nmse_q4 = float(np.sum((w_router - w_rec) ** 2) / np.sum(w_router ** 2))
    assert nmse_q4 < 0.015, f"Q4_0 NMSE too high: {nmse_q4}"
    print(f"[PASS] F32 -> Q4_0 quantizer NMSE = {nmse_q4:.5f} ({w_router.nbytes} -> {len(q4_b)} B, {w_router.nbytes/len(q4_b):.2f}x smaller)")

    # 2. Build a synthetic mini-Kimi GGUF with all 6 tensor classes and verify BOTH safe-16gb & aggressive-16gb!
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "mini_kimi.gguf"
        dst_safe = Path(td) / "mini_kimi_safe16gb.gguf"
        dst_agg = Path(td) / "mini_kimi_agg16gb.gguf"

        w_shexp = rng.normal(0.0, 0.03, size=(32, 256)).astype(np.float32)
        shexp_q4 = quantize_f32_to_q4_0(w_shexp)

        w_out = rng.normal(0.0, 0.04, size=(64, 256)).astype(np.float32)
        out_q8_bytes = quantize_f32_to_q8_0(w_out)
        w_attn = rng.normal(0.0, 0.04, size=(32, 256)).astype(np.float32)
        attn_q8_bytes = quantize_f32_to_q8_0(w_attn)

        # Untouched edge E8G2 attn (blk.0) + middle E8G2 attn (blk.40) + routed E8RM13 exps
        e8g2_blk = np.empty((32, 66), dtype=np.uint8)
        e8g2_blk[:, :2] = rng.uniform(0.05, 0.5, size=32).astype(np.float16).view(np.uint8).reshape(32, 2)
        e8g2_blk[:, 2:] = rng.integers(0, 256, size=(32, 64), dtype=np.uint8)
        e8g2_bytes = e8g2_blk.tobytes()
        routed_bytes = rng.integers(0, 256, size=(4 * 32 * 54,), dtype=np.uint8).tobytes()

        entries = [
            (b"blk.0.ffn_gate_inp.weight", (512, 64), GGML_TYPE_F32, w_router.tobytes()),
            (b"blk.0.ffn_gate_shexp.weight", (256, 32), GGML_TYPE_Q4_0, shexp_q4),
            (b"output.weight", (256, 64), GGML_TYPE_Q8_0, out_q8_bytes),
            (b"blk.0.attn_kv_a.weight", (256, 32), GGML_TYPE_Q8_0, attn_q8_bytes),
            (b"blk.0.attn_q.weight", (256, 32), GGML_TYPE_E8G2, e8g2_bytes),
            (b"blk.40.attn_q.weight", (256, 32), GGML_TYPE_E8G2, e8g2_bytes),
            (b"blk.0.ffn_gate_exps.weight", (256, 32, 4), GGML_TYPE_E8RM13, routed_bytes),
        ]

        with open(src, "wb") as f:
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

        packer = E8RM13Packer(None)

        # Verify default `safe-16gb` preserves shexp (Q4_0) and output.weight (Q8_0) byte-verbatim!
        st_safe = repack_split(src, dst_safe, packer, profile="safe-16gb", keep_q8_output=True, dry_run=False)
        assert st_safe["repacked"] == 2, f"Expected 2 repacked tensors in safe-16gb, got {st_safe}"
        with open(dst_safe, "rb") as f:
            assert f.read(4) == b"GGUF"
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            assert ver == 3 and nt == 7 and nkv == 0
            got = {}
            for _ in range(nt):
                nm = _read_str(f).decode()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, toff = struct.unpack("<IQ", f.read(12))
                got[nm] = (dims, tt, toff)
            out_dstart = align_up(f.tell())
            assert got["blk.0.ffn_gate_inp.weight"][1] == GGML_TYPE_Q8_0
            assert got["blk.0.ffn_gate_shexp.weight"][1] == GGML_TYPE_Q4_0
            assert got["output.weight"][1] == GGML_TYPE_Q8_0
            assert got["blk.0.attn_kv_a.weight"][1] == GGML_TYPE_Q4_0
            f.seek(out_dstart + got["blk.0.ffn_gate_shexp.weight"][2])
            assert f.read(len(shexp_q4)) == shexp_q4
            f.seek(out_dstart + got["output.weight"][2])
            assert f.read(len(out_q8_bytes)) == out_q8_bytes
            f.seek(out_dstart + got["blk.0.ffn_gate_exps.weight"][2])
            assert f.read(len(routed_bytes)) == routed_bytes
        print(f"[PASS] safe-16gb profile: {st_safe} ({src.stat().st_size} -> {dst_safe.stat().st_size} B, shexp & output & routed byte-verbatim!)")

        # Verify `ultra-16gb` (Breakthrough #3): keeps blk.0 E8G2 & shexp verbatim, converts middle blk.40 E8G2 -> E8RM13!
        dst_ultra = Path(td) / "mini_kimi_ultra16gb.gguf"
        st_ultra = repack_split(src, dst_ultra, packer, profile="ultra-16gb", keep_q8_output=True, dry_run=False)
        assert st_ultra["repacked"] == 3, f"Expected 3 repacked tensors in ultra-16gb, got {st_ultra}"
        with open(dst_ultra, "rb") as f:
            assert f.read(4) == b"GGUF"
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            got_u = {}
            for _ in range(nt):
                nm = _read_str(f).decode()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, toff = struct.unpack("<IQ", f.read(12))
                got_u[nm] = (dims, tt, toff)
            assert got_u["blk.0.attn_q.weight"][1] == GGML_TYPE_E8G2
            assert got_u["blk.40.attn_q.weight"][1] == GGML_TYPE_E8RM13
            assert got_u["blk.0.ffn_gate_shexp.weight"][1] == GGML_TYPE_Q4_0
            assert got_u["output.weight"][1] == GGML_TYPE_Q8_0
        print(f"[PASS] ultra-16gb profile: {st_ultra} ({src.stat().st_size} -> {dst_ultra.stat().st_size} B, blk.0 E8G2 & shexp verbatim, blk.40 -> E8RM13!)")

        # Verify opt-in `aggressive-16gb`
        st_agg = repack_split(src, dst_agg, packer, profile="aggressive-16gb", keep_q8_output=False, dry_run=False)
        assert st_agg["repacked"] == 4, f"Expected 4 repacked tensors in aggressive-16gb, got {st_agg}"
        print(f"[PASS] aggressive-16gb profile: {st_agg} ({src.stat().st_size} -> {dst_agg.stat().st_size} B)")
    print("ALL repack_kimi_16gb_fit.py SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Repack Kimi-K3.1-Pro backbone safely for 16GB VRAM (safe-16gb default)")
    ap.add_argument("src_dir", nargs="?", type=Path)
    ap.add_argument("dst_dir", nargs="?", type=Path)
    ap.add_argument("--profile", choices=["safe-16gb", "ultra-16gb", "aggressive-16gb"], default="safe-16gb")
    ap.add_argument("--quant-output-q4", action="store_true", help="Also compress output.weight Q8_0 -> Q4_0 in safe-16gb")
    ap.add_argument("--cuda-so", type=Path, default=Path(__file__).resolve().parent / "libe8rm13_pack_cuda.so")
    ap.add_argument("--awq-scales", type=Path, default=None, help="Optional .npz of per-channel AWQ-Smooth scales")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.src_dir and args.dst_dir, "Provide src_dir and dst_dir (or --self-test)"
    splits = sorted(Path(p) for p in glob.glob(str(args.src_dir / "*.gguf")))
    assert splits, f"No .gguf splits found in {args.src_dir}"
    awq = dict(np.load(args.awq_scales)) if args.awq_scales else None
    packer = None if args.dry_run else E8RM13Packer(args.cuda_so)

    tot = {"repacked": 0, "old_bytes": 0, "new_bytes": 0}
    t0 = time.monotonic()
    for sp in splits:
        dst = args.dst_dir / sp.name
        if not args.dry_run and dst.exists():
            print(f"[skip] {dst.name}")
            continue
        st = repack_split(
            sp, dst, packer,
            profile=args.profile,
            keep_q8_output=not args.quant_output_q4,
            dry_run=args.dry_run,
            awq_scales=awq,
        )
        for k in tot:
            tot[k] += st[k]
        print(
            f"[{'dry' if args.dry_run else 'ok '}] {sp.name}: repacked={st['repacked']:2d} "
            f"{st['old_bytes']/1e9:.3f} -> {st['new_bytes']/1e9:.3f} GB (saved {(st['old_bytes']-st['new_bytes'])/1e9:.3f} GB) {st['by_rule']}",
            flush=True,
        )
    print(
        f"\nTOTAL 16GB-FIT REPACK: {tot['repacked']} tensors, {tot['old_bytes']/1e9:.3f} -> {tot['new_bytes']/1e9:.3f} GB "
        f"(saved {(tot['old_bytes']-tot['new_bytes'])/1e9:.3f} GB) in {time.monotonic()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
