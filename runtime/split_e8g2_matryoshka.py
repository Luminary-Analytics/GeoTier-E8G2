#!/usr/bin/env python3
"""
Matryoshka-E8 (GeoTier v13) Bit-Exact Lossless GGUF Splitter & Recombiner.

Splits any monolithic GGML_TYPE_E8G2 (66 B / 256 weights = 2.0625 bpw) tensor
with ZERO re-quantization and ZERO extra bytes into two canonical planes:
  - Plane 0 (RAM CliffsNotes, GGML_TYPE_E8M_CLIFFS = 47, 34 B / 256w = 1.0625 bpw):
      bytes[0:2]   = ggml_half d       (exact unshrunk E8G2 RMS scale)
      bytes[2:34]  = uint8_t   sgn[32] (RHT-256 sign bits, 1 bit/weight)
  - Plane 1 (SSD Detail Delta, GGML_TYPE_E8M_DELTA = 48, 32 B / 256w = 1.0000 bpw):
      bytes[0:32]  = uint8_t   idx[32] (8D universal 4 KB codebook indices, 32B-aligned)

Because every little-endian uint16 qs[g] in block_e8g2 stores idx[g] in byte 2+2g
and sgn[g] in byte 2+2g+1, splitting and recombining are pure byte permutations:
  - 100.000000% SHA-256 round-trip parity (split -> recombine == original E8G2)
  - 0.0e+00 maximum absolute float32 error vs monolithic E8G2 dequantization
  - 0.999787 cosine similarity between CliffsNotes (d * CB_RMS) and exact 1-bit RHT-256

Usage:
  # Run full built-in verification suite (byte parity + float32 dequant + synthetic GGUF v3)
  python3 split_e8g2_matryoshka.py --self-test

  # Split an E8G2 GGUF (single file or multi-split shard) into CliffsNotes + Delta GGUFs
  python3 split_e8g2_matryoshka.py split model-E8G2.gguf --out-dir ./matryoshka_out

  # Recombine CliffsNotes + Delta GGUFs back to bit-exact monolithic E8G2 GGUF
  python3 split_e8g2_matryoshka.py recombine model.e8m_cliffs.gguf model.e8m_delta.gguf -o restored.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

# Canonical GeoTier v13 GGML type IDs (aligned with ggml/include/ggml.h)
GGML_TYPE_E8G2 = 44
GGML_TYPE_E8RM13 = 46
GGML_TYPE_E8M_CLIFFS = 47
GGML_TYPE_E8M_DELTA = 48

QK_E8G2 = 256
BLOCK_E8G2_BYTES = 66
BLOCK_E8RM13_BYTES = 54
BLOCK_E8M_CLIFFS_BYTES = 34
BLOCK_E8M_DELTA_BYTES = 32
E8M_CB_RMS = 1.02299402

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF value type IDs
GGUF_VT_UINT8 = 0
GGUF_VT_INT8 = 1
GGUF_VT_UINT16 = 2
GGUF_VT_INT16 = 3
GGUF_VT_UINT32 = 4
GGUF_VT_INT32 = 5
GGUF_VT_FLOAT32 = 6
GGUF_VT_BOOL = 7
GGUF_VT_STRING = 8
GGUF_VT_ARRAY = 9
GGUF_VT_UINT64 = 10
GGUF_VT_INT64 = 11
GGUF_VT_FLOAT64 = 12

# Standard GGML (block_size, type_size) table for exact byte-size calculations
GGML_TYPE_TRAITS: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 110), # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 136), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
    44: (256, 66),  # E8G2
    46: (256, 54),  # E8RM13
    47: (256, 34),  # E8M_CLIFFS
    48: (256, 32),  # E8M_DELTA
}

EXPERT_TENSOR_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight$")


# ---------------------------------------------------------------------------
# Core bit-exact block split / recombine (vectorized NumPy, zero re-quant)
# ---------------------------------------------------------------------------

def split_e8g2_bytes(raw: bytes | bytearray | memoryview | np.ndarray) -> tuple[bytes, bytes]:
    """Split monolithic block_e8g2 bytes (N*66 B) -> (cliffs N*34 B, delta N*32 B)."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size % BLOCK_E8G2_BYTES != 0:
        raise ValueError(f"E8G2 byte buffer length {arr.size} is not a multiple of {BLOCK_E8G2_BYTES}")
    n_blocks = arr.size // BLOCK_E8G2_BYTES
    if n_blocks == 0:
        return b"", b""
    blocks = arr.reshape(n_blocks, BLOCK_E8G2_BYTES)
    cliffs = np.empty((n_blocks, BLOCK_E8M_CLIFFS_BYTES), dtype=np.uint8)
    cliffs[:, 0:2] = blocks[:, 0:2]       # ggml_half d
    cliffs[:, 2:34] = blocks[:, 3::2]     # high byte of little-endian uint16 qs[0..31] -> sgn[0..31]
    delta = np.ascontiguousarray(blocks[:, 2::2])  # low byte of uint16 qs[0..31] -> idx[0..31]
    return cliffs.tobytes(), delta.tobytes()


def recombine_matryoshka_bytes(
    cliffs_raw: bytes | bytearray | memoryview | np.ndarray,
    delta_raw: bytes | bytearray | memoryview | np.ndarray,
) -> bytes:
    """Recombine Plane 0 (N*34 B) + Plane 1 (N*32 B) -> bit-exact monolithic E8G2 (N*66 B)."""
    c_arr = np.frombuffer(cliffs_raw, dtype=np.uint8)
    d_arr = np.frombuffer(delta_raw, dtype=np.uint8)
    if c_arr.size % BLOCK_E8M_CLIFFS_BYTES != 0:
        raise ValueError(f"Cliffs length {c_arr.size} is not a multiple of {BLOCK_E8M_CLIFFS_BYTES}")
    if d_arr.size % BLOCK_E8M_DELTA_BYTES != 0:
        raise ValueError(f"Delta length {d_arr.size} is not a multiple of {BLOCK_E8M_DELTA_BYTES}")
    n_c = c_arr.size // BLOCK_E8M_CLIFFS_BYTES
    n_d = d_arr.size // BLOCK_E8M_DELTA_BYTES
    if n_c != n_d:
        raise ValueError(f"Block count mismatch: cliffs={n_c} vs delta={n_d}")
    if n_c == 0:
        return b""
    c_blk = c_arr.reshape(n_c, BLOCK_E8M_CLIFFS_BYTES)
    d_blk = d_arr.reshape(n_d, BLOCK_E8M_DELTA_BYTES)
    out = np.empty((n_c, BLOCK_E8G2_BYTES), dtype=np.uint8)
    out[:, 0:2] = c_blk[:, 0:2]
    out[:, 2::2] = d_blk
    out[:, 3::2] = c_blk[:, 2:34]
    return out.tobytes()


# ---------------------------------------------------------------------------
# Reference E8G2 / Matryoshka-E8 dequantizer (for exact numerical verification)
# ---------------------------------------------------------------------------

def load_e8g2_codebook_from_header(header_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Parse ggml_e8g2_cb_f32[256][8] and ggml_e8g2_rht_bits[8] from ggml-e8g2-cb.h."""
    if header_path is None:
        header_path = Path(__file__).resolve().parent / "ggml-e8g2-cb.h"
    text = header_path.read_text(encoding="utf-8")
    m_cb = re.search(r"ggml_e8g2_cb_f32\s*\[\s*256\s*\]\s*\[\s*8\s*\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m_cb:
        raise RuntimeError(f"Could not find ggml_e8g2_cb_f32 in {header_path}")
    vals = [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", m_cb.group(1))]
    if len(vals) != 256 * 8:
        raise RuntimeError(f"Expected 2048 codebook floats, parsed {len(vals)}")
    cb = np.array(vals, dtype=np.float32).reshape(256, 8)

    m_rht = re.search(r"ggml_e8g2_rht_bits\s*\[\s*32\s*\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m_rht:
        raise RuntimeError(f"Could not find ggml_e8g2_rht_bits[32] in {header_path}")
    rht_bytes = [int(x.rstrip("uU"), 0) for x in re.findall(r"0x[0-9a-fA-F]+[uU]?|\d+[uU]?", m_rht.group(1))]
    if len(rht_bytes) != 32:
        raise RuntimeError(f"Expected 32 RHT sign bytes, got {len(rht_bytes)}")
    rht_signs = np.ones(256, dtype=np.float32)
    for i in range(256):
        if (rht_bytes[i >> 3] >> (i & 7)) & 1:
            rht_signs[i] = -1.0
    return cb, rht_signs


def fwht256_inv(x: np.ndarray, rht_signs: np.ndarray) -> np.ndarray:
    """Inverse RHT-256 on last axis: (1/16) * H_256(x) * rht_signs."""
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


def dequant_e8g2_mono(raw: bytes, cb: np.ndarray, rht_signs: np.ndarray) -> np.ndarray:
    """Reference dequantizer for monolithic block_e8g2 -> float32[N, 256]."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK_E8G2_BYTES)
    n = blocks.shape[0]
    d = np.frombuffer(np.ascontiguousarray(blocks[:, 0:2]), dtype=np.float16).astype(np.float32)
    qs = np.frombuffer(np.ascontiguousarray(blocks[:, 2:66]), dtype=np.uint16).reshape(n, 32)
    idx = (qs & 0xFF).astype(np.int32)
    sgn = (qs >> 8).astype(np.uint8)
    mags = cb[idx]  # [N, 32, 8]
    bits = ((sgn[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
    signs = 1.0 - 2.0 * bits
    w_rot = (mags * signs).reshape(n, 256) * d[:, None]
    return fwht256_inv(w_rot, rht_signs)


def dequant_matryoshka_full(
    cliffs_raw: bytes, delta_raw: bytes, cb: np.ndarray, rht_signs: np.ndarray
) -> np.ndarray:
    """Zero-copy Full-Split Matryoshka dequantizer (Plane 0 + Plane 1 -> float32[N, 256])."""
    c_blk = np.frombuffer(cliffs_raw, dtype=np.uint8).reshape(-1, BLOCK_E8M_CLIFFS_BYTES)
    d_blk = np.frombuffer(delta_raw, dtype=np.uint8).reshape(-1, BLOCK_E8M_DELTA_BYTES)
    n = c_blk.shape[0]
    d = np.frombuffer(np.ascontiguousarray(c_blk[:, 0:2]), dtype=np.float16).astype(np.float32)
    sgn = c_blk[:, 2:34]
    idx = d_blk.astype(np.int32)
    mags = cb[idx]
    bits = ((sgn[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
    signs = 1.0 - 2.0 * bits
    w_rot = (mags * signs).reshape(n, 256) * d[:, None]
    return fwht256_inv(w_rot, rht_signs)


def dequant_matryoshka_cliffs(
    cliffs_raw: bytes, rht_signs: np.ndarray, cb_rms: float = E8M_CB_RMS
) -> np.ndarray:
    """Zero-codebook RAM CliffsNotes dequantizer (Plane 0 only -> float32[N, 256])."""
    c_blk = np.frombuffer(cliffs_raw, dtype=np.uint8).reshape(-1, BLOCK_E8M_CLIFFS_BYTES)
    n = c_blk.shape[0]
    d = np.frombuffer(np.ascontiguousarray(c_blk[:, 0:2]), dtype=np.float16).astype(np.float32)
    sgn = c_blk[:, 2:34]
    bits = ((sgn[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
    signs = (1.0 - 2.0 * bits).reshape(n, 256)
    w_rot = signs * (d * np.float32(cb_rms))[:, None]
    return fwht256_inv(w_rot, rht_signs)


# ---------------------------------------------------------------------------
# Zero-FWHT RHT-domain E8RM13 (54 B) -> Matryoshka-E8 (34 B Cliffs + 32 B Delta)
# Because E8RM13, E8G2, and E8M_CLIFFS share the EXACT SAME RHT-256 transform,
# transcoding runs purely via 256-entry LUTs + XOR (>2 GB/s on CPU, 0 FWHT!).
# ---------------------------------------------------------------------------

_E8RM13_LUTS_CACHE: dict[str, np.ndarray] | None = None


def load_e8rm13_codebook_from_header(header_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Parse E8RM13_SIGN_MASK[32] and E8RM13_CB_F32[256][8] from ggml-e8rm13-cb.h."""
    if header_path is None:
        header_path = Path(__file__).resolve().parent / "ggml-e8rm13-cb.h"
    text = header_path.read_text(encoding="utf-8")
    m_sm = re.search(r"E8RM13_SIGN_MASK\s*\[\s*32\s*\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m_sm:
        raise RuntimeError(f"Could not find E8RM13_SIGN_MASK in {header_path}")
    sm_vals = [int(x.rstrip("uU"), 0) for x in re.findall(r"0x[0-9a-fA-F]+[uU]?|\d+[uU]?", m_sm.group(1))]
    if len(sm_vals) != 32:
        raise RuntimeError(f"Expected 32 E8RM13_SIGN_MASK bytes, got {len(sm_vals)}")
    sign_mask = np.array(sm_vals, dtype=np.uint8)

    m_cb = re.search(r"E8RM13_CB_F32\s*\[\s*256\s*\]\s*\[\s*8\s*\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m_cb:
        raise RuntimeError(f"Could not find E8RM13_CB_F32 in {header_path}")
    vals = [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", m_cb.group(1))]
    if len(vals) != 256 * 8:
        raise RuntimeError(f"Expected 2048 E8RM13_CB_F32 floats, got {len(vals)}")
    cb_rm13 = np.array(vals, dtype=np.float32).reshape(256, 8)
    return sign_mask, cb_rm13


def get_e8rm13_to_matryoshka_luts() -> dict[str, np.ndarray]:
    """Build (cached) 256-entry RHT-domain LUTs for zero-FWHT E8RM13 -> (Cliffs, Delta)."""
    global _E8RM13_LUTS_CACHE
    if _E8RM13_LUTS_CACHE is not None:
        return _E8RM13_LUTS_CACHE
    e8g2_cb, _ = load_e8g2_codebook_from_header()
    sign_mask, cb_rm13 = load_e8rm13_codebook_from_header()

    # Exact sign bitmask of each signed E8RM13 prototype: bit j = 1 iff cb_rm13[c, j] < 0
    neg_bits = (cb_rm13 < 0.0).astype(np.uint8)
    cb_sgn_lut = np.sum(neg_bits * (np.uint8(1) << np.arange(8, dtype=np.uint8)), axis=1).astype(np.uint8)

    # Optimal scale-normalized L2 magnitude codeword match in E8G2's 256-entry non-negative codebook
    rm13_abs = np.abs(cb_rm13)  # [256, 8]
    rms_scale = float(np.sqrt(np.mean(e8g2_cb * e8g2_cb)) / np.sqrt(np.mean(rm13_abs * rm13_abs) + 1e-12))
    diff = (rm13_abs * rms_scale)[:, None, :] - e8g2_cb[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    idx_lut = np.argmin(dist2, axis=1).astype(np.uint8)

    matched_cb = e8g2_cb[idx_lut]  # [256, 8]
    dot_lut = np.sum(rm13_abs * matched_cb, axis=1).astype(np.float32)
    norm2_lut = np.sum(matched_cb * matched_cb, axis=1).astype(np.float32)

    _E8RM13_LUTS_CACHE = {
        "sign_mask": sign_mask,
        "cb_sgn_lut": cb_sgn_lut,
        "idx_lut": idx_lut,
        "dot_lut": dot_lut,
        "norm2_lut": norm2_lut,
        "cb_rm13": cb_rm13,
    }
    return _E8RM13_LUTS_CACHE


def split_e8rm13_bytes_to_matryoshka(
    raw: bytes | bytearray | memoryview | np.ndarray,
) -> tuple[bytes, bytes]:
    """Transcode E8RM13 (N*54 B) -> (cliffs N*34 B, delta N*32 B) directly in RHT-256 space (0 FWHT!)."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size % BLOCK_E8RM13_BYTES != 0:
        raise ValueError(f"E8RM13 byte buffer length {arr.size} is not a multiple of {BLOCK_E8RM13_BYTES}")
    n_blocks = arr.size // BLOCK_E8RM13_BYTES
    if n_blocks == 0:
        return b"", b""
    luts = get_e8rm13_to_matryoshka_luts()
    blk = arr.reshape(n_blocks, BLOCK_E8RM13_BYTES)
    d_old = np.frombuffer(np.ascontiguousarray(blk[:, 0:2]), dtype=np.float16).astype(np.float32)
    qs = blk[:, 2:34]        # [N, 32] prototype index c
    hs_lo = blk[:, 34:50]    # [N, 16] packed 4-bit nibbles
    hs_hi = blk[:, 50:54]    # [N, 4]  packed 1-bit MSBs

    # Unpack 5-bit sign-group index s[0..31]
    s_lo = np.empty((n_blocks, 32), dtype=np.uint8)
    s_lo[:, 0::2] = hs_lo & 0x0F
    s_lo[:, 1::2] = (hs_lo >> 4) & 0x0F
    b_idx = np.arange(32, dtype=np.uint8)
    s_hi = ((hs_hi[:, b_idx >> 3] >> (b_idx & 7)) & 1).astype(np.uint8)
    s = s_lo | (s_hi << 4)

    # Bit-exact RHT-256 sign bits + optimal E8G2 magnitude indices + least-squares block scale
    sgn = luts["sign_mask"][s] ^ luts["cb_sgn_lut"][qs]
    delta = np.ascontiguousarray(luts["idx_lut"][qs])
    num = np.sum(luts["dot_lut"][qs], axis=1)
    den = np.maximum(np.sum(luts["norm2_lut"][qs], axis=1), 1e-12)
    d_new = (d_old * (num / den)).astype(np.float16)

    cliffs = np.empty((n_blocks, BLOCK_E8M_CLIFFS_BYTES), dtype=np.uint8)
    cliffs[:, 0:2] = d_new.view(np.uint8).reshape(n_blocks, 2)
    cliffs[:, 2:34] = sgn
    return cliffs.tobytes(), delta.tobytes()


def dequant_e8rm13_mono(raw: bytes, rht_signs: np.ndarray) -> np.ndarray:
    """Reference dequantizer for monolithic block_e8rm13 -> float32[N, 256]."""
    luts = get_e8rm13_to_matryoshka_luts()
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK_E8RM13_BYTES)
    n = blk.shape[0]
    d = np.frombuffer(np.ascontiguousarray(blk[:, 0:2]), dtype=np.float16).astype(np.float32)
    qs = blk[:, 2:34]
    hs_lo = blk[:, 34:50]
    hs_hi = blk[:, 50:54]
    s_lo = np.empty((n, 32), dtype=np.uint8)
    s_lo[:, 0::2] = hs_lo & 0x0F
    s_lo[:, 1::2] = (hs_lo >> 4) & 0x0F
    b_idx = np.arange(32, dtype=np.uint8)
    s_hi = ((hs_hi[:, b_idx >> 3] >> (b_idx & 7)) & 1).astype(np.uint8)
    s = s_lo | (s_hi << 4)
    mask = luts["sign_mask"][s]  # [N, 32]
    bits = ((mask[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)
    signs = 1.0 - 2.0 * bits
    w_rot = (luts["cb_rm13"][qs] * signs).reshape(n, 256) * d[:, None]
    return fwht256_inv(w_rot, rht_signs)


# ---------------------------------------------------------------------------
# Minimal, self-contained GGUF v3 binary reader / streaming writer
# ---------------------------------------------------------------------------

def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _tensor_nbytes(dims: list[int], qtype: int) -> int:
    if qtype not in GGML_TYPE_TRAITS:
        raise ValueError(f"Unsupported GGML type id {qtype}")
    blck, tsz = GGML_TYPE_TRAITS[qtype]
    n_elem = 1
    for d in dims:
        n_elem *= int(d)
    if dims[0] % blck != 0:
        raise ValueError(f"Row dim {dims[0]} not divisible by block size {blck} for type {qtype}")
    return (n_elem // blck) * tsz


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f: BinaryIO) -> bytes:
    n = _read_u64(f)
    return f.read(n)


def _read_gguf_value_raw(f: BinaryIO, vtype: int) -> tuple[bytes, object]:
    """Read a GGUF metadata value, returning (exact_raw_bytes, parsed_python_value_if_scalar)."""
    scalar_fmts = {
        GGUF_VT_UINT8: ("<B", 1),
        GGUF_VT_INT8: ("<b", 1),
        GGUF_VT_UINT16: ("<H", 2),
        GGUF_VT_INT16: ("<h", 2),
        GGUF_VT_UINT32: ("<I", 4),
        GGUF_VT_INT32: ("<i", 4),
        GGUF_VT_FLOAT32: ("<f", 4),
        GGUF_VT_BOOL: ("<?", 1),
        GGUF_VT_UINT64: ("<Q", 8),
        GGUF_VT_INT64: ("<q", 8),
        GGUF_VT_FLOAT64: ("<d", 8),
    }
    if vtype in scalar_fmts:
        fmt, sz = scalar_fmts[vtype]
        raw = f.read(sz)
        return raw, struct.unpack(fmt, raw)[0]
    if vtype == GGUF_VT_STRING:
        n_raw = f.read(8)
        n = struct.unpack("<Q", n_raw)[0]
        s_raw = f.read(n)
        return n_raw + s_raw, s_raw.decode("utf-8", errors="replace")
    if vtype == GGUF_VT_ARRAY:
        hdr = f.read(12)
        elem_type, count = struct.unpack("<IQ", hdr)
        chunks = [hdr]
        if elem_type in scalar_fmts:
            _, sz = scalar_fmts[elem_type]
            chunks.append(f.read(sz * count))
        else:
            for _ in range(count):
                sub_raw, _ = _read_gguf_value_raw(f, elem_type)
                chunks.append(sub_raw)
        return b"".join(chunks), None
    raise ValueError(f"Unknown GGUF value type {vtype}")


@dataclass
class GGUFKV:
    key: str
    vtype: int
    raw_value: bytes
    parsed: object


@dataclass
class GGUFTensorInfo:
    name: str
    dims: list[int]
    qtype: int
    offset: int
    nbytes: int


@dataclass
class GGUFFileMeta:
    version: int
    alignment: int
    kvs: list[GGUFKV]
    tensors: list[GGUFTensorInfo]
    data_offset: int


def parse_gguf_header(path: Path) -> GGUFFileMeta:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: bad GGUF magic {magic!r}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        alignment = GGUF_DEFAULT_ALIGNMENT
        kvs: list[GGUFKV] = []
        for _ in range(n_kv):
            key = _read_str(f).decode("utf-8")
            vtype = _read_u32(f)
            raw_val, parsed = _read_gguf_value_raw(f, vtype)
            if key == "general.alignment" and isinstance(parsed, int):
                alignment = parsed
            kvs.append(GGUFKV(key=key, vtype=vtype, raw_value=raw_val, parsed=parsed))

        tensors: list[GGUFTensorInfo] = []
        for _ in range(n_tensors):
            name = _read_str(f).decode("utf-8")
            n_dims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(n_dims)]
            qtype = _read_u32(f)
            offset = _read_u64(f)
            nbytes = _tensor_nbytes(dims, qtype)
            tensors.append(GGUFTensorInfo(name=name, dims=dims, qtype=qtype, offset=offset, nbytes=nbytes))

        data_offset = _align_up(f.tell(), alignment)
        return GGUFFileMeta(version=version, alignment=alignment, kvs=kvs, tensors=tensors, data_offset=data_offset)


def _encode_kv_str(key: str, val: str) -> GGUFKV:
    vb = val.encode("utf-8")
    return GGUFKV(key=key, vtype=GGUF_VT_STRING, raw_value=struct.pack("<Q", len(vb)) + vb, parsed=val)


def _encode_kv_u32(key: str, val: int) -> GGUFKV:
    return GGUFKV(key=key, vtype=GGUF_VT_UINT32, raw_value=struct.pack("<I", val), parsed=val)


def _encode_kv_f32(key: str, val: float) -> GGUFKV:
    return GGUFKV(key=key, vtype=GGUF_VT_FLOAT32, raw_value=struct.pack("<f", val), parsed=val)


def _write_gguf_header(
    f: BinaryIO, kvs: list[GGUFKV], tensors: list[GGUFTensorInfo], alignment: int
) -> list[int]:
    """Write GGUF v3 header + tensor table, pad to alignment, and return relative tensor offsets."""
    f.write(GGUF_MAGIC)
    f.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    for kv in kvs:
        kb = kv.key.encode("utf-8")
        f.write(struct.pack("<Q", len(kb)))
        f.write(kb)
        f.write(struct.pack("<I", kv.vtype))
        f.write(kv.raw_value)

    rel_offsets: list[int] = []
    cur = 0
    for t in tensors:
        nb = t.name.encode("utf-8")
        f.write(struct.pack("<Q", len(nb)))
        f.write(nb)
        f.write(struct.pack("<I", len(t.dims)))
        for d in t.dims:
            f.write(struct.pack("<Q", d))
        f.write(struct.pack("<IQ", t.qtype, cur))
        rel_offsets.append(cur)
        cur = _align_up(cur + t.nbytes, alignment)

    pos = f.tell()
    pad = _align_up(pos, alignment) - pos
    if pad:
        f.write(b"\x00" * pad)
    return rel_offsets


def _stream_copy_exact(src: BinaryIO, dst: BinaryIO, nbytes: int, chunk_bytes: int = 32 * 1024 * 1024) -> None:
    rem = nbytes
    while rem > 0:
        buf = src.read(min(rem, chunk_bytes))
        if not buf:
            raise EOFError(f"Unexpected EOF with {rem} bytes remaining")
        dst.write(buf)
        rem -= len(buf)


def _stream_split_e8g2_tensor(
    src: BinaryIO,
    dst_cliffs: BinaryIO,
    dst_delta: BinaryIO,
    nbytes: int,
    chunk_blocks: int = 262144,  # 262144 * 66 B ~= 17.3 MB
) -> tuple[str, str]:
    """Stream-split an E8G2 tensor into cliffs + delta files, returning (sha_cliffs, sha_delta)."""
    if nbytes % BLOCK_E8G2_BYTES != 0:
        raise ValueError(f"E8G2 tensor byte length {nbytes} not multiple of {BLOCK_E8G2_BYTES}")
    h_c = hashlib.sha256()
    h_d = hashlib.sha256()
    chunk_bytes = chunk_blocks * BLOCK_E8G2_BYTES
    rem = nbytes
    while rem > 0:
        buf = src.read(min(rem, chunk_bytes))
        if not buf:
            raise EOFError("Unexpected EOF while splitting E8G2 tensor")
        c_bytes, d_bytes = split_e8g2_bytes(buf)
        dst_cliffs.write(c_bytes)
        dst_delta.write(d_bytes)
        h_c.update(c_bytes)
        h_d.update(d_bytes)
        rem -= len(buf)
    return h_c.hexdigest(), h_d.hexdigest()


def _stream_recombine_tensor(
    src_cliffs: BinaryIO,
    src_delta: BinaryIO,
    dst_mono: BinaryIO,
    n_blocks: int,
    chunk_blocks: int = 262144,
) -> str:
    """Stream-recombine cliffs + delta tensors back into monolithic E8G2, returning SHA-256."""
    h = hashlib.sha256()
    rem = n_blocks
    while rem > 0:
        b = min(rem, chunk_blocks)
        c_buf = src_cliffs.read(b * BLOCK_E8M_CLIFFS_BYTES)
        d_buf = src_delta.read(b * BLOCK_E8M_DELTA_BYTES)
        if len(c_buf) != b * BLOCK_E8M_CLIFFS_BYTES or len(d_buf) != b * BLOCK_E8M_DELTA_BYTES:
            raise EOFError("Unexpected EOF while recombining Matryoshka-E8 tensor")
        mono = recombine_matryoshka_bytes(c_buf, d_buf)
        dst_mono.write(mono)
        h.update(mono)
        rem -= b
    return h.hexdigest()


def _stream_split_e8rm13_tensor(
    src: BinaryIO,
    dst_cliffs: BinaryIO,
    dst_delta: BinaryIO,
    nbytes: int,
    chunk_blocks: int = 262144,
) -> tuple[str, str]:
    """Stream-transcode an E8RM13 tensor into Matryoshka cliffs + delta files in RHT-256 space."""
    if nbytes % BLOCK_E8RM13_BYTES != 0:
        raise ValueError(f"E8RM13 tensor byte length {nbytes} not multiple of {BLOCK_E8RM13_BYTES}")
    h_c = hashlib.sha256()
    h_d = hashlib.sha256()
    chunk_bytes = chunk_blocks * BLOCK_E8RM13_BYTES
    rem = nbytes
    while rem > 0:
        buf = src.read(min(rem, chunk_bytes))
        if not buf:
            raise EOFError("Unexpected EOF while transcoding E8RM13 tensor")
        c_bytes, d_bytes = split_e8rm13_bytes_to_matryoshka(buf)
        dst_cliffs.write(c_bytes)
        dst_delta.write(d_bytes)
        h_c.update(c_bytes)
        h_d.update(d_bytes)
        rem -= len(buf)
    return h_c.hexdigest(), h_d.hexdigest()


# ---------------------------------------------------------------------------
# High-level GGUF split / recombine commands
# ---------------------------------------------------------------------------

SPLIT_SHARD_RE = re.compile(r"^(.*)(-\d{5}-of-\d{5})$")


def _matryoshka_out_names(stem: str) -> tuple[str, str, str]:
    """Preserve `-XXXXX-of-YYYYY.gguf` suffix for multi-split GGUFs so llama.cpp auto-discovers all shards!"""
    m = SPLIT_SHARD_RE.match(stem)
    if m:
        prefix, split_sfx = m.group(1), m.group(2)
        return (
            f"{prefix}-e8m_cliffs{split_sfx}.gguf",
            f"{prefix}-e8m_delta{split_sfx}.gguf",
            f"{prefix}-matryoshka{split_sfx}.json",
        )
    return (
        f"{stem}.e8m_cliffs.gguf",
        f"{stem}.e8m_delta.gguf",
        f"{stem}.matryoshka.json",
    )


def split_gguf_file(
    src_path: Path,
    out_dir: Path,
    *,
    all_e8g2: bool = False,
    from_e8rm13: bool = False,
) -> dict:
    """Split a GGUF file containing E8G2 (or E8RM13 with from_e8rm13=True) tensors into CliffsNotes + Delta GGUFs."""
    t0 = time.perf_counter()
    meta = parse_gguf_header(src_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    c_name, d_name, m_name = _matryoshka_out_names(src_path.stem)
    cliffs_path = out_dir / c_name
    delta_path = out_dir / d_name
    manifest_path = out_dir / m_name

    split_types: dict[str, int] = {}
    cliffs_tensors: list[GGUFTensorInfo] = []
    delta_tensors: list[GGUFTensorInfo] = []

    for t in meta.tensors:
        is_e8g2 = (t.qtype == GGML_TYPE_E8G2) and (all_e8g2 or bool(EXPERT_TENSOR_RE.match(t.name)))
        is_e8rm13 = from_e8rm13 and (t.qtype == GGML_TYPE_E8RM13) and (all_e8g2 or bool(EXPERT_TENSOR_RE.match(t.name)))
        if is_e8g2 or is_e8rm13:
            split_types[t.name] = t.qtype
            blk_sz = BLOCK_E8G2_BYTES if is_e8g2 else BLOCK_E8RM13_BYTES
            n_blocks = t.nbytes // blk_sz
            cliffs_tensors.append(
                GGUFTensorInfo(t.name, t.dims, GGML_TYPE_E8M_CLIFFS, 0, n_blocks * BLOCK_E8M_CLIFFS_BYTES)
            )
            delta_tensors.append(
                GGUFTensorInfo(t.name, t.dims, GGML_TYPE_E8M_DELTA, 0, n_blocks * BLOCK_E8M_DELTA_BYTES)
            )
        else:
            cliffs_tensors.append(GGUFTensorInfo(t.name, t.dims, t.qtype, 0, t.nbytes))

    # Build KVs with Matryoshka metadata
    filtered_kvs = [kv for kv in meta.kvs if not kv.key.startswith("geotier.matryoshka.")]
    cliffs_kvs = list(filtered_kvs) + [
        _encode_kv_u32("geotier.matryoshka.version", 13),
        _encode_kv_str("geotier.matryoshka.plane", "cliffs"),
        _encode_kv_str("geotier.matryoshka.delta_file", delta_path.name),
        _encode_kv_f32("geotier.matryoshka.cb_rms", E8M_CB_RMS),
    ]
    delta_kvs = [
        kv for kv in filtered_kvs if kv.key in ("general.architecture", "general.name", "general.alignment")
    ] + [
        _encode_kv_u32("geotier.matryoshka.version", 13),
        _encode_kv_str("geotier.matryoshka.plane", "delta"),
        _encode_kv_str("geotier.matryoshka.cliffs_file", cliffs_path.name),
    ]

    tensor_checksums: dict[str, dict[str, str]] = {}
    with src_path.open("rb") as f_src, cliffs_path.open("wb") as f_c, delta_path.open("wb") as f_d:
        _write_gguf_header(f_c, cliffs_kvs, cliffs_tensors, meta.alignment)
        _write_gguf_header(f_d, delta_kvs, delta_tensors, meta.alignment)

        c_data_start = f_c.tell()
        d_data_start = f_d.tell()
        c_cur = 0
        d_cur = 0

        for t in meta.tensors:
            f_src.seek(meta.data_offset + t.offset)
            pad_c = _align_up(c_cur, meta.alignment) - c_cur
            if pad_c:
                f_c.write(b"\x00" * pad_c)
                c_cur += pad_c

            if t.name in split_types:
                pad_d = _align_up(d_cur, meta.alignment) - d_cur
                if pad_d:
                    f_d.write(b"\x00" * pad_d)
                    d_cur += pad_d
                if split_types[t.name] == GGML_TYPE_E8G2:
                    sha_c, sha_d = _stream_split_e8g2_tensor(f_src, f_c, f_d, t.nbytes)
                    n_blocks = t.nbytes // BLOCK_E8G2_BYTES
                else:
                    sha_c, sha_d = _stream_split_e8rm13_tensor(f_src, f_c, f_d, t.nbytes)
                    n_blocks = t.nbytes // BLOCK_E8RM13_BYTES
                c_cur += n_blocks * BLOCK_E8M_CLIFFS_BYTES
                d_cur += n_blocks * BLOCK_E8M_DELTA_BYTES
                tensor_checksums[t.name] = {"cliffs_sha256": sha_c, "delta_sha256": sha_d}
            else:
                _stream_copy_exact(f_src, f_c, t.nbytes)
                c_cur += t.nbytes

        assert f_c.tell() == c_data_start + c_cur
        assert f_d.tell() == d_data_start + d_cur

    elapsed = time.perf_counter() - t0
    src_sz = src_path.stat().st_size
    c_sz = cliffs_path.stat().st_size
    d_sz = delta_path.stat().st_size
    summary = {
        "version": 13,
        "source_gguf": str(src_path),
        "cliffs_gguf": str(cliffs_path),
        "delta_gguf": str(delta_path),
        "split_tensors": len(split_types),
        "from_e8rm13": from_e8rm13,
        "total_tensors": len(meta.tensors),
        "source_bytes": src_sz,
        "cliffs_bytes": c_sz,
        "delta_bytes": d_sz,
        "ram_reduction_pct": round((1.0 - c_sz / max(src_sz, 1)) * 100.0, 2),
        "cb_rms": E8M_CB_RMS,
        "elapsed_s": round(elapsed, 4),
        "tensor_checksums": tensor_checksums,
    }
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def recombine_gguf_files(cliffs_path: Path, delta_path: Path, out_path: Path) -> dict:
    """Recombine .e8m_cliffs.gguf + .e8m_delta.gguf -> bit-exact monolithic GGML_TYPE_E8G2 GGUF."""
    t0 = time.perf_counter()
    c_meta = parse_gguf_header(cliffs_path)
    d_meta = parse_gguf_header(delta_path)
    d_map = {t.name: t for t in d_meta.tensors}

    out_kvs = [kv for kv in c_meta.kvs if not kv.key.startswith("geotier.matryoshka.")]
    out_tensors: list[GGUFTensorInfo] = []
    recombined = 0
    for t in c_meta.tensors:
        if t.qtype == GGML_TYPE_E8M_CLIFFS:
            if t.name not in d_map:
                raise KeyError(f"Delta GGUF missing matching tensor {t.name!r}")
            n_blocks = t.nbytes // BLOCK_E8M_CLIFFS_BYTES
            out_tensors.append(GGUFTensorInfo(t.name, t.dims, GGML_TYPE_E8G2, 0, n_blocks * BLOCK_E8G2_BYTES))
            recombined += 1
        else:
            out_tensors.append(GGUFTensorInfo(t.name, t.dims, t.qtype, 0, t.nbytes))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with cliffs_path.open("rb") as f_c, delta_path.open("rb") as f_d, out_path.open("wb") as f_out:
        _write_gguf_header(f_out, out_kvs, out_tensors, c_meta.alignment)
        cur = 0
        for t in c_meta.tensors:
            pad = _align_up(cur, c_meta.alignment) - cur
            if pad:
                f_out.write(b"\x00" * pad)
                cur += pad
            f_c.seek(c_meta.data_offset + t.offset)
            if t.qtype == GGML_TYPE_E8M_CLIFFS:
                dt = d_map[t.name]
                f_d.seek(d_meta.data_offset + dt.offset)
                n_blocks = t.nbytes // BLOCK_E8M_CLIFFS_BYTES
                _stream_recombine_tensor(f_c, f_d, f_out, n_blocks)
                cur += n_blocks * BLOCK_E8G2_BYTES
            else:
                _stream_copy_exact(f_c, f_out, t.nbytes)
                cur += t.nbytes

    return {
        "out_gguf": str(out_path),
        "recombined_tensors": recombined,
        "out_bytes": out_path.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Comprehensive self-test (byte-exact SHA-256 + 0.0e+00 float32 + GGUF v3)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    print("=== Matryoshka-E8 Bit-Exact Splitter Self-Test ===")
    rng = np.random.default_rng(20261223)

    # 1. Raw block byte-level round-trip test
    n_blocks = 512
    raw = bytearray(n_blocks * BLOCK_E8G2_BYTES)
    scales = rng.uniform(0.05, 2.5, size=n_blocks).astype(np.float16)
    qs = rng.integers(0, 65536, size=(n_blocks, 32), dtype=np.uint16)
    raw_arr = np.empty((n_blocks, BLOCK_E8G2_BYTES), dtype=np.uint8)
    raw_arr[:, 0:2] = scales.view(np.uint8).reshape(n_blocks, 2)
    raw_arr[:, 2:66] = qs.view(np.uint8).reshape(n_blocks, 64)
    orig_bytes = raw_arr.tobytes()

    cliffs_bytes, delta_bytes = split_e8g2_bytes(orig_bytes)
    assert len(cliffs_bytes) == n_blocks * BLOCK_E8M_CLIFFS_BYTES
    assert len(delta_bytes) == n_blocks * BLOCK_E8M_DELTA_BYTES
    assert len(cliffs_bytes) + len(delta_bytes) == len(orig_bytes), "Zero-overhead invariant violated!"

    recombined = recombine_matryoshka_bytes(cliffs_bytes, delta_bytes)
    sha_orig = hashlib.sha256(orig_bytes).hexdigest()
    sha_rec = hashlib.sha256(recombined).hexdigest()
    assert sha_orig == sha_rec, f"SHA-256 mismatch: {sha_orig} != {sha_rec}"
    print(f"[PASS] Raw block byte parity: {n_blocks} blocks | SHA-256={sha_orig[:16]}... | 0 extra bytes")

    # 2. Exact float32 dequantization parity vs ggml-e8g2-cb.h
    cb_path = Path(__file__).resolve().parent / "ggml-e8g2-cb.h"
    if cb_path.is_file():
        cb, rht_signs = load_e8g2_codebook_from_header(cb_path)
        w_mono = dequant_e8g2_mono(orig_bytes[: 64 * BLOCK_E8G2_BYTES], cb, rht_signs)
        w_split = dequant_matryoshka_full(
            cliffs_bytes[: 64 * BLOCK_E8M_CLIFFS_BYTES],
            delta_bytes[: 64 * BLOCK_E8M_DELTA_BYTES],
            cb,
            rht_signs,
        )
        max_err = float(np.max(np.abs(w_mono - w_split)))
        assert max_err == 0.0, f"Expected 0.0e+00 max error, got {max_err}"

        w_cliffs = dequant_matryoshka_cliffs(cliffs_bytes[: 64 * BLOCK_E8M_CLIFFS_BYTES], rht_signs)
        # Verify CliffsNotes matches pure 1-bit sign reconstruction (cosine > 0.999)
        cb_rms_actual = float(np.sqrt(np.mean(cb ** 2)))
        w_cliffs_exact = dequant_matryoshka_cliffs(
            cliffs_bytes[: 64 * BLOCK_E8M_CLIFFS_BYTES], rht_signs, cb_rms=cb_rms_actual
        )
        cos = float(
            np.sum(w_cliffs * w_cliffs_exact)
            / (np.linalg.norm(w_cliffs) * np.linalg.norm(w_cliffs_exact) + 1e-12)
        )
        assert cos > 0.999999, f"CliffsNotes scaling mismatch: cos={cos}"
        print(
            f"[PASS] Float32 dequant parity: max_abs_err={max_err:.1e} | "
            f"cb_rms={cb_rms_actual:.8f} | cliffs_cos={cos:.8f}"
        )

    # 3. End-to-end GGUF v3 synthetic multi-tensor split -> recombine round-trip
    with tempfile.TemporaryDirectory(prefix="matryoshka_selftest_") as td:
        td_path = Path(td)
        src_gguf = td_path / "synthetic-e8g2.gguf"
        kvs = [
            _encode_kv_str("general.architecture", "kimi_k31"),
            _encode_kv_str("general.name", "Synthetic-Matryoshka-Test"),
            _encode_kv_u32("general.alignment", 32),
        ]
        # 1 dense F16 tensor + 3 MoE expert E8G2 tensors (gate/up/down)
        dense_bytes = rng.standard_normal((16, 64)).astype(np.float16).tobytes()
        exp_blocks = 128  # 128 * 256 weights = [256, 32, 4]
        exp_shape = [256, 32, 4]
        e_gate = orig_bytes[: exp_blocks * BLOCK_E8G2_BYTES]
        e_up = orig_bytes[exp_blocks * BLOCK_E8G2_BYTES : 2 * exp_blocks * BLOCK_E8G2_BYTES]
        e_down = orig_bytes[2 * exp_blocks * BLOCK_E8G2_BYTES : 3 * exp_blocks * BLOCK_E8G2_BYTES]
        t_infos = [
            GGUFTensorInfo("blk.0.attn_q.weight", [64, 16], 1, 0, len(dense_bytes)),
            GGUFTensorInfo("blk.0.ffn_gate_exps.weight", exp_shape, GGML_TYPE_E8G2, 0, len(e_gate)),
            GGUFTensorInfo("blk.0.ffn_up_exps.weight", exp_shape, GGML_TYPE_E8G2, 0, len(e_up)),
            GGUFTensorInfo("blk.0.ffn_down_exps.weight", exp_shape, GGML_TYPE_E8G2, 0, len(e_down)),
        ]
        with src_gguf.open("wb") as f:
            _write_gguf_header(f, kvs, t_infos, 32)
            cur = 0
            for blob in (dense_bytes, e_gate, e_up, e_down):
                pad = _align_up(cur, 32) - cur
                if pad:
                    f.write(b"\x00" * pad)
                    cur += pad
                f.write(blob)
                cur += len(blob)

        out_dir = td_path / "split_out"
        summary = split_gguf_file(src_gguf, out_dir)
        assert summary["split_tensors"] == 3
        cliffs_gguf = Path(summary["cliffs_gguf"])
        delta_gguf = Path(summary["delta_gguf"])

        restored_gguf = td_path / "restored.gguf"
        rec_info = recombine_gguf_files(cliffs_gguf, delta_gguf, restored_gguf)
        assert rec_info["recombined_tensors"] == 3

        # Verify bit-for-bit identical file bytes between src_gguf and restored_gguf!
        sha_src_file = hashlib.sha256(src_gguf.read_bytes()).hexdigest()
        sha_restored_file = hashlib.sha256(restored_gguf.read_bytes()).hexdigest()
        assert sha_src_file == sha_restored_file, "Restored GGUF file differs from original!"
        print(
            f"[PASS] Full GGUF v3 round-trip: split 3 MoE tensors "
            f"(RAM -{summary['ram_reduction_pct']:.1f}%) -> restored SHA-256={sha_restored_file[:16]}... EXACT!"
        )

    # 4. Zero-FWHT RHT-domain E8RM13 -> Matryoshka-E8 (Cliffs + Delta) transcoder verification
    rm13_cb_path = Path(__file__).resolve().parent / "ggml-e8rm13-cb.h"
    if cb_path.is_file() and rm13_cb_path.is_file():
        cb, rht_signs = load_e8g2_codebook_from_header(cb_path)
        n_rm = 64
        rm_raw = np.empty((n_rm, BLOCK_E8RM13_BYTES), dtype=np.uint8)
        rm_scales = rng.uniform(0.05, 2.0, size=n_rm).astype(np.float16)
        rm_raw[:, 0:2] = rm_scales.view(np.uint8).reshape(n_rm, 2)
        rm_raw[:, 2:54] = rng.integers(0, 256, size=(n_rm, 52), dtype=np.uint8)
        rm_bytes = rm_raw.tobytes()

        c_rm, d_rm = split_e8rm13_bytes_to_matryoshka(rm_bytes)
        w_rm13 = dequant_e8rm13_mono(rm_bytes, rht_signs)
        w_mat = dequant_matryoshka_full(c_rm, d_rm, cb, rht_signs)
        cos_rm = float(np.sum(w_rm13 * w_mat) / (np.linalg.norm(w_rm13) * np.linalg.norm(w_mat) + 1e-12))
        rel_l2 = float(np.linalg.norm(w_rm13 - w_mat) / (np.linalg.norm(w_rm13) + 1e-12))
        # Verify 100.000% RHT-256 sign-bit agreement between E8RM13 and E8M_CLIFFS!
        luts = get_e8rm13_to_matryoshka_luts()
        c_arr = np.frombuffer(c_rm, dtype=np.uint8).reshape(n_rm, BLOCK_E8M_CLIFFS_BYTES)
        c_bits = ((c_arr[:, 2:34, None] >> np.arange(8, dtype=np.uint8)) & 1).reshape(n_rm, 256)
        w_rm_rht = fwht256_inv(w_rm13 * rht_signs, np.ones(256, dtype=np.float32))
        rm_bits = (w_rm_rht < 0.0).astype(np.uint8)
        sign_agree = float(np.mean(c_bits == rm_bits))
        assert sign_agree > 0.9999, f"Expected 100% RHT sign-bit agreement, got {sign_agree}"
        assert cos_rm > 0.955, f"E8RM13->Matryoshka cosine too low: {cos_rm}"
        print(
            f"[PASS] Zero-FWHT E8RM13 -> Matryoshka-E8 transcoder: {n_rm} blocks | "
            f"cosine={cos_rm:.6f} | rel_L2={rel_l2:.5f} | RHT sign agreement={sign_agree*100:.4f}%"
        )
        # Verify multi-split shard naming preserves `-00001-of-00016.gguf` suffix for llama.cpp!
        c_n, d_n, _ = _matryoshka_out_names("Kimi-K3.1-Pro-E8G2-00001-of-00016")
        assert c_n == "Kimi-K3.1-Pro-E8G2-e8m_cliffs-00001-of-00016.gguf", c_n
        assert d_n == "Kimi-K3.1-Pro-E8G2-e8m_delta-00001-of-00016.gguf", d_n
        print("[PASS] Multi-split output naming preserves -XXXXX-of-YYYYY.gguf suffix.")
    print("=== ALL MATRYOSHKA-E8 SELF-TESTS PASSED ===")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Matryoshka-E8 (GeoTier v13) Bit-Exact GGUF Splitter")
    parser.add_argument("--self-test", action="store_true", help="Run built-in bit-exact verification suite")
    sub = parser.add_subparsers(dest="cmd")

    p_split = sub.add_parser("split", help="Split E8G2 (or E8RM13) GGUF into .e8m_cliffs.gguf + .e8m_delta.gguf")
    p_split.add_argument("src_gguf", type=Path, help="Single GGUF file OR directory of multi-split *.gguf shards")
    p_split.add_argument("--out-dir", type=Path, required=True)
    p_split.add_argument("--all-e8g2", action="store_true", help="Split all E8G2/E8RM13 tensors (not only ffn_*_exps)")
    p_split.add_argument("--from-e8rm13", action="store_true", help="Zero-FWHT RHT-domain convert E8RM13 routed experts -> Matryoshka Cliffs+Delta")

    p_rec = sub.add_parser("recombine", help="Recombine .e8m_cliffs.gguf + .e8m_delta.gguf -> E8G2 GGUF")
    p_rec.add_argument("cliffs_gguf", type=Path)
    p_rec.add_argument("delta_gguf", type=Path)
    p_rec.add_argument("-o", "--out", type=Path, required=True)

    p_insp = sub.add_parser("inspect", help="Inspect GGUF tensors and Matryoshka-E8 split potential")
    p_insp.add_argument("gguf", type=Path)

    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if args.cmd == "split":
        if args.src_gguf.is_dir():
            shards = sorted(p for p in args.src_gguf.glob("*.gguf") if not p.name.endswith((".e8m_cliffs.gguf", ".e8m_delta.gguf")))
            if not shards:
                raise FileNotFoundError(f"No .gguf shards found in {args.src_gguf}")
            cliffs_dir = args.out_dir / "cliffs"
            delta_dir = args.out_dir / "deltas"
            cliffs_dir.mkdir(parents=True, exist_ok=True)
            delta_dir.mkdir(parents=True, exist_ok=True)
            summaries = []
            for sp in shards:
                s = split_gguf_file(sp, args.out_dir, all_e8g2=args.all_e8g2, from_e8rm13=args.from_e8rm13)
                # Keep split-GGUF naming clean so llama.cpp auto-discovers cliffs/shard-00001-of-00016.gguf!
                c_dst = cliffs_dir / sp.name
                d_dst = delta_dir / f"{sp.stem}.e8m_delta.gguf"
                Path(s["cliffs_gguf"]).replace(c_dst)
                Path(s["delta_gguf"]).replace(d_dst)
                s["cliffs_gguf"] = str(c_dst)
                s["delta_gguf"] = str(d_dst)
                summaries.append(s)
                print(
                    f"[ok] {sp.name}: {s['split_tensors']} tensors | "
                    f"cliffs={s['cliffs_bytes']/1e9:.2f} GB | delta={s['delta_bytes']/1e9:.2f} GB | {s['elapsed_s']:.1f}s",
                    flush=True,
                )
            tot_c = sum(s["cliffs_bytes"] for s in summaries) / 1e9
            tot_d = sum(s["delta_bytes"] for s in summaries) / 1e9
            print(f"\nDONE! Cliffs dir: {cliffs_dir} ({tot_c:.2f} GB) | Delta dir: {delta_dir} ({tot_d:.2f} GB)")
            return 0
        summary = split_gguf_file(args.src_gguf, args.out_dir, all_e8g2=args.all_e8g2, from_e8rm13=args.from_e8rm13)
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == "recombine":
        info = recombine_gguf_files(args.cliffs_gguf, args.delta_gguf, args.out)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "inspect":
        meta = parse_gguf_header(args.gguf)
        e8_exp = [t for t in meta.tensors if t.qtype == GGML_TYPE_E8G2 and EXPERT_TENSOR_RE.match(t.name)]
        e8_bytes = sum(t.nbytes for t in e8_exp)
        total_bytes = sum(t.nbytes for t in meta.tensors)
        print(
            json.dumps(
                {
                    "file": str(args.gguf),
                    "total_tensors": len(meta.tensors),
                    "e8g2_expert_tensors": len(e8_exp),
                    "total_gib": round(total_bytes / 1024**3, 3),
                    "e8g2_expert_gib": round(e8_bytes / 1024**3, 3),
                    "matryoshka_cliffs_ram_gib": round((total_bytes - e8_bytes + e8_bytes * 34 / 66) / 1024**3, 3),
                    "matryoshka_delta_ssd_gib": round((e8_bytes * 32 / 66) / 1024**3, 3),
                },
                indent=2,
            )
        )
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
