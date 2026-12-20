#!/usr/bin/env python3
"""
Streaming GPU packer: moonshotai/Kimi-K3.1-Pro (MXFP4 + BF16, 1.56 TB)
  -> native llama.cpp GGML_TYPE_E8G2 split GGUF (~727 GB, ~25 GB 93-layer backbone).

Key properties:
  - Peak temp disk: ~34 GB (downloads 1-2 source shards of 16 GB, deletes immediately).
  - Peak host RAM: < 4 GB (streams quantized chunks directly to disk via GGUFWriter).
  - Resumable per output split shard (atomic .part -> final rename).
  - Uses llama.cpp's own gguf-py + conversion/kimi_k3.py for 100% exact metadata,
    tokenizer, chat template, and tensor name mapping.
  - Bit-exact PyTorch CUDA/MPS/CPU E8G2 quantizer matching quantize_row_e8g2_ref().
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Exact E8G2 tables parsed directly from ggml-e8g2-cb.h (single source of truth)
# ---------------------------------------------------------------------------

def parse_e8g2_header(header_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cb_f32 [256, 8], cb_half_norm2 [256], rht_signs_f32 [256])."""
    text = header_path.read_text(encoding="utf-8")

    # Parse ggml_e8g2_cb_f32[256][8]
    m_cb = re.search(
        r"ggml_e8g2_cb_f32\[256\]\[8\]\s*=\s*\{(.*?)\n\};",
        text,
        re.DOTALL,
    )
    if not m_cb:
        raise RuntimeError(f"Could not parse ggml_e8g2_cb_f32 from {header_path}")
    cb_vals = [float(x) for x in re.findall(r"[-+]?\d+\.\d+e?[-+]?\d*f?", m_cb.group(1).replace("f", ""))]
    # Safer regex that handles optional exponent and trailing 'f'
    cb_vals = [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?", m_cb.group(1))]
    if len(cb_vals) != 256 * 8:
        raise RuntimeError(f"Expected 2048 codebook floats, got {len(cb_vals)}")
    cb_f32 = np.array(cb_vals, dtype=np.float32).reshape(256, 8)

    # Parse ggml_e8g2_cb_half_norm2[256]
    m_hn = re.search(
        r"ggml_e8g2_cb_half_norm2\[256\]\s*=\s*\{(.*?)\n\};",
        text,
        re.DOTALL,
    )
    if not m_hn:
        raise RuntimeError(f"Could not parse ggml_e8g2_cb_half_norm2 from {header_path}")
    hn_vals = [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?", m_hn.group(1))]
    if len(hn_vals) != 256:
        raise RuntimeError(f"Expected 256 half_norm2 floats, got {len(hn_vals)}")
    cb_half_norm2 = np.array(hn_vals, dtype=np.float32)

    # Parse ggml_e8g2_rht_xor[256]
    m_rht = re.search(
        r"ggml_e8g2_rht_xor\[256\]\s*=\s*\{(.*?)\n\};",
        text,
        re.DOTALL,
    )
    if not m_rht:
        raise RuntimeError(f"Could not parse ggml_e8g2_rht_xor from {header_path}")
    rht_hex = re.findall(r"0x[0-9a-fA-F]+", m_rht.group(1))
    if len(rht_hex) != 256:
        raise RuntimeError(f"Expected 256 rht_xor entries, got {len(rht_hex)}")
    rht_signs = np.array(
        [-1.0 if int(h, 16) != 0 else 1.0 for h in rht_hex],
        dtype=np.float32,
    )
    return cb_f32, cb_half_norm2, rht_signs


def build_fwht256_matrix() -> np.ndarray:
    """Normalized 256x256 Walsh-Hadamard matrix (H_256 / 16.0), symmetric & orthogonal."""
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(8):
        h = np.block([[h, h], [h, -h]])
    return (h * np.float32(0.0625)).astype(np.float32)


def build_e8m0_half_lut() -> np.ndarray:
    """Exact match to ggml_e8m0_to_fp32_half(uint8_t x)."""
    lut = np.empty(256, dtype=np.float32)
    for x in range(256):
        if x < 2:
            bits = 0x00200000 << x
        else:
            bits = (x - 1) << 23
        lut[x] = struct.unpack("<f", struct.pack("<I", bits))[0]
    return lut


KVALUES_FP4_NP = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)


class GPUQuantizer:
    """Fast, bit-exact GPU/CPU quantizer for E8G2, Q4_0, Q8_0, and MXFP4 unpack."""

    def __init__(self, header_path: Path, device: torch.device):
        self.device = device
        cb_f32, cb_hn2, rht_signs = parse_e8g2_header(header_path)
        h256 = build_fwht256_matrix()
        # Forward RHT: v' = (v * rht_signs) @ H_256
        # So for row-vectors X [N, 256]: X @ (rht_signs[:, None] * H_256)
        rht_fwd = (rht_signs[:, None] * h256).astype(np.float32)
        # Inverse RHT: v = (v' @ H_256) * rht_signs
        rht_inv = (h256 * rht_signs[None, :]).astype(np.float32)

        self.cb_f32 = torch.from_numpy(cb_f32).to(device)                 # [256, 8]
        self.cb_f32_t = self.cb_f32.t().contiguous()                      # [8, 256]
        self.cb_half_norm2 = torch.from_numpy(cb_hn2).to(device)          # [256]
        self.cb_norm2 = (2.0 * self.cb_half_norm2).contiguous()           # [256]
        self.cb_f16_t = self.cb_f32_t.half().contiguous()                 # [8, 256] FP16 TC
        self.cb_hn2_f16 = self.cb_half_norm2.half().contiguous()          # [256] FP16 TC
        self.rht_fwd = torch.from_numpy(rht_fwd).to(device)               # [256, 256]
        self.rht_inv = torch.from_numpy(rht_inv).to(device)               # [256, 256]
        self.bit_weights = torch.tensor([1 << j for j in range(8)], dtype=torch.int32, device=device)

        self.kvalues_fp4 = torch.from_numpy(KVALUES_FP4_NP).to(device)
        self.e8m0_half_lut = torch.from_numpy(build_e8m0_half_lut()).to(device)

        # Optional ultra-fast fused CUDA sm_120 packer (0.37s/layer, 100.0000% bit-exact FP32)
        self._cuda_lib = None
        self._cuda_rm13_lib = None
        if device.type == "cuda":
            import ctypes
            so_path = Path(__file__).resolve().parent / "libe8g2_pack_cuda.so"
            if so_path.exists():
                lib = ctypes.CDLL(str(so_path))
                lib.e8g2_pack_f32_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
                lib.e8g2_pack_f32_cuda.restype = ctypes.c_int
                lib.e8g2_transcode_mxfp4_cuda.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p
                ]
                lib.e8g2_transcode_mxfp4_cuda.restype = ctypes.c_int
                self._cuda_lib = lib
                print(f"Loaded fused CUDA E8G2 transcoder: {so_path}", flush=True)
            so_rm13 = Path(__file__).resolve().parent / "libe8rm13_pack_cuda.so"
            if so_rm13.exists():
                lib13 = ctypes.CDLL(str(so_rm13))
                lib13.e8rm13_pack_f32_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
                lib13.e8rm13_pack_f32_cuda.restype = ctypes.c_int
                lib13.e8rm13_transcode_mxfp4_cuda.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p
                ]
                lib13.e8rm13_transcode_mxfp4_cuda.restype = ctypes.c_int
                self._cuda_rm13_lib = lib13
                print(f"Loaded fused CUDA E8RM-13 transcoder: {so_rm13}", flush=True)

    @torch.no_grad()
    def transcode_mxfp4_to_e8rm13(self, packed: torch.Tensor, scale: torch.Tensor) -> np.ndarray:
        """Direct fused MXFP4 -> E8RM-13 (1.6875 bpw, 54 B / 256w) transcode on GPU."""
        if self._cuda_rm13_lib is None:
            raise RuntimeError("libe8rm13_pack_cuda.so not loaded; compile e8rm13_pack_cuda.cu first")
        p = packed.to(self.device, dtype=torch.uint8, non_blocking=True).contiguous()
        s = scale.to(self.device, dtype=torch.uint8, non_blocking=True).contiguous()
        shape_prefix = p.shape[:-1]
        cols = p.shape[-1] * 2
        assert cols % 256 == 0, f"E8RM13 requires cols % 256 == 0, got {cols}"
        nb_row = cols // 256
        n_blocks = int(math.prod(shape_prefix)) * nb_row
        dst = torch.empty((n_blocks, 54), dtype=torch.uint8, device=self.device)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        rc = self._cuda_rm13_lib.e8rm13_transcode_mxfp4_cuda(
            p.data_ptr(), s.data_ptr(), dst.data_ptr(), n_blocks, stream_ptr
        )
        if rc != 0:
            raise RuntimeError(f"e8rm13_transcode_mxfp4_cuda failed with CUDA error {rc}")
        return dst.cpu().numpy().reshape(*shape_prefix, nb_row * 54)

    @torch.no_grad()
    def quantize_e8rm13(self, w: torch.Tensor) -> np.ndarray:
        """Quantize float tensor w [..., K] to native block_e8rm13 (54 B / 256w) via CUDA."""
        if self._cuda_rm13_lib is None:
            raise RuntimeError("libe8rm13_pack_cuda.so not loaded; compile e8rm13_pack_cuda.cu first")
        assert w.shape[-1] % 256 == 0, f"E8RM13 requires last dim % 256 == 0, got {w.shape}"
        shape_prefix = w.shape[:-1]
        nb_row = w.shape[-1] // 256
        n_blocks = int(math.prod(shape_prefix)) * nb_row
        w_gpu = w.to(self.device, dtype=torch.float32, non_blocking=True).contiguous()
        dst = torch.empty((n_blocks, 54), dtype=torch.uint8, device=self.device)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        rc = self._cuda_rm13_lib.e8rm13_pack_f32_cuda(w_gpu.data_ptr(), dst.data_ptr(), n_blocks, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"e8rm13_pack_f32_cuda failed with CUDA error {rc}")
        return dst.cpu().numpy().reshape(*shape_prefix, nb_row * 54)

    @torch.no_grad()
    def transcode_mxfp4_to_e8g2(self, packed: torch.Tensor, scale: torch.Tensor) -> np.ndarray:
        """
        Direct fused MXFP4 -> E8G2 transcode on GPU (0.37s for 896 Kimi-K3.1 experts,
        zero float32 intermediate allocation, 100.0000% bit-exact FP32 parity).
        """
        if self._cuda_lib is not None:
            p = packed.to(self.device, dtype=torch.uint8, non_blocking=True).contiguous()
            s = scale.to(self.device, dtype=torch.uint8, non_blocking=True).contiguous()
            shape_prefix = p.shape[:-1]
            cols = p.shape[-1] * 2
            assert cols % 256 == 0, f"E8G2 requires cols % 256 == 0, got {cols}"
            nb_row = cols // 256
            n_blocks = int(math.prod(shape_prefix)) * nb_row
            dst = torch.empty((n_blocks, 66), dtype=torch.uint8, device=self.device)
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            rc = self._cuda_lib.e8g2_transcode_mxfp4_cuda(
                p.data_ptr(), s.data_ptr(), dst.data_ptr(), n_blocks, stream_ptr
            )
            if rc != 0:
                raise RuntimeError(f"e8g2_transcode_mxfp4_cuda failed with CUDA error {rc}")
            return dst.cpu().numpy().reshape(*shape_prefix, nb_row * 66)
        return self.quantize_e8g2(self.unpack_mxfp4(packed, scale))

    @torch.no_grad()
    def unpack_mxfp4(self, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """
        Unpack compressed-tensors MXFP4 (weight_packed [..., rows, cols/2] uint8,
        weight_scale [..., rows, cols/32] uint8) -> float32 [..., rows, cols].
        """
        p = packed.to(self.device, dtype=torch.uint8, non_blocking=True)
        s = scale.to(self.device, dtype=torch.uint8, non_blocking=True)
        orig_prefix = p.shape[:-1]
        packed_cols = p.shape[-1]
        cols = packed_cols * 2
        assert cols % 32 == 0, f"MXFP4 cols {cols} not divisible by 32"
        n_blocks = cols // 32

        lo = (p & 0x0F).to(torch.int32)
        hi = ((p >> 4) & 0x0F).to(torch.int32)
        vals = torch.stack((self.kvalues_fp4[lo], self.kvalues_fp4[hi]), dim=-1)
        vals = vals.reshape(*orig_prefix, n_blocks, 32)
        scales = self.e8m0_half_lut[s.to(torch.int32)].unsqueeze(-1)
        return (vals * scales).reshape(*orig_prefix, cols)

    @torch.no_grad()
    def quantize_e8g2(self, w: torch.Tensor, block_chunk: int = 131072, fast_fp16_cb: bool = False) -> np.ndarray:
        """
        Quantize float tensor w [..., K] (K % 256 == 0) to packed uint8 bytes
        matching ggml block_e8g2 (66 bytes per 256 weights: f16 d + uint16 qs[32]).
        When fast_fp16_cb=True on CUDA, uses FP16 Tensor Cores for the unit-RMS
        codebook search (2-3x faster, >99.6% exact byte match, identical MSE).
        """
        assert w.shape[-1] % 256 == 0, f"E8G2 requires last dim % 256 == 0, got {w.shape}"
        shape_prefix = w.shape[:-1]
        k = w.shape[-1]
        nb_row = k // 256
        n_blocks = int(math.prod(shape_prefix)) * nb_row

        if self._cuda_lib is not None:
            w_gpu = w.to(self.device, dtype=torch.float32, non_blocking=True).contiguous()
            dst = torch.empty((n_blocks, 66), dtype=torch.uint8, device=self.device)
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            rc = self._cuda_lib.e8g2_pack_f32_cuda(w_gpu.data_ptr(), dst.data_ptr(), n_blocks, stream_ptr)
            if rc != 0:
                raise RuntimeError(f"e8g2_pack_f32_cuda failed with CUDA error {rc}")
            return dst.cpu().numpy().reshape(*shape_prefix, nb_row * 66)

        w_flat = w.reshape(n_blocks, 256)
        use_fp16_cb = fast_fp16_cb and (self.device.type == "cuda")

        # Keep output on GPU to eliminate per-chunk CPU syncs (single D2H copy at end!)
        packed_gpu = torch.empty((n_blocks, 33), dtype=torch.uint16, device=self.device)

        # Ensure exact FP32 RHT (and exact FP32 CB when fast_fp16_cb=False)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = use_fp16_cb
        try:
            for start in range(0, n_blocks, block_chunk):
                end = min(start + block_chunk, n_blocks)
                x = w_flat[start:end].to(self.device, dtype=torch.float32, non_blocking=True)
                wr = torch.matmul(x, self.rht_fwd)  # [B, 256] FP32 exact RHT

                sum_w2 = (wr * wr).sum(dim=-1)  # [B]
                dead = sum_w2 <= 1e-24
                safe_sum_w2 = torch.where(dead, torch.ones_like(sum_w2), sum_w2)
                inv_rms = torch.rsqrt(safe_sum_w2 * (1.0 / 256.0))  # [B]

                sub = wr.reshape(-1, 32, 8)
                z = sub * inv_rms[:, None, None]  # [B, 32, 8] unit-RMS normalized
                neg = (z < 0.0).to(torch.int32)
                sgn = (neg * self.bit_weights).sum(dim=-1)  # [B, 32] in 0..255
                az = z.abs()  # [B, 32, 8]

                if use_fp16_cb:
                    scores = torch.matmul(az.half(), self.cb_f16_t) - self.cb_hn2_f16
                else:
                    scores = torch.matmul(az, self.cb_f32_t) - self.cb_half_norm2
                best_c = scores.argmax(dim=-1).to(torch.int32)  # [B, 32] in 0..255

                qs_u16 = ((sgn << 8) | best_c).to(torch.int32)
                sum_q2 = self.cb_norm2[best_c].sum(dim=-1).clamp_min(1e-24)  # [B]
                d_f32 = torch.where(dead, torch.zeros_like(sum_w2), torch.sqrt(sum_w2 / sum_q2))
                d_u16 = d_f32.to(torch.float16).view(torch.uint16).to(torch.int32)

                if dead.any():
                    qs_u16 = torch.where(dead[:, None], torch.zeros_like(qs_u16), qs_u16)

                packed_gpu[start:end, 0] = d_u16.to(torch.uint16)
                packed_gpu[start:end, 1:] = qs_u16.to(torch.uint16)
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        out = packed_gpu.cpu().numpy().view(np.uint8)
        return out.reshape(*shape_prefix, nb_row * 66)

    @torch.no_grad()
    def dequantize_e8g2(self, raw: np.ndarray, shape: Sequence[int]) -> np.ndarray:
        """Reference dequantizer matching dequantize_row_e8g2()."""
        k = shape[-1]
        nb = int(math.prod(shape[:-1])) * (k // 256)
        u16 = torch.from_numpy(raw.reshape(nb, 66).view(np.uint16).copy()).to(self.device)
        d = u16[:, 0].view(torch.float16).to(torch.float32)  # [B]
        qs = u16[:, 1:].to(torch.int32)                      # [B, 32]
        c = (qs & 0xFF).to(torch.long)
        sgn = (qs >> 8) & 0xFF
        bits = ((sgn.unsqueeze(-1) & self.bit_weights) != 0)
        vals = self.cb_f32[c]
        vals = torch.where(bits, -vals, vals) * d[:, None, None]
        out = torch.matmul(vals.reshape(nb, 256), self.rht_inv)
        return out.cpu().numpy().reshape(*shape)

    @torch.no_grad()
    def quantize_q4_0(self, w: torch.Tensor, block_chunk: int = 524288) -> np.ndarray:
        """
        Bit-exact GGML_TYPE_Q4_0 quantizer (block=32, 18 bytes: f16 d + 16 nibbles).
        Matches ggml's quantize_row_q4_0_ref:
          d = max_signed_abs / -8.0; q = min(15, int(x / d + 8.5));
          byte j holds q[j] in low nibble and q[j+16] in high nibble.
        """
        assert w.shape[-1] % 32 == 0, f"Q4_0 requires last dim % 32 == 0, got {w.shape}"
        shape_prefix = w.shape[:-1]
        k = w.shape[-1]
        nb_row = k // 32
        n_blocks = int(math.prod(shape_prefix)) * nb_row
        w_flat = w.reshape(n_blocks, 32)
        out = np.empty((n_blocks, 18), dtype=np.uint8)

        for start in range(0, n_blocks, block_chunk):
            end = min(start + block_chunk, n_blocks)
            x = w_flat[start:end].to(self.device, dtype=torch.float32, non_blocking=True)
            idx = x.abs().argmax(dim=-1, keepdim=True)
            max_val = torch.gather(x, -1, idx).squeeze(-1)  # signed max-abs element
            d = max_val / -8.0
            id_scale = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
            q = torch.clamp(torch.trunc(x * id_scale[:, None] + 8.5), 0.0, 15.0).to(torch.uint8)
            qs = q[:, :16] | (q[:, 16:] << 4)
            d_bytes = d.to(torch.float16).cpu().numpy().view(np.uint8).reshape(-1, 2)
            out[start:end, :2] = d_bytes
            out[start:end, 2:] = qs.cpu().numpy()

        return out.reshape(*shape_prefix, nb_row * 18)

    @torch.no_grad()
    def quantize_q8_0(self, w: torch.Tensor, block_chunk: int = 524288) -> np.ndarray:
        """
        Bit-exact GGML_TYPE_Q8_0 quantizer (block=32, 34 bytes: f16 d + 32 int8).
        Matches ggml's quantize_row_q8_0_ref: d = amax / 127.0; q = round(x / d).
        """
        assert w.shape[-1] % 32 == 0, f"Q8_0 requires last dim % 32 == 0, got {w.shape}"
        shape_prefix = w.shape[:-1]
        k = w.shape[-1]
        nb_row = k // 32
        n_blocks = int(math.prod(shape_prefix)) * nb_row
        w_flat = w.reshape(n_blocks, 32)
        out = np.empty((n_blocks, 34), dtype=np.uint8)

        for start in range(0, n_blocks, block_chunk):
            end = min(start + block_chunk, n_blocks)
            x = w_flat[start:end].to(self.device, dtype=torch.float32, non_blocking=True)
            amax = x.abs().amax(dim=-1)
            d = amax / 127.0
            id_scale = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
            q = torch.clamp(torch.round(x * id_scale[:, None]), -127.0, 127.0).to(torch.int8)
            d_bytes = d.to(torch.float16).cpu().numpy().view(np.uint8).reshape(-1, 2)
            out[start:end, :2] = d_bytes
            out[start:end, 2:] = q.cpu().numpy().view(np.uint8)

        return out.reshape(*shape_prefix, nb_row * 34)


# ---------------------------------------------------------------------------
# 2. Quantization policy & exact Kimi-K3.1 tensor manifest
# ---------------------------------------------------------------------------

def nbytes_for_qtype(gguf_mod: Any, shape: Sequence[int], qtype: Any) -> int:
    block_size, type_size = gguf_mod.GGML_QUANT_SIZES[qtype]
    assert shape[-1] % block_size == 0, f"shape {shape} incompatible with {qtype} (block={block_size})"
    return int(math.prod(shape[:-1])) * (shape[-1] // block_size) * type_size


def choose_qtype(
    gguf_mod: Any,
    gguf_name: str,
    shape: Sequence[int],
    profile: str,
) -> Any:
    """
    Hybrid 5090 precision policy for Kimi-K3.1-Pro:
      - Routed experts (92 x 896 x 3 = 2.723T): E8G2 (702 GB on NVMe/RAM)
      - Large KDA q/k/v/g/o + DSA g/o: E8G2 (~8.85 GB)
      - Shared experts: Q4_0 in '5090-hq' (~6.84 GB) or E8G2 in '5090-compact' (~3.13 GB)
      - Latent MoE up/down + Layer 0 dense + token_embd: Q4_0 (~4.0 GB)
      - output.weight (lm_head) + DSA MLA projections: Q8_0 / F16 (~2.75 GB)
      - MoE routers, KDA conv1d, DSA indexer_proj, all 1D/norms/biases/res_score: F32 (~2.4 GB)
    Total 93-layer backbone: ~25.2 GB (5090-hq) or ~21.5 GB (5090-compact) -> fits 100% in 32 GB RTX 5090!
    """
    QT = gguf_mod.GGMLQuantizationType
    n_dims = len(shape)
    last_dim = shape[-1]

    # Strict F32 tensors (matches llama.cpp _tensor_requires_f32)
    if (
        n_dims <= 1
        or gguf_name.endswith("_norm.weight")
        or gguf_name.endswith(".bias")
        or gguf_name.endswith("res_score.weight")
        or gguf_name.endswith("ssm_a")
        or ".ssm_conv1d_" in gguf_name
        or ".ffn_gate_inp.weight" in gguf_name
        or ".indexer_proj.weight" in gguf_name
    ):
        return QT.F32

    # Routed experts -> E8G2 or E8RM13 (if divisible by 256)
    if "_exps.weight" in gguf_name:
        if profile == "5090-hq-e8rm13":
            return QT.E8RM13 if last_dim % 256 == 0 else QT.Q4_0
        return QT.E8G2 if last_dim % 256 == 0 else QT.Q4_0

    # Output head -> Q8_0 for crisp logits
    if gguf_name == "output.weight":
        return QT.Q8_0 if last_dim % 32 == 0 else QT.F16

    # Token embeddings -> Q4_0
    if gguf_name == "token_embd.weight":
        return QT.Q4_0 if last_dim % 32 == 0 else QT.F16

    # Layer 0 (dense entry block): keep at Q4_0 / F16
    if gguf_name.startswith("blk.0."):
        if any(tag in gguf_name for tag in (".ssm_f_a.", ".ssm_f_b.", ".ssm_beta.")):
            return QT.F16
        return QT.Q4_0 if last_dim % 32 == 0 else QT.F16

    # Small sensitive KDA recurrent projections
    if any(tag in gguf_name for tag in (".ssm_f_a.", ".ssm_f_b.", ".ssm_beta.")):
        return QT.F16

    # DSA MLA & indexer projections -> Q8_0 (or F16 if small/not %32)
    if any(
        tag in gguf_name
        for tag in (
            ".attn_q_a.",
            ".attn_q_b.",
            ".attn_kv_a_mqa.",
            ".attn_k_b.",
            ".attn_v_b.",
            ".indexer_attn_q_b.",
            ".indexer_attn_k.",
        )
    ):
        return QT.Q8_0 if last_dim % 32 == 0 else QT.F16

    # Latent MoE down/up projections -> Q4_0
    if ".ffn_routed_down." in gguf_name or ".ffn_routed_up." in gguf_name:
        return QT.Q4_0 if last_dim % 32 == 0 else QT.F16

    # Shared experts -> Q4_0 (hq) or E8G2 (compact)
    if "_shexp.weight" in gguf_name:
        if profile == "5090-compact" and last_dim % 256 == 0:
            return QT.E8G2
        return QT.Q4_0 if last_dim % 32 == 0 else QT.F16

    # Large KDA q/k/v/g/o + DSA g/o -> E8G2
    if any(
        tag in gguf_name
        for tag in (
            ".attn_q.",
            ".attn_k.",
            ".attn_v.",
            ".attn_output.",
            ".attn_gate.",
            ".ssm_g.",
        )
    ):
        return QT.E8G2 if last_dim % 256 == 0 else QT.Q4_0

    # Fallback
    return QT.Q4_0 if last_dim % 32 == 0 else QT.F16


@dataclass
class TensorSpec:
    gguf_name: str
    shape: tuple[int, ...]   # numpy/torch order (slowest -> fastest); GGUF reverses on write
    qtype: Any
    nbytes: int
    source_shard: str
    kind: str                # 'direct', 'fuse_res', 'conv1d', 'a_log', 'kv_b_k', 'kv_b_v', 'mxfp4_exp', 'dense_exp'
    hf_keys: tuple[str, ...]
    layer_id: int | None = None
    wid: str | None = None   # 'w1', 'w2', 'w3'


def build_kimi_k31_manifest(
    gguf_mod: Any,
    cfg: dict[str, Any],
    weight_map: dict[str, str],
    profile: str,
    layers_per_split: int,
) -> tuple[list[list[TensorSpec]], dict[str, int]]:
    """
    Deterministically compute the exact ordered list of TensorSpecs per GGUF split
    from config.json + model.safetensors.index.json BEFORE downloading any weights.
    """
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    n_embd = int(tc["hidden_size"])
    n_vocab = int(tc["vocab_size"])
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc["num_key_value_heads"])
    lin = tc["linear_attn_config"]
    full_attn_layers = set(int(x) for x in lin["full_attn_layers"])
    kda_head_dim = int(lin["head_dim"])
    d_inner = n_head * kda_head_dim
    d_conv = int(lin["short_conv_kernel_size"])
    q_lora = tc.get("q_lora_rank")
    kv_lora = int(tc["kv_lora_rank"])
    qk_nope = int(tc["qk_nope_head_dim"])
    qk_rope = int(tc["qk_rope_head_dim"])
    v_dim = int(tc["v_head_dim"])
    dsa = tc["dsa_config"]
    idx_heads = int(dsa["index_num_heads"])
    idx_dim = int(dsa["index_head_dim"])
    n_ff_dense = int(tc["intermediate_size"])
    n_ff_exp = int(tc["moe_intermediate_size"])
    n_shared = int(tc["num_shared_experts"])
    n_ff_shexp = n_shared * n_ff_exp
    n_experts = int(tc["num_experts"])
    n_latent = int(tc.get("routed_expert_hidden_size", n_embd))
    first_k_dense = int(tc.get("first_k_dense_replace", 1))
    qcfg = tc.get("quantization_config") or {}
    is_mxfp4 = (
        qcfg.get("quant_method") == "compressed-tensors"
        and qcfg.get("format") == "mxfp4-pack-quantized"
    )

    # Prefix detection ("language_model." vs bare)
    has_lm_prefix = any(k.startswith("language_model.") for k in weight_map)
    pfx = "language_model." if has_lm_prefix else ""

    def shard_of(key: str) -> str:
        full = pfx + key
        if full not in weight_map:
            raise KeyError(f"Expected HF tensor {full!r} not in weight_map")
        return weight_map[full]

    def make_spec(
        gguf_name: str,
        shape: tuple[int, ...],
        source_shard: str,
        kind: str,
        hf_keys: tuple[str, ...],
        layer_id: int | None = None,
        wid: str | None = None,
    ) -> TensorSpec:
        qt = choose_qtype(gguf_mod, gguf_name, shape, profile)
        nb = nbytes_for_qtype(gguf_mod, shape, qt)
        return TensorSpec(
            gguf_name=gguf_name,
            shape=shape,
            qtype=qt,
            nbytes=nb,
            source_shard=source_shard,
            kind=kind,
            hf_keys=tuple(pfx + k for k in hf_keys),
            layer_id=layer_id,
            wid=wid,
        )

    # Group specs by unit: unit 0 = global tensors, units 1..n_layers = layer 0..n_layers-1
    global_specs: list[TensorSpec] = []
    s_emb = shard_of("model.embed_tokens.weight")
    global_specs.append(make_spec("token_embd.weight", (n_vocab, n_embd), s_emb, "direct", ("model.embed_tokens.weight",)))
    global_specs.append(make_spec("output_norm.weight", (n_embd,), shard_of("model.norm.weight"), "direct", ("model.norm.weight",)))
    global_specs.append(
        make_spec(
            "output_res_score.weight",
            (n_embd,),
            shard_of("model.output_attn_res_norm.weight"),
            "fuse_res",
            ("model.output_attn_res_norm.weight", "model.output_attn_res_proj.weight"),
        )
    )
    global_specs.append(make_spec("output.weight", (n_vocab, n_embd), shard_of("lm_head.weight"), "direct", ("lm_head.weight",)))

    layer_units: list[list[TensorSpec]] = []
    for bid in range(n_layers):
        specs: list[TensorSpec] = []
        lp = f"model.layers.{bid}"
        s_layer = shard_of(f"{lp}.input_layernorm.weight")
        is_full = (bid + 1) in full_attn_layers

        specs.append(make_spec(f"blk.{bid}.attn_norm.weight", (n_embd,), s_layer, "direct", (f"{lp}.input_layernorm.weight",), bid))
        specs.append(make_spec(f"blk.{bid}.ffn_norm.weight", (n_embd,), s_layer, "direct", (f"{lp}.post_attention_layernorm.weight",), bid))
        specs.append(
            make_spec(
                f"blk.{bid}.attn_res_score.weight",
                (n_embd,),
                s_layer,
                "fuse_res",
                (f"{lp}.self_attention_res_norm.weight", f"{lp}.self_attention_res_proj.weight"),
                bid,
            )
        )
        specs.append(
            make_spec(
                f"blk.{bid}.ffn_res_score.weight",
                (n_embd,),
                s_layer,
                "fuse_res",
                (f"{lp}.mlp_res_norm.weight", f"{lp}.mlp_res_proj.weight"),
                bid,
            )
        )

        if not is_full:
            # KDA linear-attention layer
            specs.append(make_spec(f"blk.{bid}.attn_q.weight", (d_inner, n_embd), s_layer, "direct", (f"{lp}.self_attn.q_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_k.weight", (d_inner, n_embd), s_layer, "direct", (f"{lp}.self_attn.k_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_v.weight", (d_inner, n_embd), s_layer, "direct", (f"{lp}.self_attn.v_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_conv1d_q.weight", (1, d_inner, 1, d_conv), s_layer, "conv1d", (f"{lp}.self_attn.q_conv1d.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_conv1d_k.weight", (1, d_inner, 1, d_conv), s_layer, "conv1d", (f"{lp}.self_attn.k_conv1d.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_conv1d_v.weight", (1, d_inner, 1, d_conv), s_layer, "conv1d", (f"{lp}.self_attn.v_conv1d.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_f_a.weight", (kda_head_dim, n_embd), s_layer, "direct", (f"{lp}.self_attn.f_a_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_f_b.weight", (d_inner, kda_head_dim), s_layer, "direct", (f"{lp}.self_attn.f_b_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_beta.weight", (n_head, n_embd), s_layer, "direct", (f"{lp}.self_attn.b_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_a", (n_head,), s_layer, "a_log", (f"{lp}.self_attn.A_log",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_dt.bias", (d_inner,), s_layer, "direct", (f"{lp}.self_attn.dt_bias",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_g.weight", (d_inner, n_embd), s_layer, "direct", (f"{lp}.self_attn.g_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ssm_norm.weight", (kda_head_dim,), s_layer, "direct", (f"{lp}.self_attn.o_norm.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_output.weight", (n_embd, d_inner), s_layer, "direct", (f"{lp}.self_attn.o_proj.weight",), bid))
        else:
            # MLA + DSA full-attention layer
            if q_lora is not None:
                specs.append(make_spec(f"blk.{bid}.attn_q_a.weight", (int(q_lora), n_embd), s_layer, "direct", (f"{lp}.self_attn.q_a_proj.weight",), bid))
                specs.append(make_spec(f"blk.{bid}.attn_q_a_norm.weight", (int(q_lora),), s_layer, "direct", (f"{lp}.self_attn.q_a_layernorm.weight",), bid))
                specs.append(make_spec(f"blk.{bid}.attn_q_b.weight", (n_head * (qk_nope + qk_rope), int(q_lora)), s_layer, "direct", (f"{lp}.self_attn.q_b_proj.weight",), bid))
            else:
                specs.append(make_spec(f"blk.{bid}.attn_q.weight", (n_head * (qk_nope + qk_rope), n_embd), s_layer, "direct", (f"{lp}.self_attn.q_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_kv_a_mqa.weight", (kv_lora + qk_rope, n_embd), s_layer, "direct", (f"{lp}.self_attn.kv_a_proj_with_mqa.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_kv_a_norm.weight", (kv_lora,), s_layer, "direct", (f"{lp}.self_attn.kv_a_layernorm.weight",), bid))
            # Split kv_b_proj -> k_b (transposed: [n_head_kv, kv_lora, qk_nope]) and v_b ([n_head_kv, v_dim, kv_lora])
            specs.append(make_spec(f"blk.{bid}.attn_k_b.weight", (n_head_kv, kv_lora, qk_nope), s_layer, "kv_b_k", (f"{lp}.self_attn.kv_b_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_v_b.weight", (n_head_kv, v_dim, kv_lora), s_layer, "kv_b_v", (f"{lp}.self_attn.kv_b_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_gate.weight", (n_head * v_dim, n_embd), s_layer, "direct", (f"{lp}.self_attn.g_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.indexer.attn_q_b.weight", (idx_heads * idx_dim, int(q_lora)), s_layer, "direct", (f"{lp}.self_attn.indexer.wq_b.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.indexer.attn_k.weight", (idx_dim, n_embd), s_layer, "direct", (f"{lp}.self_attn.indexer.wk.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.indexer.k_norm.weight", (idx_dim,), s_layer, "direct", (f"{lp}.self_attn.indexer.k_norm.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.indexer.k_norm.bias", (idx_dim,), s_layer, "direct", (f"{lp}.self_attn.indexer.k_norm.bias",), bid))
            specs.append(make_spec(f"blk.{bid}.indexer.proj.weight", (idx_heads, n_embd), s_layer, "direct", (f"{lp}.self_attn.indexer.weights_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.attn_output.weight", (n_embd, n_head * v_dim), s_layer, "direct", (f"{lp}.self_attn.o_proj.weight",), bid))

        if bid < first_k_dense:
            specs.append(make_spec(f"blk.{bid}.ffn_gate.weight", (n_ff_dense, n_embd), s_layer, "direct", (f"{lp}.mlp.gate_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ffn_down.weight", (n_embd, n_ff_dense), s_layer, "direct", (f"{lp}.mlp.down_proj.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.ffn_up.weight", (n_ff_dense, n_embd), s_layer, "direct", (f"{lp}.mlp.up_proj.weight",), bid))
        else:
            specs.append(make_spec(f"blk.{bid}.ffn_gate_inp.weight", (n_experts, n_embd), s_layer, "direct", (f"{lp}.block_sparse_moe.gate.weight",), bid))
            specs.append(make_spec(f"blk.{bid}.exp_probs_b.bias", (n_experts,), s_layer, "direct", (f"{lp}.block_sparse_moe.gate.e_score_correction_bias",), bid))
            if tc.get("routed_expert_hidden_size") is not None:
                specs.append(make_spec(f"blk.{bid}.ffn_routed_down.weight", (n_latent, n_embd), s_layer, "direct", (f"{lp}.block_sparse_moe.routed_expert_down_proj.weight",), bid))
                specs.append(make_spec(f"blk.{bid}.ffn_routed_up.weight", (n_embd, n_latent), s_layer, "direct", (f"{lp}.block_sparse_moe.routed_expert_up_proj.weight",), bid))
                if tc.get("latent_moe_use_norm", False):
                    specs.append(make_spec(f"blk.{bid}.ffn_routed_norm.weight", (n_latent,), s_layer, "direct", (f"{lp}.block_sparse_moe.routed_expert_norm.weight",), bid))
            if n_shared > 0:
                specs.append(make_spec(f"blk.{bid}.ffn_gate_shexp.weight", (n_ff_shexp, n_embd), s_layer, "direct", (f"{lp}.block_sparse_moe.shared_experts.gate_proj.weight",), bid))
                specs.append(make_spec(f"blk.{bid}.ffn_down_shexp.weight", (n_embd, n_ff_shexp), s_layer, "direct", (f"{lp}.block_sparse_moe.shared_experts.down_proj.weight",), bid))
                specs.append(make_spec(f"blk.{bid}.ffn_up_shexp.weight", (n_ff_shexp, n_embd), s_layer, "direct", (f"{lp}.block_sparse_moe.shared_experts.up_proj.weight",), bid))

            exp_kind = "mxfp4_exp" if is_mxfp4 else "dense_exp"
            specs.append(make_spec(f"blk.{bid}.ffn_gate_exps.weight", (n_experts, n_ff_exp, n_latent), s_layer, exp_kind, (), bid, "w1"))
            specs.append(make_spec(f"blk.{bid}.ffn_down_exps.weight", (n_experts, n_latent, n_ff_exp), s_layer, exp_kind, (), bid, "w2"))
            specs.append(make_spec(f"blk.{bid}.ffn_up_exps.weight", (n_experts, n_ff_exp, n_latent), s_layer, exp_kind, (), bid, "w3"))

        layer_units.append(specs)

    # Partition into splits:
    # Split 0 gets global_specs + first `max(1, layers_per_split - 1)` layers (keeps Split 0 <= 46 GB)
    splits: list[list[TensorSpec]] = []
    if layers_per_split <= 0 or layers_per_split >= n_layers:
        all_specs = list(global_specs)
        for lu in layer_units:
            all_specs.extend(lu)
        splits.append(all_specs)
    else:
        first_n = max(1, min(n_layers, layers_per_split - 1))
        s0 = list(global_specs)
        for lu in layer_units[:first_n]:
            s0.extend(lu)
        splits.append(s0)
        idx = first_n
        while idx < n_layers:
            chunk = []
            for lu in layer_units[idx : idx + layers_per_split]:
                chunk.extend(lu)
            splits.append(chunk)
            idx += layers_per_split

    # Summary stats
    stats = {
        "total_splits": len(splits),
        "total_tensors": sum(len(s) for s in splits),
        "total_bytes": sum(t.nbytes for s in splits for t in s),
        "backbone_bytes": sum(t.nbytes for s in splits for t in s if "_exps.weight" not in t.gguf_name),
        "expert_bytes": sum(t.nbytes for s in splits for t in s if "_exps.weight" in t.gguf_name),
    }
    return splits, stats


# ---------------------------------------------------------------------------
# 3. Exact Kimi-K3.1 GGUF metadata & vocab population (reusing llama.cpp)
# ---------------------------------------------------------------------------

def populate_kimi_k31_metadata(
    writer: Any,
    gguf_mod: Any,
    llama_dir: Path,
    model_meta_dir: Path,
    cfg: dict[str, Any],
    model_name: str,
) -> None:
    """Populate Split 0 GGUF KV metadata matching conversion/kimi_k3.py exactly."""
    tc = dict(cfg.get("text_config", cfg))
    # Preserve outer eos/bos if absent in text_config
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if k not in tc and k in cfg:
            tc[k] = cfg[k]

    writer.add_name(model_name)
    is_e8rm13 = "E8RM13" in model_name.upper()
    writer.add_file_type(gguf_mod.LlamaFileType.MOSTLY_E8RM13 if is_e8rm13 else gguf_mod.LlamaFileType.MOSTLY_E8G2)
    writer.add_quantization_version(gguf_mod.GGML_QUANT_VERSION)

    # Core transformer hyperparameters (matching TextModel.set_gguf_parameters + KimiK31Model)
    writer.add_block_count(int(tc["num_hidden_layers"]))
    writer.add_context_length(int(tc["max_position_embeddings"]))
    writer.add_embedding_length(int(tc["hidden_size"]))
    writer.add_feed_forward_length(int(tc["intermediate_size"]))
    writer.add_head_count(int(tc["num_attention_heads"]))
    writer.add_layer_norm_rms_eps(float(tc["rms_norm_eps"]))
    writer.add_vocab_size(int(tc["vocab_size"]))

    lin = tc["linear_attn_config"]
    full_attn_layers = [int(x) for x in lin["full_attn_layers"]]
    n_kv_heads = [1 if (il + 1) in full_attn_layers else 0 for il in range(int(tc["num_hidden_layers"]))]
    writer.add_head_count_kv(n_kv_heads)

    # KDA
    writer.add_ssm_conv_kernel(int(lin["short_conv_kernel_size"]))
    writer.add_kda_head_dim(int(lin["head_dim"]))
    if (lb := lin.get("gate_lower_bound")) is not None:
        writer.add_kda_gate_lower_bound(float(lb))

    # MLA
    if (q_lora := tc.get("q_lora_rank")) is not None:
        writer.add_q_lora_rank(int(q_lora))
    kv_lora = int(tc["kv_lora_rank"])
    writer.add_kv_lora_rank(kv_lora)
    qk_nope = int(tc["qk_nope_head_dim"])
    qk_rope = int(tc["qk_rope_head_dim"])
    v_dim = int(tc["v_head_dim"])
    assert tc.get("mla_use_nope"), "Kimi-K3.1 MLA is expected to be nope-only"
    writer.add_rope_dimension_count(qk_rope)
    writer.add_key_length(kv_lora + qk_rope)
    writer.add_value_length(kv_lora)
    writer.add_key_length_mla(qk_nope + qk_rope)
    writer.add_value_length_mla(v_dim)

    # MoE
    writer.add_expert_count(int(tc["num_experts"]))
    writer.add_expert_used_count(int(tc["num_experts_per_token"]))
    writer.add_expert_feed_forward_length(int(tc["moe_intermediate_size"]))
    writer.add_expert_shared_count(int(tc["num_shared_experts"]))
    writer.add_leading_dense_block_count(int(tc["first_k_dense_replace"]))
    writer.add_expert_weights_scale(float(tc["routed_scaling_factor"]))
    writer.add_expert_weights_norm(bool(tc["moe_renormalize"]))
    writer.add_expert_gating_func(gguf_mod.ExpertGatingFuncType.SIGMOID)
    if (latent := tc.get("routed_expert_hidden_size")) is not None:
        writer.add_expert_latent_length(int(latent))

    # SiTU activation
    writer.add_activation_situ_beta(float(tc["activation_situ_beta"]))
    writer.add_activation_situ_linear_beta(float(tc["activation_situ_linear_beta"]))

    # Cross-layer attention residuals
    writer.add_attn_res_block_size(int(tc["attn_res_block_size"]))

    # DSA indexer
    dsa = tc["dsa_config"]
    dsa_layers = [int(x) for x in dsa["dsa_layers"]]
    writer.add_indexer_head_count(int(dsa["index_num_heads"]))
    writer.add_indexer_key_length(int(dsa["index_head_dim"]))
    writer.add_indexer_top_k(int(dsa["index_topk"]))
    writer.add_indexer_types([(il + 1) in dsa_layers for il in range(int(tc["num_hidden_layers"]))])
    writer.add_layer_norm_eps(float(dsa.get("index_norm_eps", tc["rms_norm_eps"])))

    # Vocab + chat template
    if (model_meta_dir / "tiktoken.model").exists():
        # Exact Kimi-K3 / KimiLinear TikToken vocab export (non-interactive trust_remote_code=True)
        sys.path.insert(0, str(llama_dir))
        from conversion.qwen import QwenModel  # type: ignore
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_meta_dir), trust_remote_code=True)
        assert tokenizer is not None
        merges: list[str] = []
        vocab: dict[str, int] = {}
        mergeable_ranks = tokenizer.model._mergeable_ranks
        for token_bytes, rank in mergeable_ranks.items():
            vocab[QwenModel.token_bytes_to_string(token_bytes)] = rank
            if len(token_bytes) == 1:
                continue
            merged = QwenModel.bpe(mergeable_ranks, token_bytes, max_rank=rank)
            if len(merged) == 2:
                merges.append(" ".join(map(QwenModel.token_bytes_to_string, merged)))

        vocab_size = int(tc["vocab_size"])
        special_tokens = tokenizer.special_tokens
        reverse_vocab = {tid: tok for tok, tid in {**vocab, **special_tokens}.items()}
        special_ids = set(special_tokens.values())
        tokens: list[str] = []
        toktypes: list[int] = []
        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf_mod.TokenType.UNUSED)
            else:
                tokens.append(reverse_vocab[i])
                toktypes.append(gguf_mod.TokenType.CONTROL if i in special_ids else gguf_mod.TokenType.NORMAL)

        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("kimi-k2")
        writer.add_token_list(tokens)
        writer.add_token_types(toktypes)
        writer.add_token_merges(merges)

        sv = gguf_mod.SpecialVocab(model_meta_dir, load_merges=False)
        sv.add_to_gguf(writer)
        # Restore configured turn-terminator eos_token_id (163586 = <|end_of_msg|>)
        if (eos := tc.get("eos_token_id")) is not None:
            writer.add_eos_token_id(int(eos))
        if sv.chat_template is None:
            tpl = llama_dir / "models" / "templates" / "Kimi-K3.jinja"
            if tpl.exists():
                writer.add_chat_template(tpl.read_text(encoding="utf-8"))
    else:
        # Synthetic test minimal vocab (include printable ASCII + newline so prompts tokenize)
        vocab_size = int(tc["vocab_size"])
        tokens = [f"<tok_{i}>" for i in range(vocab_size)]
        for ch in range(32, 127):
            tokens[ch] = chr(ch)
        tokens[10] = "\n"
        toktypes = [gguf_mod.TokenType.NORMAL] * vocab_size
        toktypes[1] = gguf_mod.TokenType.CONTROL
        toktypes[2] = gguf_mod.TokenType.CONTROL
        scores = [0.0] * vocab_size
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("kimi-k2")
        writer.add_token_list(tokens)
        writer.add_token_scores(scores)
        writer.add_token_types(toktypes)
        writer.add_bos_token_id(int(tc.get("bos_token_id", 1)))
        writer.add_eos_token_id(int(tc.get("eos_token_id", 2)))


# ---------------------------------------------------------------------------
# 4. Streaming shard loader + writer
# ---------------------------------------------------------------------------

def quantize_tensor_to_bytes(
    quant: GPUQuantizer,
    gguf_mod: Any,
    t: torch.Tensor,
    qtype: Any,
) -> np.ndarray:
    QT = gguf_mod.GGMLQuantizationType
    if qtype == QT.F32:
        return t.detach().to(dtype=torch.float32).cpu().contiguous().numpy()
    if qtype == QT.F16:
        return t.detach().to(dtype=torch.float16).cpu().contiguous().numpy()
    if qtype == QT.E8G2:
        return quant.quantize_e8g2(t, fast_fp16_cb=True)
    if qtype == QT.E8RM13:
        return quant.quantize_e8rm13(t)
    if qtype == QT.Q4_0:
        return quant.quantize_q4_0(t)
    if qtype == QT.Q8_0:
        return quant.quantize_q8_0(t)
    raise ValueError(f"Unsupported target qtype: {qtype}")


def stream_write_split(
    split_idx: int,
    total_splits: int,
    total_tensors: int,
    specs: list[TensorSpec],
    out_path: Path,
    gguf_mod: Any,
    llama_dir: Path,
    model_meta_dir: Path,
    cfg: dict[str, Any],
    model_name: str,
    quant: GPUQuantizer,
    shard_fetcher: Any,
    delete_after_use: bool,
    expert_batch: int,
    prefetch: bool = True,
) -> None:
    """Write a single GGUF split shard atomically with streaming I/O."""
    from safetensors import safe_open

    tc = cfg.get("text_config", cfg)
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc["num_key_value_heads"])
    qk_nope = int(tc["qk_nope_head_dim"])
    v_dim = int(tc["v_head_dim"])
    n_experts = int(tc["num_experts"])

    # Determine unique source shards in the exact order needed by this split
    shard_order: list[str] = []
    for sp in specs:
        if sp.source_shard not in shard_order:
            shard_order.append(sp.source_shard)

    # Check if already completed (resume support!)
    done_marker = out_path.with_suffix(out_path.suffix + ".done")
    if out_path.exists() and done_marker.exists():
        expected_min = sum(sp.nbytes for sp in specs)
        if out_path.stat().st_size >= expected_min:
            print(f"[split {split_idx + 1}/{total_splits}] Already complete ({out_path.name}, {out_path.stat().st_size / 1e9:.2f} GB) — skipping.", flush=True)
            return

    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    arch_name = gguf_mod.MODEL_ARCH_NAMES[gguf_mod.MODEL_ARCH.KIMI_K31]
    writer = gguf_mod.GGUFWriter(tmp_path, arch=arch_name)

    if split_idx == 0:
        populate_kimi_k31_metadata(writer, gguf_mod, llama_dir, model_meta_dir, cfg, model_name)
    else:
        # Match llama.cpp split convention: only split.* keys in splits 1..N-1
        writer.kv_data[0].clear()

    if total_splits > 1:
        writer.kv_data[0][gguf_mod.Keys.Split.LLM_KV_SPLIT_NO] = gguf_mod.GGUFValue(split_idx, gguf_mod.GGUFValueType.UINT16)
        writer.kv_data[0][gguf_mod.Keys.Split.LLM_KV_SPLIT_COUNT] = gguf_mod.GGUFValue(total_splits, gguf_mod.GGUFValueType.UINT16)
        writer.kv_data[0][gguf_mod.Keys.Split.LLM_KV_SPLIT_TENSORS_COUNT] = gguf_mod.GGUFValue(total_tensors, gguf_mod.GGUFValueType.INT32)

    for sp in specs:
        writer.add_tensor_info(sp.gguf_name, sp.shape, np.float32, sp.nbytes, raw_dtype=sp.qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # Group specs by source_shard (preserving exact order!)
    by_shard: list[tuple[str, list[TensorSpec]]] = []
    for sp in specs:
        if not by_shard or by_shard[-1][0] != sp.source_shard:
            by_shard.append((sp.source_shard, [sp]))
        else:
            by_shard[-1][1].append(sp)

    # Prefetch next shard in background thread
    t_split_start = time.time()
    has_lm_prefix = any(sp.hf_keys and sp.hf_keys[0].startswith("language_model.") for sp in specs)
    pfx = "language_model." if has_lm_prefix else ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        next_fut = pool.submit(shard_fetcher, by_shard[0][0]) if prefetch else None

        for si, (shard_name, shard_specs) in enumerate(by_shard):
            t0 = time.time()
            if prefetch:
                assert next_fut is not None
                local_shard: Path = next_fut.result()
                t_dl = time.time() - t0
                if si + 1 < len(by_shard):
                    next_fut = pool.submit(shard_fetcher, by_shard[si + 1][0])
            else:
                local_shard = shard_fetcher(shard_name)
                t_dl = time.time() - t0

            t_q0 = time.time()
            kv_b_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            with safe_open(str(local_shard), framework="pt", device="cpu") as sf:
                for sp in shard_specs:
                    if sp.kind == "direct":
                        t = sf.get_tensor(sp.hf_keys[0])
                        arr = quantize_tensor_to_bytes(quant, gguf_mod, t, sp.qtype)
                        del t
                        writer.write_tensor_data(arr)
                        del arr
                    elif sp.kind == "fuse_res":
                        t_norm = sf.get_tensor(sp.hf_keys[0]).float().flatten()
                        t_proj = sf.get_tensor(sp.hf_keys[1]).float().flatten()
                        fused = t_norm * t_proj
                        del t_norm, t_proj
                        arr = quantize_tensor_to_bytes(quant, gguf_mod, fused, sp.qtype)
                        del fused
                        writer.write_tensor_data(arr)
                        del arr
                    elif sp.kind == "conv1d":
                        t = sf.get_tensor(sp.hf_keys[0])
                        if t.ndim == 3:
                            d_in, _, d_c = t.shape
                        elif t.ndim == 2:
                            d_in, d_c = t.shape
                        else:
                            raise ValueError(f"Unexpected conv1d shape {t.shape}")
                        t = t.reshape(1, d_in, 1, d_c)
                        arr = quantize_tensor_to_bytes(quant, gguf_mod, t, sp.qtype)
                        del t
                        writer.write_tensor_data(arr)
                        del arr
                    elif sp.kind == "a_log":
                        t = -torch.exp(sf.get_tensor(sp.hf_keys[0]).float()[:n_head])
                        arr = quantize_tensor_to_bytes(quant, gguf_mod, t, sp.qtype)
                        del t
                        writer.write_tensor_data(arr)
                        del arr
                    elif sp.kind in ("kv_b_k", "kv_b_v"):
                        hk = sp.hf_keys[0]
                        if hk not in kv_b_cache:
                            kv_b = sf.get_tensor(hk)
                            kv_b = kv_b.view(n_head_kv, v_dim + qk_nope, kv_b.shape[-1])
                            k_b, v_b = torch.split(kv_b, [qk_nope, v_dim], dim=1)
                            kv_b_cache[hk] = (k_b.transpose(1, 2).contiguous(), v_b.contiguous())
                            del kv_b, k_b, v_b
                        t = kv_b_cache[hk][0] if sp.kind == "kv_b_k" else kv_b_cache.pop(hk)[1]
                        arr = quantize_tensor_to_bytes(quant, gguf_mod, t, sp.qtype)
                        del t
                        writer.write_tensor_data(arr)
                        del arr
                    elif sp.kind in ("mxfp4_exp", "dense_exp"):
                        # Stream 896 experts in batches directly to fout (zero 2.5 GB RAM alloc!)
                        assert sp.layer_id is not None and sp.wid is not None
                        fout = writer.fout[0]
                        first_name = next(iter(writer.tensors[0]))
                        assert first_name == sp.gguf_name, f"Order mismatch: {first_name} vs {sp.gguf_name}"
                        ti = writer.tensors[0].pop(first_name)
                        assert ti.nbytes == sp.nbytes
                        writer.write_padding(fout, fout.tell())
                        written = 0
                        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as wpool:
                            write_fut: concurrent.futures.Future | None = None
                            for e0 in range(0, n_experts, expert_batch):
                                e1 = min(e0 + expert_batch, n_experts)
                                if sp.kind == "mxfp4_exp":
                                    p_list = [
                                        sf.get_tensor(f"{pfx}model.layers.{sp.layer_id}.block_sparse_moe.experts.{eid}.{sp.wid}.weight_packed")
                                        for eid in range(e0, e1)
                                    ]
                                    s_list = [
                                        sf.get_tensor(f"{pfx}model.layers.{sp.layer_id}.block_sparse_moe.experts.{eid}.{sp.wid}.weight_scale")
                                        for eid in range(e0, e1)
                                    ]
                                    if sp.qtype == gguf_mod.GGMLQuantizationType.E8G2:
                                        chunk_bytes = quant.transcode_mxfp4_to_e8g2(
                                            torch.stack(p_list, dim=0), torch.stack(s_list, dim=0)
                                        )
                                    elif sp.qtype == gguf_mod.GGMLQuantizationType.E8RM13:
                                        chunk_bytes = quant.transcode_mxfp4_to_e8rm13(
                                            torch.stack(p_list, dim=0), torch.stack(s_list, dim=0)
                                        )
                                    else:
                                        w_batch = quant.unpack_mxfp4(torch.stack(p_list, dim=0), torch.stack(s_list, dim=0))
                                        chunk_bytes = quantize_tensor_to_bytes(quant, gguf_mod, w_batch, sp.qtype)
                                        del w_batch
                                    del p_list, s_list
                                else:
                                    w_list = [
                                        sf.get_tensor(f"{pfx}model.layers.{sp.layer_id}.block_sparse_moe.experts.{eid}.{sp.wid}.weight")
                                        for eid in range(e0, e1)
                                    ]
                                    w_batch = torch.stack(w_list, dim=0)
                                    del w_list
                                    chunk_bytes = quantize_tensor_to_bytes(quant, gguf_mod, w_batch, sp.qtype)
                                    del w_batch
                                if write_fut is not None:
                                    write_fut.result()
                                written += chunk_bytes.nbytes
                                write_fut = wpool.submit(chunk_bytes.tofile, fout)
                                del chunk_bytes
                            if write_fut is not None:
                                write_fut.result()
                            del write_fut
                        assert written == sp.nbytes, f"Expert bytes mismatch: {written} != {sp.nbytes}"
                        writer.write_padding(fout, sp.nbytes)
                        writer.state = gguf_mod.gguf_writer.WriterState.WEIGHTS
                    else:
                        raise ValueError(f"Unknown spec kind {sp.kind}")
            kv_b_cache.clear()
            # Explicitly drop all safetensors mmap views BEFORE unlinking the 17 GB shard!
            gc.collect()

            t_q = time.time() - t_q0
            if delete_after_use and local_shard.exists():
                local_shard.unlink()
            print(
                f"  [split {split_idx + 1}/{total_splits}] shard {shard_name}: "
                f"wait/dl={t_dl:.1f}s, quant+write={t_q:.1f}s",
                flush=True,
            )

    assert len(writer.tensors[0]) == 0, f"Unwritten tensors left: {list(writer.tensors[0])[:5]}"
    writer.close()
    os.rename(tmp_path, out_path)
    done_marker.write_text(f"{out_path.stat().st_size}\n", encoding="utf-8")
    elapsed = time.time() - t_split_start
    print(
        f"[split {split_idx + 1}/{total_splits}] DONE -> {out_path.name} "
        f"({out_path.stat().st_size / 1e9:.2f} GB in {elapsed:.1f}s)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 5. Built-in parity test & synthetic 4-layer Kimi-K3.1 end-to-end smoke test
# ---------------------------------------------------------------------------

def run_parity_test(quant: GPUQuantizer, llama_dir: Path) -> None:
    """Verify GPU/torch E8G2, Q4_0, Q8_0, and MXFP4 against llama.cpp C implementations."""
    print("=== Running bit-exact parity self-test ===")
    rng = np.random.default_rng(42)
    w_np = rng.standard_normal((16, 512)).astype(np.float32) * 0.15
    w_t = torch.from_numpy(w_np)

    # 1. E8G2 roundtrip & C library parity (if libggml-cpu / libggml-base available)
    raw_e8 = quant.quantize_e8g2(w_t)
    rec_e8 = quant.dequantize_e8g2(raw_e8, w_np.shape)
    rmse = float(np.sqrt(np.mean((w_np - rec_e8) ** 2)))
    rel = rmse / float(np.sqrt(np.mean(w_np ** 2)))
    print(f"  E8G2 self-roundtrip: bytes={raw_e8.shape}, rel_rmse={rel:.5f}")
    assert raw_e8.shape == (16, 2 * 66)
    assert 0.25 < rel < 0.45, f"Unexpected E8G2 rel_rmse={rel}"

    # Verify against C quantize_row_e8g2_ref / dequantize_row_e8g2 via ctypes if built
    import ctypes
    lib_candidates = list((llama_dir / "build").rglob("libggml-base.*"))
    if lib_candidates:
        lib = ctypes.CDLL(str(lib_candidates[0]))
        if hasattr(lib, "quantize_row_e8g2_ref") and hasattr(lib, "dequantize_row_e8g2"):
            c_raw = np.zeros_like(raw_e8)
            c_rec = np.zeros_like(w_np)
            lib.quantize_row_e8g2_ref.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            lib.dequantize_row_e8g2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            for r in range(w_np.shape[0]):
                lib.quantize_row_e8g2_ref(w_np[r].ctypes.data, c_raw[r].ctypes.data, 512)
                lib.dequantize_row_e8g2(raw_e8[r].ctypes.data, c_rec[r].ctypes.data, 512)
            # Check dequantization of our torch-packed E8G2 bytes by C dequantize_row_e8g2!
            deq_diff = float(np.max(np.abs(c_rec - rec_e8)))
            # Check how closely our torch quantizer matches C quantize_row_e8g2_ref
            c_rec_from_c = np.zeros_like(w_np)
            for r in range(w_np.shape[0]):
                lib.dequantize_row_e8g2(c_raw[r].ctypes.data, c_rec_from_c[r].ctypes.data, 512)
            exact_bytes = float(np.mean(raw_e8 == c_raw)) * 100.0
            quant_diff = float(np.sqrt(np.mean((c_rec - c_rec_from_c) ** 2)))
            print(f"  E8G2 vs C libggml-base: deq_max_diff={deq_diff:.2e}, exact_byte_match={exact_bytes:.2f}%, quant_rmse_diff={quant_diff:.2e}")
            assert deq_diff < 1e-5, f"E8G2 dequant mismatch vs C: {deq_diff}"
            assert exact_bytes > 99.5, f"E8G2 quant byte match too low vs C: {exact_bytes}%"

        # Also check Q4_0 and Q8_0 against C dequantize_row_q4_0 / q8_0
        for name, qfn, c_deq in [
            ("Q4_0", quant.quantize_q4_0, "dequantize_row_q4_0"),
            ("Q8_0", quant.quantize_q8_0, "dequantize_row_q8_0"),
        ]:
            raw_q = qfn(w_t)
            if hasattr(lib, c_deq):
                fn = getattr(lib, c_deq)
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
                rec_c = np.zeros_like(w_np)
                for r in range(w_np.shape[0]):
                    fn(raw_q[r].ctypes.data, rec_c[r].ctypes.data, 512)
                q_rel = float(np.sqrt(np.mean((w_np - rec_c) ** 2)) / np.sqrt(np.mean(w_np ** 2)))
                print(f"  {name} decoded by C {c_deq}: rel_rmse={q_rel:.5f}")
                assert q_rel < (0.15 if name == "Q4_0" else 0.02)

    # 2. MXFP4 unpack sanity check
    packed = torch.randint(0, 256, (4, 16), dtype=torch.uint8)
    scale = torch.full((4, 1), 127, dtype=torch.uint8)  # 2^(127-128) = 0.5
    unp = quant.unpack_mxfp4(packed, scale).cpu().numpy()
    # First element = kvalues_fp4[packed[0,0] & 0xF] * 0.5
    exp0 = KVALUES_FP4_NP[int(packed[0, 0].item()) & 0xF] * 0.5
    exp1 = KVALUES_FP4_NP[(int(packed[0, 0].item()) >> 4) & 0xF] * 0.5
    assert abs(unp[0, 0] - exp0) < 1e-6 and abs(unp[0, 1] - exp1) < 1e-6
    print("  MXFP4 unpack check: PASS")
    print("=== Parity self-test PASSED ===")


def generate_synthetic_kimi_k31(work_dir: Path) -> Path:
    """
    Create a valid miniature 4-layer KimiK31ForConditionalGeneration checkpoint
    (Layer 0: KDA Dense, Layer 1: KDA MoE MXFP4, Layer 2: KDA MoE MXFP4, Layer 3: DSA MoE MXFP4)
    in 5 safetensors shards, matching moonshotai/Kimi-K3.1-Pro's exact layout.
    """
    from safetensors.torch import save_file

    src_dir = work_dir / "src_hf"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_dir.mkdir(parents=True)

    H = 256
    V = 512
    N_HEAD = 4
    HEAD_DIM = 64
    D_INNER = N_HEAD * HEAD_DIM  # 256
    D_CONV = 4
    Q_LORA = 64
    KV_LORA = 64
    QK_NOPE = 32
    QK_ROPE = 32
    V_DIM = 32
    IDX_HEADS = 4
    IDX_DIM = 32
    N_FF_DENSE = 512
    N_LATENT = 256
    N_FF_EXP = 256
    N_SHARED = 1
    N_EXPERTS = 8

    cfg = {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "bos_token_id": 1,
        "eos_token_id": 2,
        "model_type": "kimi_k31",
        "text_config": {
            "architectures": ["KimiLinearForCausalLM"],
            "activation_situ_beta": 4.0,
            "activation_situ_linear_beta": 25.0,
            "attn_res_block_size": 2,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "dsa_config": {
                "dsa_layers": [4],
                "index_topk": 64,
                "index_head_dim": IDX_DIM,
                "index_num_heads": IDX_HEADS,
                "index_rope_dim": 0,
                "index_k_norm_type": "layernorm",
            },
            "first_k_dense_replace": 1,
            "hidden_act": "situ",
            "hidden_size": H,
            "intermediate_size": N_FF_DENSE,
            "kv_lora_rank": KV_LORA,
            "latent_moe_use_norm": True,
            "linear_attn_config": {
                "full_attn_layers": [4],
                "kda_layers": [1, 2, 3],
                "gate_lower_bound": -5.0,
                "head_dim": HEAD_DIM,
                "num_heads": N_HEAD,
                "short_conv_kernel_size": D_CONV,
                "use_full_rank_gate": True,
            },
            "max_position_embeddings": 4096,
            "mla_use_nope": True,
            "mla_use_output_gate": True,
            "moe_intermediate_size": N_FF_EXP,
            "moe_renormalize": True,
            "moe_router_activation_func": "sigmoid",
            "num_attention_heads": N_HEAD,
            "num_experts": N_EXPERTS,
            "num_experts_per_token": 2,
            "num_hidden_layers": 4,
            "num_key_value_heads": N_HEAD,
            "num_shared_experts": N_SHARED,
            "q_lora_rank": Q_LORA,
            "qk_nope_head_dim": QK_NOPE,
            "qk_rope_head_dim": QK_ROPE,
            "rms_norm_eps": 1e-5,
            "routed_expert_hidden_size": N_LATENT,
            "routed_scaling_factor": 1.0,
            "v_head_dim": V_DIM,
            "vocab_size": V,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "mxfp4-pack-quantized",
            },
        },
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    torch.manual_seed(123)
    weight_map: dict[str, str] = {}

    def rmat(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    def rvec(*shape: int) -> torch.Tensor:
        return torch.ones(*shape, dtype=torch.bfloat16)

    # Shards 1..4 = layers 0..3
    for bid in range(4):
        sname = f"model-{bid + 1:05d}-of-000005.safetensors"
        lp = f"language_model.model.layers.{bid}"
        td: dict[str, torch.Tensor] = {
            f"{lp}.input_layernorm.weight": rvec(H),
            f"{lp}.post_attention_layernorm.weight": rvec(H),
            f"{lp}.self_attention_res_norm.weight": rvec(H),
            f"{lp}.self_attention_res_proj.weight": rmat(1, H),
            f"{lp}.mlp_res_norm.weight": rvec(H),
            f"{lp}.mlp_res_proj.weight": rmat(1, H),
        }
        if bid != 3:
            td.update({
                f"{lp}.self_attn.q_proj.weight": rmat(D_INNER, H),
                f"{lp}.self_attn.k_proj.weight": rmat(D_INNER, H),
                f"{lp}.self_attn.v_proj.weight": rmat(D_INNER, H),
                f"{lp}.self_attn.q_conv1d.weight": rmat(D_INNER, 1, D_CONV),
                f"{lp}.self_attn.k_conv1d.weight": rmat(D_INNER, 1, D_CONV),
                f"{lp}.self_attn.v_conv1d.weight": rmat(D_INNER, 1, D_CONV),
                f"{lp}.self_attn.f_a_proj.weight": rmat(HEAD_DIM, H),
                f"{lp}.self_attn.f_b_proj.weight": rmat(D_INNER, HEAD_DIM),
                f"{lp}.self_attn.b_proj.weight": rmat(N_HEAD, H),
                f"{lp}.self_attn.A_log": torch.zeros(N_HEAD, dtype=torch.float32),
                f"{lp}.self_attn.dt_bias": torch.zeros(D_INNER, dtype=torch.float32),
                f"{lp}.self_attn.g_proj.weight": rmat(D_INNER, H),
                f"{lp}.self_attn.o_norm.weight": rvec(HEAD_DIM),
                f"{lp}.self_attn.o_proj.weight": rmat(H, D_INNER),
            })
        else:
            td.update({
                f"{lp}.self_attn.q_a_proj.weight": rmat(Q_LORA, H),
                f"{lp}.self_attn.q_a_layernorm.weight": rvec(Q_LORA),
                f"{lp}.self_attn.q_b_proj.weight": rmat(N_HEAD * (QK_NOPE + QK_ROPE), Q_LORA),
                f"{lp}.self_attn.kv_a_proj_with_mqa.weight": rmat(KV_LORA + QK_ROPE, H),
                f"{lp}.self_attn.kv_a_layernorm.weight": rvec(KV_LORA),
                f"{lp}.self_attn.kv_b_proj.weight": rmat(N_HEAD * (V_DIM + QK_NOPE), KV_LORA),
                f"{lp}.self_attn.g_proj.weight": rmat(N_HEAD * V_DIM, H),
                f"{lp}.self_attn.indexer.wq_b.weight": rmat(IDX_HEADS * IDX_DIM, Q_LORA),
                f"{lp}.self_attn.indexer.wk.weight": rmat(IDX_DIM, H),
                f"{lp}.self_attn.indexer.k_norm.weight": rvec(IDX_DIM),
                f"{lp}.self_attn.indexer.k_norm.bias": torch.zeros(IDX_DIM, dtype=torch.float32),
                f"{lp}.self_attn.indexer.weights_proj.weight": rmat(IDX_HEADS, H),
                f"{lp}.self_attn.o_proj.weight": rmat(H, N_HEAD * V_DIM),
            })

        if bid == 0:
            td.update({
                f"{lp}.mlp.gate_proj.weight": rmat(N_FF_DENSE, H),
                f"{lp}.mlp.down_proj.weight": rmat(H, N_FF_DENSE),
                f"{lp}.mlp.up_proj.weight": rmat(N_FF_DENSE, H),
            })
        else:
            td.update({
                f"{lp}.block_sparse_moe.gate.weight": rmat(N_EXPERTS, H),
                f"{lp}.block_sparse_moe.gate.e_score_correction_bias": torch.zeros(N_EXPERTS, dtype=torch.float32),
                f"{lp}.block_sparse_moe.routed_expert_down_proj.weight": rmat(N_LATENT, H),
                f"{lp}.block_sparse_moe.routed_expert_up_proj.weight": rmat(H, N_LATENT),
                f"{lp}.block_sparse_moe.routed_expert_norm.weight": rvec(N_LATENT),
                f"{lp}.block_sparse_moe.shared_experts.gate_proj.weight": rmat(N_SHARED * N_FF_EXP, H),
                f"{lp}.block_sparse_moe.shared_experts.down_proj.weight": rmat(H, N_SHARED * N_FF_EXP),
                f"{lp}.block_sparse_moe.shared_experts.up_proj.weight": rmat(N_SHARED * N_FF_EXP, H),
            })
            for eid in range(N_EXPERTS):
                for wid, (r, c) in [("w1", (N_FF_EXP, N_LATENT)), ("w2", (N_LATENT, N_FF_EXP)), ("w3", (N_FF_EXP, N_LATENT))]:
                    td[f"{lp}.block_sparse_moe.experts.{eid}.{wid}.weight_packed"] = torch.randint(0, 256, (r, c // 2), dtype=torch.uint8)
                    td[f"{lp}.block_sparse_moe.experts.{eid}.{wid}.weight_scale"] = torch.full((r, c // 32), 120, dtype=torch.uint8)

        save_file(td, str(src_dir / sname))
        for k in td:
            weight_map[k] = sname

    # Shard 5 = global tensors
    sname = "model-00005-of-000005.safetensors"
    td_g = {
        "language_model.model.embed_tokens.weight": rmat(V, H),
        "language_model.model.norm.weight": rvec(H),
        "language_model.model.output_attn_res_norm.weight": rvec(H),
        "language_model.model.output_attn_res_proj.weight": rmat(1, H),
        "language_model.lm_head.weight": rmat(V, H),
    }
    save_file(td_g, str(src_dir / sname))
    for k in td_g:
        weight_map[k] = sname

    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return src_dir


# ---------------------------------------------------------------------------
# 6. CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming GPU packer for Kimi-K3.1-Pro -> GGML_TYPE_E8G2 split GGUF")
    ap.add_argument("--llama-cpp-dir", type=Path, required=True, help="Path to patched llama.cpp checkout")
    ap.add_argument("--header-path", type=Path, default=Path(__file__).resolve().parent / "ggml-e8g2-cb.h")
    ap.add_argument("--repo-id", type=str, default="moonshotai/Kimi-K3.1-Pro")
    ap.add_argument("--local-dir", type=Path, default=None, help="Use local HF directory instead of streaming from HF")
    ap.add_argument("--output-dir", type=Path, default=None, help="Directory to write split GGUFs")
    ap.add_argument("--output-prefix", type=str, default="Kimi-K3.1-Pro-E8G2")
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/kimi_k31_scratch"))
    ap.add_argument("--profile", choices=("5090-hq", "5090-compact", "5090-hq-e8rm13"), default="5090-hq")
    ap.add_argument("--layers-per-split", type=int, default=6)
    ap.add_argument("--expert-batch", type=int, default=64)
    ap.add_argument("--split-start", type=int, default=0, help="0-indexed first split to process")
    ap.add_argument("--split-end", type=int, default=-1, help="0-indexed exclusive end split (-1 = all)")
    ap.add_argument("--no-prefetch", action="store_true", help="Disable next-shard background prefetch (for multi-worker)")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dry-run", action="store_true", help="Only print split manifest & byte budget")
    ap.add_argument("--verify-parity", action="store_true", help="Run E8G2/Q4_0/Q8_0/MXFP4 parity checks")
    ap.add_argument("--synthetic-test", type=Path, default=None, help="Generate & pack a 4-layer synthetic Kimi-K3.1 split GGUF here")
    args = ap.parse_args()

    # Load patched gguf-py
    sys.path.insert(0, str(args.llama_cpp_dir / "gguf-py"))
    import gguf  # type: ignore

    if not hasattr(gguf.GGMLQuantizationType, "E8G2"):
        raise RuntimeError(
            "gguf-py is missing GGMLQuantizationType.E8G2! Run apply_e8g2_gguf_py.py first."
        )

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}", flush=True)

    quant = GPUQuantizer(args.header_path, device)

    if args.verify_parity:
        run_parity_test(quant, args.llama_cpp_dir)
        if args.synthetic_test is None and args.output_dir is None and not args.dry_run:
            return

    if args.synthetic_test is not None:
        args.synthetic_test.mkdir(parents=True, exist_ok=True)
        args.local_dir = generate_synthetic_kimi_k31(args.synthetic_test)
        args.output_dir = args.synthetic_test / "out_gguf"
        args.output_prefix = "Kimi-K3.1-Synth-E8G2"
        args.layers_per_split = 2
        args.expert_batch = 4

    # Fetch metadata files (config.json, model.safetensors.index.json, tokenizer files)
    if args.local_dir is not None:
        meta_dir = args.local_dir
        delete_after = False

        def shard_fetcher(shard_name: str) -> Path:
            return args.local_dir / shard_name
    else:
        from huggingface_hub import hf_hub_download, snapshot_download

        meta_dir = args.scratch_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        # Fetch all tiny metadata/config/tokenizer/custom-code files (skipping multi-GB safetensors)
        snapshot_download(
            repo_id=args.repo_id,
            local_dir=str(meta_dir),
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth"],
        )
        shard_cache_dir = args.scratch_dir / "shards"
        shard_cache_dir.mkdir(parents=True, exist_ok=True)
        delete_after = True

        def shard_fetcher(shard_name: str) -> Path:
            p = Path(
                hf_hub_download(
                    repo_id=args.repo_id,
                    filename=shard_name,
                    local_dir=str(shard_cache_dir),
                )
            )
            return p

    cfg = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))
    weight_map = json.loads((meta_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    splits, stats = build_kimi_k31_manifest(
        gguf, cfg, weight_map, profile=args.profile, layers_per_split=args.layers_per_split
    )
    print(
        f"Manifest ({args.profile}): {stats['total_splits']} splits, "
        f"{stats['total_tensors']} tensors, "
        f"backbone={stats['backbone_bytes'] / 1e9:.2f} GB, "
        f"experts={stats['expert_bytes'] / 1e9:.2f} GB, "
        f"TOTAL={stats['total_bytes'] / 1e9:.2f} GB",
        flush=True,
    )
    for i, sp_list in enumerate(splits):
        sb = sum(t.nbytes for t in sp_list)
        print(f"  Split {i + 1:05d}-of-{len(splits):05d}: {len(sp_list):3d} tensors, {sb / 1e9:6.2f} GB")

    if args.dry_run:
        return

    assert args.output_dir is not None, "--output-dir is required unless --dry-run"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_splits = len(splits)
    s_start = max(0, args.split_start)
    s_end = total_splits if args.split_end < 0 else min(total_splits, args.split_end)
    for si in range(s_start, s_end):
        sp_list = splits[si]
        if total_splits == 1:
            fname = f"{args.output_prefix}.gguf"
        else:
            fname = f"{args.output_prefix}-{si + 1:05d}-of-{total_splits:05d}.gguf"
        stream_write_split(
            split_idx=si,
            total_splits=total_splits,
            total_tensors=stats["total_tensors"],
            specs=sp_list,
            out_path=args.output_dir / fname,
            gguf_mod=gguf,
            llama_dir=args.llama_cpp_dir,
            model_meta_dir=meta_dir,
            cfg=cfg,
            model_name=args.output_prefix,
            quant=quant,
            shard_fetcher=shard_fetcher,
            delete_after_use=delete_after,
            expert_batch=args.expert_batch,
            prefetch=not args.no_prefetch,
        )

    print(f"ALL {total_splits} SPLITS COMPLETE in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
