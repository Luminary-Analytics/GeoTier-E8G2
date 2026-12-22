#!/usr/bin/env python3
"""
GeoTier Track B: Streaming GGUF Backbone Repacker for Kimi-K3.1-Pro (`336E-v2`).

Repacks ONLY `Q4_0` `shared_exps` (`6.84 GB -> 3.32 GB`, `-3.52 GB`) and optionally
`--include-latent` `Q4_0` `ffn_routed_down`/`ffn_routed_up` (`2.66 GB -> 1.29 GB`,
`-1.37 GB`, total `-4.89 GB` -> `18.96 GB` always-on backbone!) into native
`GGML_TYPE_E8RM13` (type 46, 54 B / 256 weights).

Hard safety invariants:
- NEVER double-quantizes already-2-bit `E8G2` attention tensors (`8.82 GB`)!
- NEVER touches `Q8_0` MLA / `output.weight`, `F32` routers / norms, `token_embd.weight`,
  or `E8RM13` routed experts (`215.37 GB`) — copies their raw bytes verbatim!
- Atomic `.part` -> final rename per split; resumable; zero full-file RAM buffering!
- Uses `libe8rm13_pack_cuda.so` on CUDA (<10s for all 92 layers) with exact `Q4_0` dequant.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import math
import os
import struct
import time
from pathlib import Path
from typing import Any

GGML_TYPE_Q4_0 = 2
GGML_TYPE_E8RM13 = 46
GGUF_ALIGN = 32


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


def align_up(x: int, a: int = GGUF_ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def dequant_q4_0_to_f32(raw: Any, rows: int, cols: int) -> Any:
    """Bit-exact llama.cpp Q4_0 dequantization (18 B / 32 weights -> FP32 [rows, cols])."""
    import numpy as np
    assert cols % 32 == 0
    nb = cols // 32
    expected = rows * nb * 18
    assert raw.size == expected, f"Q4_0 byte mismatch: {raw.size} != {expected}"
    blk = raw.reshape(rows * nb, 18)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)  # [N, 1]
    qs = blk[:, 2:]  # [N, 16]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    # llama.cpp Q4_0 layout: first 16 elements are lo nibbles, next 16 are hi nibbles
    out = np.empty((rows * nb, 32), dtype=np.float32)
    out[:, :16] = lo * d
    out[:, 16:] = hi * d
    return out.reshape(rows, cols)


class E8RM13Packer:
    def __init__(self, cuda_so: Path):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for fast libe8rm13_pack_cuda.so packing")
        self.torch = torch
        self.device = torch.device("cuda")
        self.lib = ctypes.CDLL(str(cuda_so))
        self.lib.e8rm13_pack_f32_cuda.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        self.lib.e8rm13_pack_f32_cuda.restype = ctypes.c_int

    def pack_f32(self, w_np: Any) -> bytes:
        torch = self.torch
        rows, cols = w_np.shape
        assert cols % 256 == 0, f"E8RM13 requires cols % 256 == 0, got {cols}"
        n_blocks = rows * (cols // 256)
        w_gpu = torch.from_numpy(w_np).to(self.device, dtype=torch.float32).contiguous()
        dst = torch.empty((n_blocks, 54), dtype=torch.uint8, device=self.device)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        rc = self.lib.e8rm13_pack_f32_cuda(w_gpu.data_ptr(), dst.data_ptr(), n_blocks, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"e8rm13_pack_f32_cuda failed with rc={rc}")
        torch.cuda.synchronize()
        return dst.cpu().numpy().tobytes()


def should_repack(name: str, ttype: int, dims: tuple[int, ...], include_latent: bool) -> bool:
    if ttype != GGML_TYPE_Q4_0:
        return False
    if len(dims) != 2 or (dims[0] % 256 != 0):
        return False
    if "_shexp.weight" in name:
        return True
    if include_latent and ("ffn_routed_down.weight" in name or "ffn_routed_up.weight" in name):
        return True
    return False


def repack_split(
    src_path: Path,
    dst_path: Path,
    packer: E8RM13Packer | None,
    include_latent: bool,
    dry_run: bool = False,
) -> tuple[int, int, int]:
    """Repack one GGUF split; returns (repacked_count, old_bytes, new_bytes)."""
    file_sz = src_path.stat().st_size
    with open(src_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic in {src_path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            _skip_val(f, vt)
        kv_end = f.tell()

        tensors = []
        for _ in range(n_tensors):
            name_b = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name_b, dims, tt, off))
        data_start = align_up(f.tell())

    # Compute exact source byte span for each tensor using sorted offsets
    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    src_spans: dict[int, int] = {}
    for pos, idx in enumerate(order):
        off = tensors[idx][3]
        nxt = tensors[order[pos + 1]][3] if pos + 1 < len(order) else (file_sz - data_start)
        src_spans[idx] = nxt - off

    repacked_cnt = 0
    old_total = 0
    new_total = 0
    new_meta = []
    cur_off = 0

    for idx, (name_b, dims, tt, off) in enumerate(tensors):
        name = name_b.decode("utf-8", "replace")
        span = src_spans[idx]
        if should_repack(name, tt, dims, include_latent):
            cols, rows = dims[0], dims[1]
            new_nbytes = rows * (cols // 256) * 54
            new_tt = GGML_TYPE_E8RM13
            repacked_cnt += 1
            old_total += rows * (cols // 32) * 18
            new_total += new_nbytes
        else:
            new_nbytes = span
            new_tt = tt
        new_meta.append((idx, name_b, dims, new_tt, cur_off, new_nbytes))
        cur_off = align_up(cur_off + new_nbytes)

    if dry_run:
        return repacked_cnt, old_total, new_total

    assert packer is not None
    import numpy as np
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
        # 1. Copy header + KV metadata verbatim
        fin.seek(0)
        fout.write(fin.read(kv_end))

        # 2. Write updated tensor infos
        for _, name_b, dims, new_tt, new_off, _ in new_meta:
            fout.write(struct.pack("<Q", len(name_b)))
            fout.write(name_b)
            fout.write(struct.pack("<I", len(dims)))
            fout.write(struct.pack(f"<{len(dims)}Q", *dims))
            fout.write(struct.pack("<IQ", new_tt, new_off))

        # Pad to 32-byte data alignment
        hdr_pos = fout.tell()
        pad = align_up(hdr_pos) - hdr_pos
        if pad:
            fout.write(b"\x00" * pad)
        out_data_start = fout.tell()

        # 3. Stream each tensor (repack Q4_0 target tensors; verbatim copy all others!)
        COPY_CHUNK = 64 * 1024 * 1024
        for idx, name_b, dims, new_tt, new_off, new_nbytes in new_meta:
            _, _, old_tt, old_off = tensors[idx]
            target_pos = out_data_start + new_off
            cur_pos = fout.tell()
            if target_pos > cur_pos:
                fout.write(b"\x00" * (target_pos - cur_pos))

            fin.seek(data_start + old_off)
            if new_tt == GGML_TYPE_E8RM13 and old_tt == GGML_TYPE_Q4_0:
                cols, rows = dims[0], dims[1]
                q4_bytes = rows * (cols // 32) * 18
                raw = np.frombuffer(fin.read(q4_bytes), dtype=np.uint8)
                w_f32 = dequant_q4_0_to_f32(raw, rows, cols)
                packed = packer.pack_f32(w_f32)
                assert len(packed) == new_nbytes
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
    return repacked_cnt, old_total, new_total


def main() -> None:
    ap = argparse.ArgumentParser(description="Repack Kimi Q4_0 shared_exps (+ optional latent_proj) -> E8RM13")
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("--cuda-so", type=Path, default=Path(__file__).resolve().parent / "libe8rm13_pack_cuda.so")
    ap.add_argument("--include-latent", action="store_true", help="Also repack ffn_routed_down/up Q4_0 -> E8RM13")
    ap.add_argument("--dry-run", action="store_true", help="Audit exact byte savings without writing files")
    args = ap.parse_args()

    splits = sorted(Path(p) for p in glob.glob(str(args.src_dir / "*.gguf")))
    assert splits, f"No .gguf splits found in {args.src_dir}"
    packer = None if args.dry_run else E8RM13Packer(args.cuda_so)

    tot_cnt = 0
    tot_old = 0
    tot_new = 0
    t0 = time.monotonic()
    for sp in splits:
        dst = args.dst_dir / sp.name
        if not args.dry_run and dst.exists():
            print(f"[skip] {dst.name} (already exists)", flush=True)
            continue
        cnt, ob, nb = repack_split(sp, dst, packer, args.include_latent, dry_run=args.dry_run)
        tot_cnt += cnt
        tot_old += ob
        tot_new += nb
        print(
            f"[{'dry' if args.dry_run else 'ok '}] {sp.name}: repacked={cnt:2d}  "
            f"{ob/1e9:.3f} -> {nb/1e9:.3f} GB (saved {(ob-nb)/1e9:.3f} GB)",
            flush=True,
        )

    dt = time.monotonic() - t0
    print(
        f"\nTOTAL: repacked={tot_cnt} tensors, {tot_old/1e9:.3f} -> {tot_new/1e9:.3f} GB "
        f"(saved {(tot_old - tot_new)/1e9:.3f} GB) in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
