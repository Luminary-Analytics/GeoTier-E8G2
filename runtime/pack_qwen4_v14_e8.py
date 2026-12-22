#!/usr/bin/env python3
"""
Zero-dependency, streaming BF16 -> E8G2 + E8RM13 packer for GeoField-Qwen4-35B-A3B-v14.

Mathematical basis:
  GeoField-Qwen4-35B-A3B-v14 trained 190 dense-backbone projections (22.6M params);
  all 256 routed MoE experts across all 41 layers (blk.0..39 + blk.40/MTP) are
  untouched from Qwen/Qwen4-35B-A3B BF16.
  - Stage 1 (spine): Stream v14-Q4_K_M shards one at a time, extract full GGUF KV
    metadata + all non-MoE tensors verbatim (Q8_0 v14 dense spine + Q4_0 PLE) +
    expert-0 reference slices for blk.0 and blk.40.
  - Stage 2 (moe): Stream Qwen/Qwen4-35B-A3B BF16 safetensors shards one at a time,
    assert cos_sim(BF16, v14-Q4_K_M) > 0.985 on blk.0 & blk.40 (proving bit-exact
    orientation & untouched experts), pack all 41 layers simultaneously into E8G2
    (2.0625 bpw, 66 B/256) and E8RM13 (1.6875 bpw, 54 B/256) via 24 C++ threads.
  - Stage 3 (assemble): Write standard 2-split GGUF:
      shard 1 (~11.53 GB): KV metadata + per_layer_token_embd.weight (Q4_0, CPU/RAM)
      shard 2 (~11.46 GB E8G2 / ~9.92 GB E8RM13): all 911 GPU-resident tensors
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

GGUF_ALIGNMENT = 32
GGML_TYPE_E8G2 = 44
GGML_TYPE_E8RM13 = 46
LLAMA_FTYPE_MOSTLY_E8G2 = 43
LLAMA_FTYPE_MOSTLY_E8RM13 = 44

# Exact block sizes (elements_per_block, bytes_per_block) for every GGML type in v14-Q4_K_M
GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
    44: (256, 66),  # E8G2
    46: (256, 54),  # E8RM13
}

MOE_SUFFIXES = (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")


def align_up(n: int, a: int = GGUF_ALIGNMENT) -> int:
    return (n + a - 1) // a * a


def tensor_nbytes(dims: list[int] | tuple[int, ...], ggml_type: int) -> int:
    ne = 1
    for d in dims:
        ne *= int(d)
    blck, bpb = GGML_BLOCK_INFO[ggml_type]
    assert ne % blck == 0, f"ne={ne} not divisible by blck={blck} for type={ggml_type}"
    return (ne // blck) * bpb


def get_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not tok:
        p = Path.home() / ".cache" / "huggingface" / "token"
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
    return tok


def download_file(url: str, dest: Path, token: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(dest)]
    if token:
        cmd.extend(["-H", f"Authorization: Bearer {token}"])
    cmd.append(url)
    t0 = time.time()
    print(f"  [dl] {dest.name} ...", flush=True)
    subprocess.run(cmd, check=True)
    sz = dest.stat().st_size
    dt = max(0.1, time.time() - t0)
    print(f"  [dl] {dest.name}: {sz / 1e9:.3f} GB in {dt:.1f}s ({sz / 1e6 / dt:.1f} MB/s)", flush=True)


def parse_gguf(path: Path):
    """Parse a GGUF file header, returning (raw_kv_entries, tensors, data_offset)."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            off = 0
            magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, off)
            assert magic == b"GGUF", f"Bad magic in {path}: {magic!r}"
            off += 24

            def read_str() -> str:
                nonlocal off
                n = struct.unpack_from("<Q", mm, off)[0]
                off += 8
                s = mm[off : off + n].decode("utf-8")
                off += n
                return s

            def skip_val(vtype: int) -> None:
                nonlocal off
                if vtype in (0, 1, 7):
                    off += 1
                elif vtype in (2, 3):
                    off += 2
                elif vtype in (4, 5, 6):
                    off += 4
                elif vtype in (10, 11, 12):
                    off += 8
                elif vtype == 8:
                    n = struct.unpack_from("<Q", mm, off)[0]
                    off += 8 + n
                elif vtype == 9:
                    et, cnt = struct.unpack_from("<IQ", mm, off)
                    off += 12
                    if et in (0, 1, 7):
                        off += cnt
                    elif et in (2, 3):
                        off += 2 * cnt
                    elif et in (4, 5, 6):
                        off += 4 * cnt
                    elif et in (10, 11, 12):
                        off += 8 * cnt
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    raise ValueError(f"Unknown GGUF KV type {vtype}")

            kvs: list[tuple[str, int, bytes]] = []
            alignment = GGUF_ALIGNMENT
            for _ in range(n_kv):
                k = read_str()
                vtype = struct.unpack_from("<I", mm, off)[0]
                off += 4
                vstart = off
                skip_val(vtype)
                vbytes = bytes(mm[vstart:off])
                if k == "general.alignment" and vtype == 4:
                    alignment = struct.unpack("<I", vbytes)[0]
                kvs.append((k, vtype, vbytes))

            tensors = []
            for _ in range(n_tensors):
                name = read_str()
                nd = struct.unpack_from("<I", mm, off)[0]
                off += 4
                dims = list(struct.unpack_from(f"<{nd}Q", mm, off))
                off += 8 * nd
                ttype, toff = struct.unpack_from("<IQ", mm, off)
                off += 12
                tensors.append({
                    "name": name,
                    "dims": dims,
                    "type": ttype,
                    "offset": toff,
                    "nbytes": tensor_nbytes(dims, ttype),
                })

            data_offset = align_up(off, alignment)
            return kvs, tensors, data_offset, alignment
        finally:
            mm.close()


def stage_spine(work_dir: Path, token: str) -> None:
    spine_idx_path = work_dir / "spine_index.json"
    if spine_idx_path.is_file():
        print("[stage:spine] Already complete, skipping.", flush=True)
        return

    base_url = "https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v14-GGUF/resolve/main"
    shards = [f"GeoField-Qwen4-35B-A3B-v14-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    ref_dir = work_dir / "ref_exp0"
    ref_dir.mkdir(parents=True, exist_ok=True)
    kv_path = work_dir / "kv_shard1.bin"
    spine_bin_path = work_dir / "spine_tensors.bin"

    spine_entries = []
    ref_meta: dict[str, dict] = {}
    moe_count = 0

    with open(spine_bin_path, "wb") as out_f:
        cur_pos = 0
        for s_idx, fn in enumerate(shards, start=1):
            tmp_path = work_dir / fn
            download_file(f"{base_url}/{fn}", tmp_path, token)
            kvs, tensors, data_offset, alignment = parse_gguf(tmp_path)
            print(f"  [spine] shard {s_idx}: {len(tensors)} tensors, {len(kvs)} kvs, data_offset={data_offset}", flush=True)

            if s_idx == 1:
                # Serialize shard-1 KVs cleanly (key, vtype, vbytes)
                with open(kv_path, "wb") as kf:
                    kf.write(struct.pack("<II", alignment, len(kvs)))
                    for k, vtype, vbytes in kvs:
                        kb = k.encode("utf-8")
                        kf.write(struct.pack("<Q", len(kb)))
                        kf.write(kb)
                        kf.write(struct.pack("<IQ", vtype, len(vbytes)))
                        kf.write(vbytes)

            with open(tmp_path, "rb") as in_f:
                for t in tensors:
                    name = t["name"]
                    src_off = data_offset + t["offset"]
                    nbytes = t["nbytes"]
                    if name.endswith(MOE_SUFFIXES):
                        moe_count += 1
                        if name.startswith(("blk.0.", "blk.40.")):
                            # Save expert 0 slice (n_exp = dims[-1] == 256)
                            n_exp = t["dims"][-1]
                            exp0_bytes = nbytes // n_exp
                            in_f.seek(src_off)
                            exp0_data = in_f.read(exp0_bytes)
                            (ref_dir / f"{name}.bin").write_bytes(exp0_data)
                            ref_meta[name] = {
                                "dims": t["dims"],
                                "type": t["type"],
                                "exp0_bytes": exp0_bytes,
                                "exp0_elems": (t["dims"][0] * t["dims"][1]),
                            }
                        continue

                    # Copy non-MoE tensor verbatim in 16 MB chunks
                    in_f.seek(src_off)
                    rem = nbytes
                    start_pos = cur_pos
                    while rem > 0:
                        chunk = in_f.read(min(rem, 16 * 1024 * 1024))
                        assert chunk, f"Unexpected EOF reading {name}"
                        out_f.write(chunk)
                        cur_pos += len(chunk)
                        rem -= len(chunk)
                    spine_entries.append({
                        "name": name,
                        "dims": t["dims"],
                        "type": t["type"],
                        "offset": start_pos,
                        "nbytes": nbytes,
                    })

            tmp_path.unlink()
            print(f"  [spine] deleted temp {fn}; spine_tensors.bin = {cur_pos / 1e9:.3f} GB", flush=True)

    (ref_dir / "meta.json").write_text(json.dumps(ref_meta, indent=2), encoding="utf-8")
    spine_idx_path.write_text(
        json.dumps({"moe_count": moe_count, "spine_count": len(spine_entries), "tensors": spine_entries}, indent=2),
        encoding="utf-8",
    )
    print(f"[stage:spine] DONE: {len(spine_entries)} spine tensors ({cur_pos/1e9:.3f} GB), {moe_count} MoE tensors replaced.", flush=True)


def load_e8_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.pack_bf16_rows_mt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ]
    lib.pack_bf16_gate_up_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ]
    lib.verify_bf16_vs_quant.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def stage_moe(work_dir: Path, lib_path: Path, token: str, n_threads: int) -> None:
    moe_idx_path = work_dir / "moe_index.json"
    if moe_idx_path.is_file():
        print("[stage:moe] Already complete, skipping.", flush=True)
        return

    lib = load_e8_lib(lib_path)
    ref_dir = work_dir / "ref_exp0"
    ref_meta = json.loads((ref_dir / "meta.json").read_text(encoding="utf-8"))

    # Fetch Qwen4-35B-A3B safetensors index
    idx_url = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model.safetensors.index.json"
    req = urllib.request.Request(idx_url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as r:
        wm = json.loads(r.read().decode("utf-8"))["weight_map"]

    # Map every routed expert tensor -> shard
    shards: dict[str, list[tuple[str, int, str]]] = {}
    for k, shard in wm.items():
        if k.startswith("model.language_model.layers.") and ".mlp.experts." in k:
            parts = k.split(".")
            layer_idx = int(parts[3])
            kind = parts[-1]  # gate_up_proj or down_proj
            shards.setdefault(shard, []).append((k, layer_idx, kind))
        elif k.startswith("mtp.layers.0.mlp.experts."):
            kind = k.split(".")[-1]
            shards.setdefault(shard, []).append((k, 40, kind))

    total_src_tensors = sum(len(v) for v in shards.values())
    assert total_src_tensors == 82, f"Expected 82 BF16 expert tensors (41x2), got {total_src_tensors}"
    print(f"[stage:moe] Packing 41 layers (82 BF16 tensors -> 123 GGUF tensors) across {len(shards)} shards using {n_threads} threads...", flush=True)

    g2_bin = work_dir / "moe_e8g2.bin"
    rm_bin = work_dir / "moe_e8rm13.bin"
    prog_path = work_dir / "moe_progress.json"

    if prog_path.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        done_shards = set(prog["done_shards"])
        g2_entries = prog["e8g2"]
        rm_entries = prog["e8rm13"]
        metrics = prog["metrics"]
        g2_f = open(g2_bin, "r+b")
        rm_f = open(rm_bin, "r+b")
        g2_pos = g2_entries[-1]["offset"] + g2_entries[-1]["nbytes"] if g2_entries else 0
        rm_pos = rm_entries[-1]["offset"] + rm_entries[-1]["nbytes"] if rm_entries else 0
        g2_f.seek(g2_pos)
        g2_f.truncate(g2_pos)
        rm_f.seek(rm_pos)
        rm_f.truncate(rm_pos)
    else:
        done_shards = set()
        g2_entries = []
        rm_entries = []
        metrics = []
        g2_f = open(g2_bin, "wb")
        rm_f = open(rm_bin, "wb")
        g2_pos = 0
        rm_pos = 0

    base_url = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main"
    t_all = time.time()

    try:
        for s_num, shard in enumerate(sorted(shards.keys()), start=1):
            if shard in done_shards:
                print(f"  [moe] ({s_num}/{len(shards)}) {shard} already packed, skipping.", flush=True)
                continue

            tmp_st = work_dir / shard
            download_file(f"{base_url}/{shard}", tmp_st, token)

            with open(tmp_st, "rb") as sf:
                mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_COPY)
                try:
                    hlen = struct.unpack_from("<Q", mm, 0)[0]
                    hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
                    data_base = 8 + hlen
                    mm_base_addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))

                    for hf_key, layer_idx, kind in sorted(shards[shard], key=lambda x: (x[1], x[2])):
                        info = hdr[hf_key]
                        assert info["dtype"] == "BF16", f"Unexpected dtype {info['dtype']} for {hf_key}"
                        shape = info["shape"]
                        off0, off1 = info["data_offsets"]
                        src_ptr = mm_base_addr + data_base + off0
                        t0 = time.time()

                        if kind == "gate_up_proj":
                            n_exp, two_ff, n_embd = shape
                            assert n_exp == 256 and two_ff == 1024 and n_embd == 2048, f"Bad shape {shape}"
                            n_ff = two_ff // 2
                            n_elems = n_exp * n_ff * n_embd
                            g2_sz = (n_elems // 256) * 66
                            rm_sz = (n_elems // 256) * 54

                            gate_g2 = (ctypes.c_uint8 * g2_sz)()
                            up_g2 = (ctypes.c_uint8 * g2_sz)()
                            gate_rm = (ctypes.c_uint8 * rm_sz)()
                            up_rm = (ctypes.c_uint8 * rm_sz)()

                            # Orientation verification on blk.0 and blk.40 against v14-Q4_K_M!
                            for half_idx, suffix in ((0, "ffn_gate_exps.weight"), (1, "ffn_up_exps.weight")):
                                gname = f"blk.{layer_idx}.{suffix}"
                                if gname in ref_meta:
                                    rm_info = ref_meta[gname]
                                    ref_bytes = (ref_dir / f"{gname}.bin").read_bytes()
                                    ref_buf = (ctypes.c_uint8 * len(ref_bytes)).from_buffer_copy(ref_bytes)
                                    c_cos, c_rmse = ctypes.c_double(), ctypes.c_double()
                                    half_ptr = src_ptr + half_idx * (n_ff * n_embd * 2)
                                    lib.verify_bf16_vs_quant(
                                        half_ptr, ref_buf, rm_info["type"], n_ff * n_embd,
                                        ctypes.byref(c_cos), ctypes.byref(c_rmse),
                                    )
                                    print(f"    [verify] {gname} BF16 vs v14-Q4_K_M exp0: cos={c_cos.value:.5f}, rel_rmse={c_rmse.value:.5f}", flush=True)
                                    assert c_cos.value > 0.985, f"Orientation/weight mismatch for {gname}: cos={c_cos.value}"

                            lib.pack_bf16_gate_up_mt(
                                src_ptr,
                                gate_g2, up_g2, gate_rm, up_rm,
                                n_exp, n_ff, n_embd, n_threads,
                            )

                            # Verify packed E8G2 & E8RM13 reconstruction on expert 0
                            c_g2, r_g2 = ctypes.c_double(), ctypes.c_double()
                            c_rm, r_rm = ctypes.c_double(), ctypes.c_double()
                            lib.verify_bf16_vs_quant(src_ptr, gate_g2, GGML_TYPE_E8G2, n_ff * n_embd, ctypes.byref(c_g2), ctypes.byref(r_g2))
                            lib.verify_bf16_vs_quant(src_ptr, gate_rm, GGML_TYPE_E8RM13, n_ff * n_embd, ctypes.byref(c_rm), ctypes.byref(r_rm))
                            dt = time.time() - t0
                            print(
                                f"    [pack] blk.{layer_idx:02d}.gate+up ({dt:.1f}s) | "
                                f"E8G2 cos={c_g2.value:.4f} rmse={r_g2.value:.4f} | "
                                f"E8RM13 cos={c_rm.value:.4f} rmse={r_rm.value:.4f}",
                                flush=True,
                            )
                            metrics.append({"layer": layer_idx, "kind": "gate", "e8g2_cos": c_g2.value, "e8rm13_cos": c_rm.value})

                            for suffix, buf_g2, buf_rm in (
                                ("ffn_gate_exps.weight", gate_g2, gate_rm),
                                ("ffn_up_exps.weight", up_g2, up_rm),
                            ):
                                gname = f"blk.{layer_idx}.{suffix}"
                                g2_f.write(memoryview(buf_g2))
                                g2_entries.append({"name": gname, "dims": [n_embd, n_ff, n_exp], "type": GGML_TYPE_E8G2, "offset": g2_pos, "nbytes": g2_sz})
                                g2_pos += g2_sz

                                rm_f.write(memoryview(buf_rm))
                                rm_entries.append({"name": gname, "dims": [n_embd, n_ff, n_exp], "type": GGML_TYPE_E8RM13, "offset": rm_pos, "nbytes": rm_sz})
                                rm_pos += rm_sz

                        elif kind == "down_proj":
                            n_exp, n_embd, n_ff = shape
                            assert n_exp == 256 and n_embd == 2048 and n_ff == 512, f"Bad shape {shape}"
                            n_rows = n_exp * n_embd
                            n_elems = n_rows * n_ff
                            g2_sz = (n_elems // 256) * 66
                            rm_sz = (n_elems // 256) * 54

                            down_g2 = (ctypes.c_uint8 * g2_sz)()
                            down_rm = (ctypes.c_uint8 * rm_sz)()

                            gname = f"blk.{layer_idx}.ffn_down_exps.weight"
                            if gname in ref_meta:
                                rm_info = ref_meta[gname]
                                ref_bytes = (ref_dir / f"{gname}.bin").read_bytes()
                                ref_buf = (ctypes.c_uint8 * len(ref_bytes)).from_buffer_copy(ref_bytes)
                                c_cos, c_rmse = ctypes.c_double(), ctypes.c_double()
                                lib.verify_bf16_vs_quant(
                                    src_ptr, ref_buf, rm_info["type"], n_embd * n_ff,
                                    ctypes.byref(c_cos), ctypes.byref(c_rmse),
                                )
                                print(f"    [verify] {gname} BF16 vs v14-Q4_K_M exp0: cos={c_cos.value:.5f}, rel_rmse={c_rmse.value:.5f}", flush=True)
                                assert c_cos.value > 0.985, f"Orientation/weight mismatch for {gname}: cos={c_cos.value}"

                            lib.pack_bf16_rows_mt(src_ptr, down_g2, down_rm, n_rows, n_ff, n_threads)

                            c_g2, r_g2 = ctypes.c_double(), ctypes.c_double()
                            c_rm, r_rm = ctypes.c_double(), ctypes.c_double()
                            lib.verify_bf16_vs_quant(src_ptr, down_g2, GGML_TYPE_E8G2, n_embd * n_ff, ctypes.byref(c_g2), ctypes.byref(r_g2))
                            lib.verify_bf16_vs_quant(src_ptr, down_rm, GGML_TYPE_E8RM13, n_embd * n_ff, ctypes.byref(c_rm), ctypes.byref(r_rm))
                            dt = time.time() - t0
                            print(
                                f"    [pack] blk.{layer_idx:02d}.down    ({dt:.1f}s) | "
                                f"E8G2 cos={c_g2.value:.4f} rmse={r_g2.value:.4f} | "
                                f"E8RM13 cos={c_rm.value:.4f} rmse={r_rm.value:.4f}",
                                flush=True,
                            )
                            metrics.append({"layer": layer_idx, "kind": "down", "e8g2_cos": c_g2.value, "e8rm13_cos": c_rm.value})

                            g2_f.write(memoryview(down_g2))
                            g2_entries.append({"name": gname, "dims": [n_ff, n_embd, n_exp], "type": GGML_TYPE_E8G2, "offset": g2_pos, "nbytes": g2_sz})
                            g2_pos += g2_sz

                            rm_f.write(memoryview(down_rm))
                            rm_entries.append({"name": gname, "dims": [n_ff, n_embd, n_exp], "type": GGML_TYPE_E8RM13, "offset": rm_pos, "nbytes": rm_sz})
                            rm_pos += rm_sz
                finally:
                    mm.close()

            g2_f.flush()
            rm_f.flush()
            tmp_st.unlink()
            done_shards.add(shard)
            prog_path.write_text(
                json.dumps({"done_shards": sorted(done_shards), "e8g2": g2_entries, "e8rm13": rm_entries, "metrics": metrics}, indent=2),
                encoding="utf-8",
            )
            print(f"  [moe] ({s_num}/{len(shards)}) {shard} done & deleted | E8G2={g2_pos/1e9:.2f} GB, E8RM13={rm_pos/1e9:.2f} GB", flush=True)
    finally:
        g2_f.close()
        rm_f.close()

    assert len(g2_entries) == 123 and len(rm_entries) == 123
    moe_idx_path.write_text(
        json.dumps({"e8g2": g2_entries, "e8rm13": rm_entries, "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    print(f"[stage:moe] DONE in {(time.time() - t_all)/60:.1f} min! E8G2={g2_pos/1e9:.3f} GB, E8RM13={rm_pos/1e9:.3f} GB.", flush=True)


def write_gguf_shard(
    out_path: Path,
    kvs: list[tuple[str, int, bytes]],
    tensors: list[tuple[dict, Path]],
    alignment: int = GGUF_ALIGNMENT,
) -> None:
    """Write one GGUF v3 file with exact alignment and streaming 16 MB copies."""
    # Compute tensor data offsets relative to data_start
    rel_offsets = []
    cur = 0
    for t, _ in tensors:
        cur = align_up(cur, alignment)
        rel_offsets.append(cur)
        cur += t["nbytes"]

    # Build header in memory
    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    for k, vtype, vbytes in kvs:
        kb = k.encode("utf-8")
        hdr += struct.pack("<Q", len(kb))
        hdr += kb
        hdr += struct.pack("<I", vtype)
        hdr += vbytes
    for (t, _), roff in zip(tensors, rel_offsets):
        nb = t["name"].encode("utf-8")
        hdr += struct.pack("<Q", len(nb))
        hdr += nb
        dims = t["dims"]
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", int(d))
        hdr += struct.pack("<IQ", int(t["type"]), int(roff))

    data_start = align_up(len(hdr), alignment)
    hdr += b"\x00" * (data_start - len(hdr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    open_files: dict[Path, object] = {}
    try:
        with open(out_path, "wb") as out:
            out.write(hdr)
            written_data = 0
            for (t, src_path), roff in zip(tensors, rel_offsets):
                if roff > written_data:
                    out.write(b"\x00" * (roff - written_data))
                    written_data = roff
                if src_path not in open_files:
                    open_files[src_path] = open(src_path, "rb")
                src_f = open_files[src_path]
                src_f.seek(t["offset"])
                rem = t["nbytes"]
                while rem > 0:
                    chunk = src_f.read(min(rem, 16 * 1024 * 1024))
                    assert chunk, f"Unexpected EOF copying {t['name']} from {src_path}"
                    out.write(chunk)
                    rem -= len(chunk)
                    written_data += len(chunk)
    finally:
        for f in open_files.values():
            f.close()

    print(f"  [write] {out_path.name}: {out_path.stat().st_size / 1e9:.3f} GB ({len(tensors)} tensors)", flush=True)


def stage_assemble(work_dir: Path, out_dir: Path, variant: str) -> None:
    assert variant in ("e8g2", "e8rm13")
    label = "E8G2" if variant == "e8g2" else "E8RM13"
    ftype = LLAMA_FTYPE_MOSTLY_E8G2 if variant == "e8g2" else LLAMA_FTYPE_MOSTLY_E8RM13

    # Read saved shard-1 KVs
    raw_kvs: list[tuple[str, int, bytes]] = []
    with open(work_dir / "kv_shard1.bin", "rb") as kf:
        alignment, n_kv = struct.unpack("<II", kf.read(8))
        for _ in range(n_kv):
            klen = struct.unpack("<Q", kf.read(8))[0]
            k = kf.read(klen).decode("utf-8")
            vtype, vlen = struct.unpack("<IQ", kf.read(12))
            vbytes = kf.read(vlen)
            raw_kvs.append((k, vtype, vbytes))

    spine_idx = json.loads((work_dir / "spine_index.json").read_text(encoding="utf-8"))
    moe_idx = json.loads((work_dir / "moe_index.json").read_text(encoding="utf-8"))

    spine_bin = work_dir / "spine_tensors.bin"
    moe_bin = work_dir / f"moe_{variant}.bin"

    shard1_tensors = []
    shard2_tensors = []
    for t in spine_idx["tensors"]:
        if t["name"] == "per_layer_token_embd.weight":
            shard1_tensors.append((t, spine_bin))
        else:
            shard2_tensors.append((t, spine_bin))
    for t in moe_idx[variant]:
        shard2_tensors.append((t, moe_bin))

    total_tensors = len(shard1_tensors) + len(shard2_tensors)
    assert len(shard1_tensors) == 1, f"Expected PLE tensor in shard 1, got {len(shard1_tensors)}"
    assert total_tensors == 912, f"Expected 912 total tensors, got {total_tensors}"

    # Build shard-1 KV table
    name_str = f"GeoField-Qwen4-35B-A3B-v14-{label}".encode("utf-8")
    s1_kvs: list[tuple[str, int, bytes]] = []
    for k, vtype, vbytes in raw_kvs:
        if k in ("split.no", "split.count", "split.tensors.count"):
            continue
        elif k == "general.file_type":
            s1_kvs.append((k, 4, struct.pack("<I", ftype)))
        elif k == "general.name":
            s1_kvs.append((k, 8, struct.pack("<Q", len(name_str)) + name_str))
        else:
            s1_kvs.append((k, vtype, vbytes))
    s1_kvs.append(("split.no", 2, struct.pack("<H", 0)))
    s1_kvs.append(("split.count", 2, struct.pack("<H", 2)))
    s1_kvs.append(("split.tensors.count", 5, struct.pack("<i", total_tensors)))

    # Build shard-2 KV table
    s2_kvs = [
        ("split.no", 2, struct.pack("<H", 1)),
        ("split.count", 2, struct.pack("<H", 2)),
        ("split.tensors.count", 5, struct.pack("<i", total_tensors)),
    ]

    prefix = f"GeoField-Qwen4-35B-A3B-v14-{label}"
    print(f"[stage:assemble] Writing {prefix} (2 splits, {total_tensors} tensors)...", flush=True)
    write_gguf_shard(out_dir / f"{prefix}-00001-of-00002.gguf", s1_kvs, shard1_tensors, alignment)
    write_gguf_shard(out_dir / f"{prefix}-00002-of-00002.gguf", s2_kvs, shard2_tensors, alignment)
    print(f"[stage:assemble] DONE: {prefix}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--stage", choices=["spine", "moe", "assemble", "all"], default="all")
    ap.add_argument("--variant", choices=["e8g2", "e8rm13", "both"], default="both")
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    token = get_hf_token()
    assert token, "HF_TOKEN or ~/.cache/huggingface/token is required"

    if args.stage in ("spine", "all"):
        stage_spine(args.work_dir, token)
    if args.stage in ("moe", "all"):
        stage_moe(args.work_dir, args.lib, token, args.threads)
    if args.stage in ("assemble", "all"):
        variants = ["e8g2", "e8rm13"] if args.variant == "both" else [args.variant]
        for v in variants:
            stage_assemble(args.work_dir, args.out_dir, v)


if __name__ == "__main__":
    main()
