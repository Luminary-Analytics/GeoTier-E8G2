#!/usr/bin/env python3
"""
GeoTier-DomainCarve: Zero-Requantization, Bit-Exact Static MoE Expert Carver for GGUF Models
(supports GGML_TYPE_E8RM13, GGML_TYPE_E8G2, Q2_K, Q4_K_M, MXFP4, Qwen3-MoE, Kimi-K3.1-Pro, etc.).

1. Parses a `LLAMA_MOE_CACHE_TRACE` binary ("MCT1") recorded on a held-out domain calibration corpus
   (e.g. lumi coding + algorithms + math) to score every (layer, expert) by rank-weighted routing
   activations (so rank-1 primary experts carry higher priority than rank-8 tail experts).
2. Carves the MoE GGUF down to `E_keep` experts per layer by slicing ONLY the raw quantized bytes
   of `blk.L.ffn_{gate,up,down}_exps.weight` (and `blk.L.ffn_gate_inp.weight`, plus any biases/scales)
   along the expert axis and updating `<arch>.expert_count = E_keep`.
   Surviving experts are 100.00% bit-exact — zero dequantization, zero weight averaging!

Usage:
    python3 carve_moe_gguf.py \
      --gguf-py ~/Repos/llama-cpp-e8g2/gguf-py \
      --src-gguf Qwen3-30B-A3B-Smooth-PGD-E8RM13.gguf \
      --trace /tmp/lumi_coding_trace.bin \
      --keep-experts 96,80,64,48 \
      --out-dir /tmp/carved_qwen3
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np


def parse_mct1_trace(trace_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Parse llama_moe_cache MCT1 trace into:
      counts[n_layer, n_expert]       : raw top-k selection counts
      rank_scores[n_layer, n_expert]  : rank-weighted selection scores (top-1=k, ..., top-k=1)
      total_token_layers              : total (token, layer) routing events observed
    """
    data = trace_path.read_bytes()
    pos = 0
    magic = data[pos : pos + 4]
    pos += 4
    if magic != b"MCT1":
        raise ValueError(f"Bad trace magic {magic!r} in {trace_path}")

    n_layer, n_used, n_groups = struct.unpack_from("<III", data, pos)
    pos += 12

    n_expert = 0
    for _ in range(n_groups):
        _gid, g_n_exp, g_n_layers = struct.unpack_from("<III", data, pos)
        pos += 12
        n_expert = max(n_expert, g_n_exp)
        pos += 4 * g_n_layers       # layers[]
        pos += 16                   # split, split_sum (f64 x 2)
        pos += 24                   # host_bytes, dev_host_bytes, align (u64 x 3)
        (n_ref,) = struct.unpack_from("<I", data, pos)
        pos += 4
        pos += 8 * n_ref            # nb[2] per ref tensor

    counts = np.zeros((n_layer, n_expert), dtype=np.int64)
    rank_scores = np.zeros((n_layer, n_expert), dtype=np.float64)
    total_events = 0

    end = len(data)
    while pos + 12 <= end:
        il, rec_n_used, n_ids = struct.unpack_from("<iii", data, pos)
        pos += 12
        byte_len = 4 * n_ids
        if pos + byte_len > end:
            break
        ids = np.frombuffer(data, dtype=np.int32, count=n_ids, offset=pos)
        pos += byte_len
        if il < 0 or il >= n_layer or rec_n_used <= 0 or n_ids <= 0:
            continue
        n_tok = n_ids // rec_n_used
        if n_tok <= 0:
            continue
        mat = ids[: n_tok * rec_n_used].reshape(n_tok, rec_n_used)
        total_events += n_tok
        for r in range(rec_n_used):
            col = mat[:, r]
            valid = col[(col >= 0) & (col < n_expert)]
            if valid.size == 0:
                continue
            bc = np.bincount(valid, minlength=n_expert)
            counts[il] += bc
            # Rank-1 expert contributes most routing mass; give decaying rank weight
            rank_scores[il] += bc * float(rec_n_used - r)

    return counts, rank_scores, total_events


def copy_field_to_writer(writer, key: str, field, gguf_mod, override_val=None) -> None:
    """Copy a GGUFReader field cleanly to a GGUFWriter."""
    val = field.contents() if override_val is None else override_val
    vt = field.types[0]
    GVT = gguf_mod.GGUFValueType
    if vt == GVT.UINT8:
        writer.add_uint8(key, int(val))
    elif vt == GVT.INT8:
        writer.add_int8(key, int(val))
    elif vt == GVT.UINT16:
        writer.add_uint16(key, int(val))
    elif vt == GVT.INT16:
        writer.add_int16(key, int(val))
    elif vt == GVT.UINT32:
        writer.add_uint32(key, int(val))
    elif vt == GVT.INT32:
        writer.add_int32(key, int(val))
    elif vt == GVT.FLOAT32:
        writer.add_float32(key, float(val))
    elif vt == GVT.BOOL:
        writer.add_bool(key, bool(val))
    elif vt == GVT.STRING:
        writer.add_string(key, str(val))
    elif vt == GVT.UINT64:
        writer.add_uint64(key, int(val))
    elif vt == GVT.INT64:
        writer.add_int64(key, int(val))
    elif vt == GVT.FLOAT64:
        writer.add_float64(key, float(val))
    elif vt == GVT.ARRAY:
        writer.add_array(key, val)
    else:
        raise ValueError(f"Unsupported GGUFValueType {vt} for {key}")


def carve_gguf(
    src_path: Path,
    out_path: Path,
    scores: np.ndarray,
    keep_k: int,
    gguf_mod,
) -> dict:
    t0 = time.time()
    reader = gguf_mod.GGUFReader(str(src_path), mode="r")
    arch = str(reader.fields["general.architecture"].contents())
    n_layer = int(reader.fields[f"{arch}.block_count"].contents())
    n_expert = int(reader.fields[f"{arch}.expert_count"].contents())
    assert 1 <= keep_k <= n_expert, f"Invalid keep_k={keep_k} vs n_expert={n_expert}"

    # Determine surviving expert indices per layer (sorted ascending to preserve memory locality)
    keep_indices = {}
    cov_list = []
    for il in range(n_layer):
        sc = scores[il]
        top_idx = np.argsort(-sc, kind="stable")[:keep_k]
        keep_indices[il] = np.sort(top_idx)
        tot = float(sc.sum())
        cov_list.append(float(sc[top_idx].sum()) / tot if tot > 0 else 1.0)

    writer = gguf_mod.GGUFWriter(str(out_path), arch=arch, use_temp_file=False)

    # Copy all metadata KV fields (skip GGUF internal header keys)
    skip_keys = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    exp_count_key = f"{arch}.expert_count"
    for k, field in reader.fields.items():
        if k in skip_keys:
            continue
        if k == exp_count_key:
            copy_field_to_writer(writer, k, field, gguf_mod, override_val=keep_k)
        elif k == "general.name":
            copy_field_to_writer(writer, k, field, gguf_mod, override_val=f"{field.contents()} DomainCarve-{keep_k}E")
        else:
            copy_field_to_writer(writer, k, field, gguf_mod)

    # Slice MoE expert tensors along their outer expert dimension (raw bytes preserved bit-exact!)
    n_sliced = 0
    for t in reader.tensors:
        name = t.name
        raw = t.data  # numpy memmap / ndarray of raw bytes or typed elements
        # GGUFReader pads t.shape to 4 dims with trailing 1s; strip trailing 1s to get logical rank
        ggml_shape = [int(x) for x in t.shape]
        while len(ggml_shape) > 1 and ggml_shape[-1] == 1:
            ggml_shape.pop()
        is_exp_3d = (
            ".ffn_" in name
            and "_exps." in name
            and len(ggml_shape) == 3
            and ggml_shape[2] == n_expert
        )
        is_router_2d = (
            name.endswith(".ffn_gate_inp.weight")
            or name.endswith(".ffn_gate_inp.bias")
            or name.endswith(".ffn_gate_inp_shexp.weight")
        ) and (
            (len(ggml_shape) == 2 and ggml_shape[1] == n_expert)
            or (len(ggml_shape) == 1 and ggml_shape[0] == n_expert)
        )

        if is_exp_3d or is_router_2d:
            il = int(name.split(".")[1])
            idx = keep_indices[il]
            # Find the expert axis in raw (leading 1s may be present for 4D-padded GGUF tensors)
            exp_axis = 0
            while exp_axis < raw.ndim and raw.shape[exp_axis] == 1:
                exp_axis += 1
            assert raw.shape[exp_axis] == n_expert, f"Unexpected shape {raw.shape} for {name}"
            sliced = np.ascontiguousarray(np.take(raw, idx, axis=exp_axis))
            writer.add_tensor(name, sliced, raw_dtype=t.tensor_type)
            n_sliced += 1
        else:
            writer.add_tensor(name, raw, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()

    sz_gib = out_path.stat().st_size / (1024 ** 3)
    dt = time.time() - t0
    mean_cov = float(np.mean(cov_list)) * 100.0
    min_cov = float(np.min(cov_list)) * 100.0
    print(
        f"  [Carve {keep_k:3d}/{n_expert}] {out_path.name}: {sz_gib:.2f} GiB | "
        f"sliced={n_sliced} tensors | calib_mass_cov={mean_cov:.2f}% (min_layer={min_cov:.2f}%) | {dt:.1f}s",
        flush=True,
    )
    return {
        "keep_experts": keep_k,
        "orig_experts": n_expert,
        "size_gib": round(sz_gib, 3),
        "mean_calib_cov_pct": round(mean_cov, 2),
        "min_layer_cov_pct": round(min_cov, 2),
        "path": str(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--src-gguf", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--imatrix", default="")
    ap.add_argument("--imatrix-alpha", type=float, default=0.05, help="Small tie-breaker blend with imatrix energy")
    ap.add_argument("--keep-experts", default="96,80,64,48")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--score-mode", choices=["rank", "count"], default="rank")
    args = ap.parse_args()

    sys.path.insert(0, args.gguf_py)
    import gguf

    counts, rank_scores, total_events = parse_mct1_trace(Path(args.trace))
    n_layer, n_expert = counts.shape
    print(
        f"Parsed trace {args.trace}: {n_layer} layers x {n_expert} experts, "
        f"{total_events:,} token-layer routing events ({total_events // max(1, n_layer):,} tokens)",
        flush=True,
    )
    scores = rank_scores.copy() if args.score_mode == "rank" else counts.astype(np.float64)

    # Optional tiny imatrix tie-breaker for never-seen experts
    if args.imatrix and Path(args.imatrix).exists() and args.imatrix_alpha > 0:
        im_r = gguf.GGUFReader(args.imatrix, mode="r")
        im_map = {t.name: np.array(t.data, dtype=np.float64) for t in im_r.tensors}
        for il in range(n_layer):
            hd = im_map.get(f"blk.{il}.ffn_down_exps.weight.in_sum2")
            if hd is not None and hd.size % n_expert == 0:
                en = hd.reshape(n_expert, -1).sum(axis=1)
                en_norm = en / (en.sum() + 1e-12)
                sc_norm = scores[il] / (scores[il].sum() + 1e-12)
                scores[il] = (1.0 - args.imatrix_alpha) * sc_norm + args.imatrix_alpha * en_norm

    # Print Zipf concentration diagnostic across all layers!
    print("\n=== Held-Out Coding+Math Zipf Expert Coverage ===", flush=True)
    for k in [112, 96, 80, 64, 48, 32]:
        if k <= n_expert:
            covs = [np.sort(counts[il])[::-1][:k].sum() / max(1, counts[il].sum()) for il in range(n_layer)]
            rcovs = [np.sort(rank_scores[il])[::-1][:k].sum() / max(1e-12, rank_scores[il].sum()) for il in range(n_layer)]
            print(
                f"  Top-{k:3d}/{n_expert} ({100*k/n_expert:5.1f}%): "
                f"raw_hit_cov={100*np.mean(covs):5.2f}% (min={100*np.min(covs):5.2f}%) | "
                f"rank_weighted_cov={100*np.mean(rcovs):5.2f}%",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(args.src_gguf)
    stem = src_path.stem

    summary = []
    for k_str in args.keep_experts.split(","):
        k = int(k_str.strip())
        out_path = out_dir / f"{stem}-Carve{k}E.gguf"
        summary.append(carve_gguf(src_path, out_path, scores, k, gguf))

    import json
    (out_dir / "carve_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
