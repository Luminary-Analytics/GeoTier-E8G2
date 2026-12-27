#!/usr/bin/env python3
"""
GeoTier-DomainCarve: Zero-Requantization, Bit-Exact Static MoE Expert Carver for Single-File
AND Multi-Split GGUF Models (Qwen3-MoE, Kimi-K3.1-Pro 16-split 2.8T, DeepSeek, Mixtral, etc.).

Supports:
  - Native GGML_TYPE_E8RM13, GGML_TYPE_E8G2, Q2_K, Q4_K_M, Q8_0, MXFP4, F16, F32 — ANY quant type!
  - Single-file GGUFs AND multi-split GGUFs (auto-detects `*-00001-of-00016.gguf` and carves all
    splits in parallel across `--workers` processes, preserving exact `split.*` metadata!).
  - Slices ALL expert-axis tensors per MoE layer bit-exact:
      * `blk.L.ffn_gate_exps.weight` / `ffn_up_exps.weight` / `ffn_down_exps.weight`
      * `blk.L.ffn_gate_inp.weight` / `ffn_gate_inp.bias`
      * `blk.L.exp_probs_b.bias` (Kimi-K3.1-Pro / DeepSeek auxiliary-loss-free router bias!)
  - Updates `<arch>.expert_count = E_keep` in split 0 metadata.
  - Zero dequantization, zero re-quantization, zero weight averaging!

Usage (Single-file or Multi-split — pass split 00001 for multi-split!):
    python3 carve_moe_gguf.py \
      --gguf-py /root/GeoTier-E8G2/llama-cpp-e8g2/gguf-py \
      --src-gguf /root/kimi_e8rm13/Kimi-K3.1-Pro-E8RM13-00001-of-00016.gguf \
      --trace /tmp/kimi_coding_trace.bin \
      --keep-experts 384 \
      --out-dir /root/kimi_e8rm13_coder \
      --workers 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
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


def _carve_one_split(
    gguf_py: str,
    src_file: str,
    out_file: str,
    arch: str,
    n_expert: int,
    keep_k: int,
    keep_indices: dict[int, np.ndarray],
    is_split_zero: bool,
) -> tuple[str, int, int]:
    """Carve a single GGUF file (either standalone or one shard of a multi-split GGUF)."""
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    import gguf as gguf_mod

    reader = gguf_mod.GGUFReader(src_file, mode="r")
    # For splits 1..N-1 (no general.architecture in KV), pass arch="" so GGUFWriter doesn't inject extra arch KV
    has_arch = "general.architecture" in reader.fields
    writer = gguf_mod.GGUFWriter(out_file, arch=(arch if has_arch else ""), use_temp_file=False)
    if not has_arch:
        # Remove empty general.architecture if GGUFWriter added one
        if isinstance(writer.kv_data, list):
            for kv in writer.kv_data:
                kv.pop("general.architecture", None)
        else:
            writer.kv_data.pop("general.architecture", None)

    skip_keys = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    exp_count_key = f"{arch}.expert_count"
    for k, field in reader.fields.items():
        if k in skip_keys:
            continue
        if is_split_zero and k == exp_count_key:
            copy_field_to_writer(writer, k, field, gguf_mod, override_val=keep_k)
        elif is_split_zero and k == "general.name":
            copy_field_to_writer(writer, k, field, gguf_mod, override_val=f"{field.contents()} DomainCarve-{keep_k}E")
        else:
            copy_field_to_writer(writer, k, field, gguf_mod)

    n_sliced = 0
    for t in reader.tensors:
        name = t.name
        raw = t.data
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
            or name.endswith(".exp_probs_b.bias")
            or name.endswith(".ffn_exp_probs_b.bias")
        ) and (
            (len(ggml_shape) == 2 and ggml_shape[1] == n_expert)
            or (len(ggml_shape) == 1 and ggml_shape[0] == n_expert)
        )

        if is_exp_3d or is_router_2d:
            il = int(name.split(".")[1])
            idx = keep_indices[il]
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

    sz_bytes = Path(out_file).stat().st_size
    return out_file, sz_bytes, n_sliced


def discover_splits(src_path: Path) -> list[Path]:
    """If src_path matches *-00001-of-NNNNN.gguf, return all NNNNN splits in order; else [src_path]."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", src_path.name)
    if not m:
        return [src_path]
    prefix, _idx, total_s = m.group(1), int(m.group(2)), int(m.group(3))
    splits = [src_path.parent / f"{prefix}-{i:05d}-of-{total_s:05d}.gguf" for i in range(1, total_s + 1)]
    for sp in splits:
        if not sp.exists():
            raise FileNotFoundError(f"Missing split shard: {sp}")
    return splits


def carve_model(
    gguf_py: str,
    src_path: Path,
    out_dir: Path,
    out_prefix: str | None,
    scores: np.ndarray,
    keep_k: int,
    workers: int,
    gguf_mod,
) -> dict:
    t0 = time.time()
    splits = discover_splits(src_path)
    reader0 = gguf_mod.GGUFReader(str(splits[0]), mode="r")
    arch = str(reader0.fields["general.architecture"].contents())
    n_layer = int(reader0.fields[f"{arch}.block_count"].contents())
    n_expert = int(reader0.fields[f"{arch}.expert_count"].contents())
    assert 1 <= keep_k <= n_expert, f"Invalid keep_k={keep_k} vs n_expert={n_expert}"

    keep_indices: dict[int, np.ndarray] = {}
    cov_list = []
    for il in range(n_layer):
        sc = scores[il]
        tot = float(sc.sum())
        if tot > 0:
            top_idx = np.argsort(-sc, kind="stable")[:keep_k]
            keep_indices[il] = np.sort(top_idx)
            cov_list.append(float(sc[top_idx].sum()) / tot)
        else:
            # Dense layer (e.g. Kimi blk.0) or unvisited layer
            keep_indices[il] = np.arange(keep_k, dtype=np.int64)

    out_dir.mkdir(parents=True, exist_ok=True)
    n_splits = len(splits)
    if n_splits == 1:
        stem = out_prefix or f"{src_path.stem}-Carve{keep_k}E"
        out_files = [out_dir / f"{stem}.gguf"]
    else:
        m = re.match(r"^(.*)-\d{5}-of-\d{5}\.gguf$", splits[0].name)
        base_prefix = out_prefix or f"{m.group(1)}-Carve{keep_k}E"
        out_files = [out_dir / f"{base_prefix}-{i:05d}-of-{n_splits:05d}.gguf" for i in range(1, n_splits + 1)]

    total_bytes = 0
    total_sliced = 0
    if n_splits == 1 or workers <= 1:
        for i, (sf, of) in enumerate(zip(splits, out_files)):
            _, sz, ns = _carve_one_split(gguf_py, str(sf), str(of), arch, n_expert, keep_k, keep_indices, i == 0)
            total_bytes += sz
            total_sliced += ns
            if n_splits > 1:
                print(f"    split {i+1:02d}/{n_splits:02d}: {sz/1e9:.2f} GB (sliced={ns})", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, n_splits)) as ex:
            futs = [
                ex.submit(_carve_one_split, gguf_py, str(sf), str(of), arch, n_expert, keep_k, keep_indices, i == 0)
                for i, (sf, of) in enumerate(zip(splits, out_files))
            ]
            for i, fut in enumerate(futs):
                of_s, sz, ns = fut.result()
                total_bytes += sz
                total_sliced += ns
                print(f"    split {i+1:02d}/{n_splits:02d}: {Path(of_s).name} -> {sz/1e9:.2f} GB (sliced={ns})", flush=True)

    sz_gb = total_bytes / 1e9
    sz_gib = total_bytes / (1024 ** 3)
    dt = time.time() - t0
    mean_cov = float(np.mean(cov_list)) * 100.0 if cov_list else 100.0
    min_cov = float(np.min(cov_list)) * 100.0 if cov_list else 100.0
    print(
        f"  [Carve {keep_k:3d}/{n_expert}] {out_files[0].name} ({n_splits} split(s)): "
        f"{sz_gb:.2f} GB ({sz_gib:.2f} GiB) | sliced={total_sliced} tensors | "
        f"calib_mass_cov={mean_cov:.2f}% (min_layer={min_cov:.2f}%) | {dt:.1f}s",
        flush=True,
    )
    return {
        "keep_experts": keep_k,
        "orig_experts": n_expert,
        "n_splits": n_splits,
        "size_gb": round(sz_gb, 3),
        "size_gib": round(sz_gib, 3),
        "sliced_tensors": total_sliced,
        "mean_calib_cov_pct": round(mean_cov, 2),
        "min_layer_cov_pct": round(min_cov, 2),
        "first_split": str(out_files[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--src-gguf", required=True, help="Path to GGUF (or split 00001-of-NNNNN for multi-split)")
    ap.add_argument("--trace", default="", help="Path to LLAMA_MOE_CACHE_TRACE MCT1 binary (optional if --energy-json is given)")
    ap.add_argument("--energy-json", default="", help="Path to expert_energy.json from apply_geotier_hessian_dump.py (output L2 norm ||y_e||^2)")
    ap.add_argument("--energy-weight", type=float, default=0.5, help="Blend weight for output L2 energy vs MCT1 rank score (default 0.5)")
    ap.add_argument("--imatrix", default="")
    ap.add_argument("--imatrix-alpha", type=float, default=0.05)
    ap.add_argument("--keep-experts", default="96,80,64,48", help="Comma-separated keep counts (or 'auto:0.96' to pick target coverage)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score-mode", choices=["rank", "count"], default="rank")
    ap.add_argument("--analyze-only", action="store_true", help="Only print Zipf coverage table without writing GGUFs")
    args = ap.parse_args()

    sys.path.insert(0, args.gguf_py)
    import gguf

    if args.trace and Path(args.trace).exists():
        counts, rank_scores, total_events = parse_mct1_trace(Path(args.trace))
        n_layer, n_expert = counts.shape
        active_layers = [il for il in range(n_layer) if counts[il].sum() > 0]
        print(
            f"Parsed trace {args.trace}: {n_layer} layers ({len(active_layers)} MoE active) x {n_expert} experts, "
            f"{total_events:,} token-layer events ({total_events // max(1, len(active_layers)):,} tokens)",
            flush=True,
        )
        scores = rank_scores.copy() if args.score_mode == "rank" else counts.astype(np.float64)
    elif args.energy_json and Path(args.energy_json).exists():
        ee_raw = json.loads(Path(args.energy_json).read_text(encoding="utf-8"))
        max_il = max(int(k) for k in ee_raw.keys())
        n_layer = max_il + 1
        n_expert = max(len(v["counts"]) for v in ee_raw.values())
        counts = np.zeros((n_layer, n_expert), dtype=np.int64)
        rank_scores = np.zeros((n_layer, n_expert), dtype=np.float64)
        for il_s, obj in ee_raw.items():
            il = int(il_s)
            counts[il, : len(obj["counts"])] = np.array(obj["counts"], dtype=np.int64)
            rank_scores[il, : len(obj["energy"])] = np.array(obj["energy"], dtype=np.float64)
        active_layers = [il for il in range(n_layer) if counts[il].sum() > 0]
        scores = rank_scores.copy()
        print(
            f"Loaded activation-weighted output L2 energy {args.energy_json}: "
            f"{n_layer} layers ({len(active_layers)} MoE active) x {n_expert} experts",
            flush=True,
        )
    else:
        raise ValueError("Must supply --trace <MCT1.bin> and/or --energy-json <expert_energy.json>")

    # Blend GeoTier v13.5 output L2 energy ||y_e||^2 when BOTH --trace and --energy-json are supplied!
    if args.trace and args.energy_json and Path(args.energy_json).exists() and args.energy_weight > 0:
        ee_raw = json.loads(Path(args.energy_json).read_text(encoding="utf-8"))
        ew = max(0.0, min(1.0, float(args.energy_weight)))
        n_blended = 0
        for il_s, obj in ee_raw.items():
            il = int(il_s)
            if 0 <= il < n_layer and len(obj["energy"]) == n_expert:
                en = np.array(obj["energy"], dtype=np.float64)
                en_sum = float(en.sum())
                sc_sum = float(scores[il].sum())
                if en_sum > 0 and sc_sum > 0:
                    scores[il] = (1.0 - ew) * (scores[il] / sc_sum) + ew * (en / en_sum)
                    n_blended += 1
        print(f"Blended output L2 energy (weight={ew:.2f}) across {n_blended} MoE layers!", flush=True)

    if args.imatrix and Path(args.imatrix).exists() and args.imatrix_alpha > 0:
        im_r = gguf.GGUFReader(args.imatrix, mode="r")
        im_map = {t.name: np.array(t.data, dtype=np.float64) for t in im_r.tensors}
        for il in active_layers:
            hd = im_map.get(f"blk.{il}.ffn_down_exps.weight.in_sum2")
            if hd is not None and hd.size % n_expert == 0:
                en = hd.reshape(n_expert, -1).sum(axis=1)
                en_norm = en / (en.sum() + 1e-12)
                sc_norm = scores[il] / (scores[il].sum() + 1e-12)
                scores[il] = (1.0 - args.imatrix_alpha) * sc_norm + args.imatrix_alpha * en_norm

    print("\n=== Held-Out Coding+Math Zipf Expert Coverage ===", flush=True)
    probe_ks = sorted(set([
        int(round(n_expert * f)) for f in (0.875, 0.75, 0.625, 0.50, 0.4375, 0.375, 0.3125, 0.25, 0.1875)
        if int(round(n_expert * f)) >= 16
    ]), reverse=True)
    cov_by_k = {}
    for k in probe_ks:
        covs = [np.sort(counts[il])[::-1][:k].sum() / max(1, counts[il].sum()) for il in active_layers]
        rcovs = [np.sort(rank_scores[il])[::-1][:k].sum() / max(1e-12, rank_scores[il].sum()) for il in active_layers]
        cov_by_k[k] = float(np.mean(rcovs))
        print(
            f"  Top-{k:3d}/{n_expert} ({100*k/n_expert:5.1f}%): "
            f"raw_hit_cov={100*np.mean(covs):5.2f}% (min={100*np.min(covs):5.2f}%) | "
            f"rank_weighted_cov={100*np.mean(rcovs):5.2f}% (min={100*np.min(rcovs):5.2f}%)",
            flush=True,
        )

    if args.analyze_only:
        return

    keep_list: list[int] = []
    for tok in args.keep_experts.split(","):
        tok = tok.strip()
        if tok.startswith("auto:"):
            target = float(tok.split(":", 1)[1])
            # Pick smallest multiple of 16 achieving >= target mean rank-weighted coverage
            chosen = n_expert
            for k in range(32, n_expert + 1, 16):
                rcovs = [np.sort(rank_scores[il])[::-1][:k].sum() / max(1e-12, rank_scores[il].sum()) for il in active_layers]
                if float(np.mean(rcovs)) >= target:
                    chosen = k
                    break
            print(f"\n[auto:{target:.2f}] Selected keep_experts = {chosen}/{n_expert} ({100*chosen/n_expert:.1f}%)", flush=True)
            keep_list.append(chosen)
        else:
            keep_list.append(int(tok))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for k in keep_list:
        summary.append(carve_model(args.gguf_py, Path(args.src_gguf), out_dir, args.out_prefix, scores, k, args.workers, gguf))

    (out_dir / "carve_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
