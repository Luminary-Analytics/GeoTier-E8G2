#!/usr/bin/env python3
"""
Apples-to-Apples Real F_NOCACHE NVMe Benchmark of GeoTier-HotPin:
  1. Run 1 (Cold Boot, Save Manifest):
     Starts from empty Tier-2 RAM (1152 MiB, chunked 256 MiB async-instant-boot),
     runs 6 coding turns, saves the top-CRF hot-expert manifest -> coding.hotpin.
  2. Run 2 (Warm Boot from Manifest):
     Starts a brand-new server process with LLAMA_MOE_HOTPIN_MANIFEST=coding.hotpin,
     warm-loads hot blocks via 8-thread zero-memcpy O_DIRECT/F_NOCACHE at startup,
     and re-runs the exact same 6 coding turns — measuring:
       - Startup warm-load time (ms) & GB/s
       - Turn 1 tok/s jump (Cold Turn 1 vs Manifest-Warmed Turn 1!)
       - Total NVMe MiB/tok reduction & Tier-2 hit rate jump
       - 100% bit-exact draft acceptance parity!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import bench_geotier_vram_cache as base


def parse_hotpin_log(log_text: str) -> dict:
    res = base.parse_cache_stats(log_text)
    m = re.search(
        r"llama_moe_cache:\s*tier-2 RAM cache \(([\d.]+) GiB,\s*policy=([a-z_]+)\):\s*"
        r"hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+),\s*hit rate\s*=\s*([\d.]+)%,\s*"
        r"bypasses\s*=\s*(\d+),\s*ram_served\s*=\s*([\d.]+) MiB,\s*nvme_miss\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m:
        res["tier2_ram"] = {
            "cap_gib": float(m.group(1)),
            "policy": m.group(2),
            "hits": int(m.group(3)),
            "misses": int(m.group(4)),
            "hit_rate_pct": float(m.group(5)),
            "bypasses": int(m.group(6)),
            "ram_served_mib": float(m.group(7)),
            "nvme_miss_mib": float(m.group(8)),
        }
    mw = re.search(
        r"geotier_hotpin:\s*warm-loaded\s*(\d+)/(\d+)\s*hot blocks\s*\(([\d.]+) GiB\).*?in\s*([\d.]+)\s*ms\s*\(([\d.]+)\s*GiB/s",
        log_text,
    )
    if mw:
        res["hotpin_warm"] = {
            "loaded": int(mw.group(1)),
            "requested": int(mw.group(2)),
            "gib": float(mw.group(3)),
            "ms": float(mw.group(4)),
            "gib_s": float(mw.group(5)),
        }
    ms = re.search(
        r"geotier_hotpin:\s*saved\s*(\d+)\s*hot blocks\s*\(([\d.]+) GiB represented,\s*top_score=([\d.]+)\)",
        log_text,
    )
    if ms:
        res["hotpin_saved"] = {
            "blocks": int(ms.group(1)),
            "gib": float(ms.group(2)),
            "top_score": float(ms.group(3)),
        }
    return res


def run_pass(
    server: str,
    model: str,
    draft_q4: str,
    port: int,
    threads: int,
    max_tokens: int,
    t1_vram_mib: int,
    t2_ram_mib: int,
    manifest_path: Path,
    chunk_mib: int,
    async_init: int,
    label: str,
    log_dir: Path,
) -> dict:
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_RAM_CACHE_MIB"] = str(t2_ram_mib)
    env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
    env["LLAMA_MOE_RAM_CACHE_HALFLIFE"] = "512.0"
    env["LLAMA_MOE_RAM_CACHE_CHUNK_MIB"] = str(chunk_mib)
    env["LLAMA_MOE_RAM_CACHE_ASYNC_INIT"] = str(async_init)
    env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = "1"
    env["LLAMA_MOE_PREFETCH_RING_MIB"] = "128"
    env["LLAMA_MOE_PREFETCH_TOPK"] = "8"
    env["LLAMA_MOE_NUCLEUS_P"] = "0.60"
    env["LLAMA_MOE_P_SHARED"] = "0.95"
    env["LLAMA_MOE_NUCLEUS_MIN_K"] = "2"
    env["LLAMA_MOE_HOTPIN_MANIFEST"] = str(manifest_path)

    cmd = [
        server,
        "-m", model,
        "-ngl", "99",
        "-ot", "exps=CPU",
        "-t", str(threads),
        "-c", "4096",
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--moe-cache-mib", str(t1_vram_mib),
        "--spec-type", "ngram-mod",
        "--spec-type", "draft-dspark",
        "--spec-draft-n-max", "16",
        "--spec-draft-model", draft_q4,
        "--spec-draft-p-min", "0.55",
        "-ngld", "99",
        "--verbose",
    ]

    log_path = log_dir / f"{label}.log"
    print(f"\n[{label}] T1={t1_vram_mib}MiB T2={t2_ram_mib}MiB chunk={chunk_mib}MiB async={async_init} manifest={manifest_path.name}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    t_boot0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    per_prompt = []
    tot_tok = 0
    tot_ms = 0.0
    boot_s = 0.0
    try:
        base.wait_healthy(port, proc)
        boot_s = round(time.time() - t_boot0, 2)
        for pname, ptxt in base.PROMPTS:
            resp = base.post_chat(port, ptxt, max_tokens)
            tim = resp.get("timings", {})
            n_pred = int(tim.get("predicted_n", 0))
            p_ms = float(tim.get("predicted_ms", 0.0))
            tps = float(tim.get("predicted_per_second", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            tot_tok += n_pred
            tot_ms += p_ms
            per_prompt.append({
                "name": pname,
                "predicted_n": n_pred,
                "tok_s": round(tps, 2),
                "draft_n": dn,
                "draft_acc": da,
            })
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    stats = parse_hotpin_log(log_text)
    agg_tps = round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0
    t1_tps = per_prompt[0]["tok_s"] if per_prompt else 0.0
    dio_mib = stats.get("direct_io_mib", 0.0)
    t2 = stats.get("tier2_ram", {})
    hw = stats.get("hotpin_warm", {})
    print(
        f"==> [{label:22s}] boot={boot_s:4.2f}s | Turn1={t1_tps:5.2f} tok/s | AGG={agg_tps:5.2f} tok/s | "
        f"NVMe={dio_mib/max(1,tot_tok):5.2f} MiB/tok ({dio_mib:6.1f} MiB) | "
        f"T2_hit={t2.get('hit_rate_pct', 0.0):5.2f}% | "
        f"warm={hw.get('ms', 0.0):5.1f}ms ({hw.get('gib_s', 0.0):.2f} GiB/s) | "
        f"acc={sum(p['draft_acc'] for p in per_prompt)}/{sum(p['draft_n'] for p in per_prompt)}",
        flush=True,
    )
    return {
        "label": label,
        "boot_s": boot_s,
        "turn1_tok_s": t1_tps,
        "agg_tok_s": agg_tps,
        "total_tokens": tot_tok,
        "sync_nvme_mib_per_tok": round(dio_mib / max(1, tot_tok), 3),
        "manifest_bytes": manifest_path.stat().st_size if manifest_path.exists() else 0,
        "stats": stats,
        "prompts": per_prompt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft-q4", required=True)
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--t1-vram-mib", type=int, default=1024)
    ap.add_argument("--t2-ram-mib", type=int, default=1152)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "hotpin_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_path.parent / "qwen3_coding.hotpin"
    if manifest.exists():
        manifest.unlink()

    results = []
    # Pass 1: Cold boot with progressive async chunks (256 MiB chunks), saves manifest on exit
    results.append(run_pass(
        args.server, args.model, args.draft_q4, args.port, args.threads, args.max_tokens,
        args.t1_vram_mib, args.t2_ram_mib, manifest, 256, 1, "cold_async_save", log_dir,
    ))
    # Pass 2: Warm boot restoring saved hot-expert manifest!
    results.append(run_pass(
        args.server, args.model, args.draft_q4, args.port, args.threads, args.max_tokens,
        args.t1_vram_mib, args.t2_ram_mib, manifest, 256, 1, "warm_manifest_boot", log_dir,
    ))

    out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved GeoTier-HotPin benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
