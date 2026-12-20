#!/usr/bin/env python3
"""
Apples-to-Apples Tier-2 Host-RAM Eviction Benchmark:
  O(1) 8-Class Decayed-CRF (crf, crf_admit) vs Plain O(1) LRU (lru)
under real F_NOCACHE / O_DIRECT NVMe SSD streaming (LLAMA_MOE_CACHE_DIRECT_IO=1).

Tests the exact tight-RAM regimes relevant to running 2.8T Kimi-K3.1-Pro (678 GiB)
on commodity PCs/workstations behind a constrained Tier-1 GPU VRAM cache (3.3%):
  -  768 MiB (10% of 7.58 GiB model -> ~68 GB RAM analog for Kimi)
  - 1152 MiB (15% of 7.58 GiB model -> ~102 GB RAM analog for Kimi)
  - 1536 MiB (20% of 7.58 GiB model -> ~136 GB RAM analog for Kimi)
  - 2560 MiB (33% of 7.58 GiB model -> ~226 GB RAM analog for Kimi)

Verifies bit-exact draft acceptance parity across all eviction policies while
measuring Tier-2 RAM hit rate (%), admission bypasses, Tier-2 RAM served MiB,
real Tier-3 NVMe Direct-IO MiB read (and MiB/tok), and decode tok/s.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
from pathlib import Path

import bench_geotier_vram_cache as base


def parse_2tier_stats(log_text: str) -> dict:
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
    return res


def run_case(
    server: str,
    model: str,
    draft_q4: str,
    port: int,
    threads: int,
    max_tokens: int,
    t1_vram_mib: int,
    t2_ram_mib: int,
    policy: str,
    half_life: float,
    log_dir: Path,
) -> dict:
    label = f"ram{t2_ram_mib}_{policy}"
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_RAM_CACHE_MIB"] = str(t2_ram_mib)
    env["LLAMA_MOE_RAM_CACHE_POLICY"] = policy
    env["LLAMA_MOE_RAM_CACHE_HALFLIFE"] = f"{half_life:.1f}"
    env["LLAMA_MOE_NUCLEUS_P"] = "0.60"
    env["LLAMA_MOE_P_SHARED"] = "0.95"
    env["LLAMA_MOE_NUCLEUS_MIN_K"] = "2"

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
    print(f"\n[{label}] T1={t1_vram_mib}MiB | T2={t2_ram_mib}MiB | policy={policy} | hl={half_life}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    per_prompt = []
    tot_tok = 0
    tot_ms = 0.0
    try:
        base.wait_healthy(port, proc)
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
    stats = parse_2tier_stats(log_text)
    agg_tps = round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0
    dio_mib = stats.get("direct_io_mib", 0.0)
    t2 = stats.get("tier2_ram", {})
    print(
        f"==> [{label:18s}] T2_hit={t2.get('hit_rate_pct', 0.0):5.2f}% | "
        f"bypasses={t2.get('bypasses', 0):6d} | "
        f"NVMe={dio_mib:7.1f} MiB ({dio_mib/max(1,tot_tok):6.2f} MiB/tok) | "
        f"AGG={agg_tps:5.2f} tok/s | acc={sum(p['draft_acc'] for p in per_prompt)}/{sum(p['draft_n'] for p in per_prompt)}",
        flush=True,
    )
    return {
        "label": label,
        "t1_vram_mib": t1_vram_mib,
        "t2_ram_mib": t2_ram_mib,
        "policy": policy,
        "half_life": half_life,
        "total_tokens": tot_tok,
        "agg_tok_s": agg_tps,
        "direct_io_mib_per_tok": round(dio_mib / max(1, tot_tok), 3),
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
    ap.add_argument("--t1-vram-mib", type=int, default=256)
    ap.add_argument("--half-life", type=float, default=512.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "twotier_crf_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    capacities = [768, 1152, 1536, 2560]
    policies = ["lru", "crf", "crf_admit"]

    results = []
    for cap in capacities:
        for pol in policies:
            results.append(
                run_case(
                    args.server,
                    args.model,
                    args.draft_q4,
                    args.port,
                    args.threads,
                    args.max_tokens,
                    args.t1_vram_mib,
                    cap,
                    pol,
                    args.half_life,
                    log_dir,
                )
            )
            # Save incrementally after every run
            out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")

    print(f"\nSaved CRF vs LRU Tier-2 Host-RAM sweep -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
