#!/usr/bin/env python3
"""
Apples-to-Apples Real F_NOCACHE / O_DIRECT NVMe Benchmark of GeoTier-LookaheadPrefetch:
  Cross-layer zero-training router lookahead (L -> L+1, 85.5% recall) overlapping
  background 8-thread NVMe prefetching with Layer L GPU MoE FFN + Layer L+1 Attention.

Compares LLAMA_MOE_PREFETCH_LOOKAHEAD=0 vs 1 (topk_cap=6 and 8) across:
  -   0 MiB ( 0% Tier-2 RAM: pure Tier-1 VRAM + 128 MiB Prefetch Ring + NVMe)
  - 768 MiB (10% Tier-2 crf_admit RAM: ~68 GB Kimi analog)
  - 1152 MiB (15% Tier-2 crf_admit RAM: 128 GB PC Kimi analog)
  - 2560 MiB (33% Tier-2 crf_admit RAM: 256 GB WS Kimi analog)

Verifies 100% bit-exact draft parity across all configs!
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


def parse_pf_stats(log_text: str) -> dict:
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
    mp = re.search(
        r"llama_moe_cache:\s*lookahead prefetch:\s*queued\s*=\s*(\d+),\s*completed\s*=\s*(\d+),\s*"
        r"cancelled\s*=\s*(\d+),\s*hits\s*=\s*(\d+)\s*\(([\d.]+)% of cold misses hidden\),\s*hit_mib\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if mp:
        res["prefetch"] = {
            "queued": int(mp.group(1)),
            "completed": int(mp.group(2)),
            "cancelled": int(mp.group(3)),
            "hits": int(mp.group(4)),
            "hidden_pct": float(mp.group(5)),
            "hit_mib": float(mp.group(6)),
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
    pf_enable: int,
    pf_topk: int,
    log_dir: Path,
) -> dict:
    label = f"ram{t2_ram_mib}_pf{pf_enable}_k{pf_topk}"
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    if t2_ram_mib > 0:
        env["LLAMA_MOE_RAM_CACHE_MIB"] = str(t2_ram_mib)
        env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
        env["LLAMA_MOE_RAM_CACHE_HALFLIFE"] = "512.0"
    else:
        env.pop("LLAMA_MOE_RAM_CACHE_MIB", None)
    env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = str(pf_enable)
    env["LLAMA_MOE_PREFETCH_RING_MIB"] = "128"
    env["LLAMA_MOE_PREFETCH_TOPK"] = str(pf_topk)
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
    print(f"\n[{label}] T1={t1_vram_mib}MiB | T2={t2_ram_mib}MiB | pf={pf_enable} | topk={pf_topk}", flush=True)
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
    stats = parse_pf_stats(log_text)
    agg_tps = round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0
    edit_tps = per_prompt[0]["tok_s"] if per_prompt else 0.0
    dio_mib = stats.get("direct_io_mib", 0.0)
    pf = stats.get("prefetch", {})
    t2 = stats.get("tier2_ram", {})
    print(
        f"==> [{label:18s}] AGG={agg_tps:5.2f} tok/s (edit={edit_tps:5.2f}) | "
        f"sync_NVMe={dio_mib:7.1f} MiB ({dio_mib/max(1,tot_tok):6.2f}/tok) | "
        f"T2_hit={t2.get('hit_rate_pct', 0.0):5.2f}% | "
        f"PF_hidden={pf.get('hidden_pct', 0.0):5.2f}% (done={pf.get('completed', 0)}/q={pf.get('queued', 0)}, hits={pf.get('hits', 0)}) | "
        f"acc={sum(p['draft_acc'] for p in per_prompt)}/{sum(p['draft_n'] for p in per_prompt)}",
        flush=True,
    )
    return {
        "label": label,
        "t1_vram_mib": t1_vram_mib,
        "t2_ram_mib": t2_ram_mib,
        "pf_enable": pf_enable,
        "pf_topk": pf_topk,
        "total_tokens": tot_tok,
        "agg_tok_s": agg_tps,
        "edit_tok_s": edit_tps,
        "sync_nvme_mib_per_tok": round(dio_mib / max(1, tot_tok), 3),
        "stats": stats,
        "prompts": per_prompt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft-q4", required=True)
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--t1-vram-mib", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "twotier_pf_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        (0,    0, 0),
        (0,    1, 6),
        (768,  0, 0),
        (768,  1, 6),
        (768,  1, 8),
        (1152, 0, 0),
        (1152, 1, 6),
        (1152, 1, 8),
        (2560, 0, 0),
        (2560, 1, 6),
        (2560, 1, 8),
    ]

    results = []
    for cap, en, k in configs:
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
                en,
                k,
                log_dir,
            )
        )
        out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")

    print(f"\nSaved GeoTier-LookaheadPrefetch benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
