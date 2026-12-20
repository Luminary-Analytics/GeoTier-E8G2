#!/usr/bin/env python3
"""
Apples-to-Apples Real F_NOCACHE / O_DIRECT NVMe Benchmark of GeoTier-CacheConsensus
(Tier-Aware Asymmetric MoE Routing) on Qwen3-30B-A3B-PGD-E8G2-AttnQ4K.gguf.

Measures:
  - Baseline BatchConsensus (v7.1 champion): p_cold=0.60, p_shared=0.95, min_k=2
  - Aggressive BatchConsensus (no cache rescue): p_cold=0.45, p_shared=0.95, min_k=1
  - GeoTier-CacheConsensus: p_cold in {0.35, 0.45, 0.50, 0.60} with FREE zero-NVMe
    rescue of Tier-1 GPU VRAM (p_vram=0.98) and Tier-2 Host RAM (p_ram=0.95) experts!
  - Tested at BOTH T2=1152 MiB (15% RAM, 128 GB Kimi PC analog) and T2=2560 MiB (33% RAM),
    with LookaheadPrefetch enabled (pf=1) and real F_NOCACHE NVMe!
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


def parse_cc_stats(log_text: str) -> dict:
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
    mc = re.search(
        r"llama_moe_cache:\s*cache-consensus:\s*core\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"batch_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"vram_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"ram_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"pruned\s*=\s*(\d+)\s*\(([\d.]+)%\)",
        log_text,
    )
    if mc:
        res["cache_consensus"] = {
            "core": int(mc.group(1)),
            "core_pct": float(mc.group(2)),
            "batch_rescued": int(mc.group(3)),
            "batch_pct": float(mc.group(4)),
            "vram_rescued": int(mc.group(5)),
            "vram_pct": float(mc.group(6)),
            "ram_rescued": int(mc.group(7)),
            "ram_pct": float(mc.group(8)),
            "pruned": int(mc.group(9)),
            "pruned_pct": float(mc.group(10)),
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
    label: str,
    p_cold: float,
    p_shared: float,
    p_vram: float,
    p_ram: float,
    min_k: int,
    pf_enable: int,
    log_dir: Path,
) -> dict:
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
    env["LLAMA_MOE_PREFETCH_TOPK"] = "8"
    env["LLAMA_MOE_NUCLEUS_P"] = str(p_cold)
    env["LLAMA_MOE_P_SHARED"] = str(p_shared)
    env["LLAMA_MOE_NUCLEUS_MIN_K"] = str(min_k)
    if p_vram > 0.0:
        env["LLAMA_MOE_P_VRAM"] = str(p_vram)
    else:
        env.pop("LLAMA_MOE_P_VRAM", None)
    if p_ram > 0.0:
        env["LLAMA_MOE_P_RAM"] = str(p_ram)
    else:
        env.pop("LLAMA_MOE_P_RAM", None)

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
    print(
        f"\n[{label}] T1={t1_vram_mib}MiB T2={t2_ram_mib}MiB | "
        f"p_cold={p_cold} p_sh={p_shared} p_vram={p_vram} p_ram={p_ram} min_k={min_k} pf={pf_enable}",
        flush=True,
    )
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
    stats = parse_cc_stats(log_text)
    agg_tps = round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0
    edit_tps = per_prompt[0]["tok_s"] if per_prompt else 0.0
    dio_mib = stats.get("direct_io_mib", 0.0)
    cc = stats.get("cache_consensus", {})
    t2 = stats.get("tier2_ram", {})
    kept_pct = 100.0 - cc.get("pruned_pct", 0.0) if cc else 100.0
    print(
        f"==> [{label:24s}] AGG={agg_tps:5.2f} tok/s (edit={edit_tps:5.2f}) | "
        f"NVMe={dio_mib/max(1,tot_tok):5.2f} MiB/tok ({dio_mib:6.1f} MiB) | "
        f"T2_hit={t2.get('hit_rate_pct', 0.0):5.2f}% | "
        f"Kept={kept_pct:5.1f}% (core={cc.get('core_pct',0):4.1f}% batch={cc.get('batch_pct',0):4.1f}% "
        f"vram={cc.get('vram_pct',0):4.1f}% ram={cc.get('ram_pct',0):4.1f}%) | "
        f"acc={sum(p['draft_acc'] for p in per_prompt)}/{sum(p['draft_n'] for p in per_prompt)}",
        flush=True,
    )
    return {
        "label": label,
        "t1_vram_mib": t1_vram_mib,
        "t2_ram_mib": t2_ram_mib,
        "p_cold": p_cold,
        "p_shared": p_shared,
        "p_vram": p_vram,
        "p_ram": p_ram,
        "min_k": min_k,
        "pf_enable": pf_enable,
        "total_tokens": tot_tok,
        "agg_tok_s": agg_tps,
        "edit_tok_s": edit_tps,
        "sync_nvme_mib_per_tok": round(dio_mib / max(1, tot_tok), 3),
        "kept_expert_pct": round(kept_pct, 2),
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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "cache_consensus_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Sweep at 15% RAM (1152 MiB: 128 GB Kimi PC analog) and 33% RAM (2560 MiB: 256 GB WS analog)
    # Compare plain BatchConsensus vs GeoTier-CacheConsensus (free VRAM + RAM rescue)
    configs = [
        # (t2_mib, label,                  p_cold, p_sh, p_vram, p_ram, min_k, pf)
        (1152, "r15_bc_p60_mk2",           0.60, 0.95, 0.00, 0.00, 2, 1),
        (1152, "r15_cc_p60_mk2_vr98_r95",  0.60, 0.95, 0.98, 0.95, 2, 1),
        (1152, "r15_bc_p45_mk1",           0.45, 0.95, 0.00, 0.00, 1, 1),
        (1152, "r15_cc_p45_mk1_vr98_r95",  0.45, 0.95, 0.98, 0.95, 1, 1),
        (1152, "r15_cc_p50_mk1_vr98_r95",  0.50, 0.95, 0.98, 0.95, 1, 1),
        (1152, "r15_cc_p35_mk1_vr98_r95",  0.35, 0.95, 0.98, 0.95, 1, 1),
        (2560, "r33_bc_p60_mk2",           0.60, 0.95, 0.00, 0.00, 2, 1),
        (2560, "r33_cc_p45_mk1_vr98_r95",  0.45, 0.95, 0.98, 0.95, 1, 1),
        (2560, "r33_cc_p35_mk1_vr98_r95",  0.35, 0.95, 0.98, 0.95, 1, 1),
    ]

    results = []
    for t2_mib, label, pc, ps, pv, pr, mk, pf in configs:
        results.append(
            run_case(
                args.server, args.model, args.draft_q4, args.port, args.threads,
                args.max_tokens, args.t1_vram_mib, t2_mib, label,
                pc, ps, pv, pr, mk, pf, log_dir,
            )
        )
        out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")

    print(f"\nSaved GeoTier-CacheConsensus NVMe sweep -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
