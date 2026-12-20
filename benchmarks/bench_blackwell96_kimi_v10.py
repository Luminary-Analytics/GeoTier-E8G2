#!/usr/bin/env python3
"""
Live 1x NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 251 GB RAM, Bare-Metal Local NVMe)
2.8T Kimi-K3.1-Pro-E8RM13 (599.6 GB, 1.6875 bpw) v10.0 Shootout!

Apples-to-apples 6-turn coding workload against v8.0 E8G2 (727.3 GB):
  1. v10_rm13_cc45_n8_save       : Direct E8RM-13 vs E8G2 apples-to-apples (CC p=0.45, n_max=8) + saves HotPin v2 manifests
  2. v10_rm13_tm60_hpv2_n16      : Full v10.0 Champion (TargetMass 0.60 + HotPin v2 VRAM+RAM pre-warm + DSpark n_max=16)
  3. v10_rm13_cc35_hpv2_n16      : Peak Speed Mode (CC p_cold=0.35 + HotPin v2 VRAM+RAM pre-warm + DSpark n_max=16)
  4. v10_rm13_5090cap_96g_tm60   : Strict 32 GB RTX 5090 Cap (T1=1536 MiB, T2=96 GiB) + TargetMass 0.60 + HotPin v2
  5. v10_rm13_5090cap_96g_cc35   : Strict 32 GB RTX 5090 Cap (T1=1536 MiB, T2=96 GiB) + CC p_cold=0.35 + HotPin v2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from bench_blackwell96_kimi_v80 import (
    PROMPTS,
    parse_stats,
    post_completion,
    query_vram_mib,
    wait_healthy,
    wait_vram_clear,
)


def run_case(
    server: str,
    model: str,
    draft: str,
    port: int,
    threads: int,
    cfg: dict,
    log_dir: Path,
) -> dict:
    wait_vram_clear(90.0)
    label = cfg["label"]
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_NUCLEUS_P"] = str(cfg["p_cold"])
    env["LLAMA_MOE_P_SHARED"] = str(cfg.get("p_shared", 0.95))
    env["LLAMA_MOE_NUCLEUS_MIN_K"] = str(cfg.get("min_k", 1))
    env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = str(cfg.get("pf", 0))
    env["LLAMA_MOE_PREFETCH_DEPTH"] = "1"
    env["LLAMA_MOE_PREFETCH_RING_MIB"] = "256"
    env["LLAMA_MOE_IOURING"] = "1"
    env["LLAMA_MOE_RAM_CACHE_MIB"] = str(cfg["t2_mib"])
    env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
    env["LLAMA_MOE_RAM_CACHE_HALFLIFE"] = "512.0"
    env["LLAMA_MOE_RAM_CACHE_BLOCK_KIB"] = "2048"
    env["LLAMA_MOE_RAM_CACHE_PINNED"] = "1"
    env["LLAMA_MOE_RAM_CACHE_CHUNK_MIB"] = "4096"
    env["LLAMA_MOE_RAM_CACHE_ASYNC_INIT"] = "1"

    if cfg.get("target_mass", 0.0) > 0.0:
        env["LLAMA_MOE_TARGET_MASS"] = str(cfg["target_mass"])
    else:
        env.pop("LLAMA_MOE_TARGET_MASS", None)

    if cfg.get("p_vram", 0.0) > 0.0:
        env["LLAMA_MOE_P_VRAM"] = str(cfg["p_vram"])
    else:
        env.pop("LLAMA_MOE_P_VRAM", None)
    if cfg.get("p_ram", 0.0) > 0.0:
        env["LLAMA_MOE_P_RAM"] = str(cfg["p_ram"])
    else:
        env.pop("LLAMA_MOE_P_RAM", None)

    if cfg.get("manifest"):
        env["LLAMA_MOE_HOTPIN_MANIFEST"] = str(cfg["manifest"])
        env["LLAMA_MOE_VRAM_HOTPIN"] = "1" if cfg.get("vram_hotpin", True) else "0"
        if cfg.get("hotpin_max_mib"):
            env["LLAMA_MOE_HOTPIN_MAX_MIB"] = str(cfg["hotpin_max_mib"])
        else:
            env.pop("LLAMA_MOE_HOTPIN_MAX_MIB", None)
    else:
        env.pop("LLAMA_MOE_HOTPIN_MANIFEST", None)
        env.pop("LLAMA_MOE_VRAM_HOTPIN", None)

    cmd = [
        server,
        "-m", model,
        "-ngl", "99",
        "-ot", "exps=CPU",
        "-t", str(threads),
        "-c", "2048",
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--moe-cache-mib", str(cfg["t1_mib"]),
        "--spec-type", "ngram-mod",
        "--spec-type", "draft-dspark",
        "--spec-draft-model", draft,
        "--spec-draft-n-max", str(cfg["n_max"]),
        "--spec-draft-p-min", str(cfg.get("p_min", 0.55)),
        "-ngld", "99",
        "--verbose",
    ]

    log_path = log_dir / f"{label}.log"
    print(
        f"\n[{label}] T1={cfg['t1_mib']}MiB T2={cfg['t2_mib']}MiB | "
        f"tm={cfg.get('target_mass',0)} p={cfg['p_cold']}/{cfg.get('p_vram',0)}/{cfg.get('p_ram',0)} "
        f"n_max={cfg['n_max']} vhp={cfg.get('vram_hotpin',False)}",
        flush=True,
    )
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    prompts_out = []
    tot_tok = warm_tok = tot_dn = tot_da = vram_mib = 0
    tot_ms = warm_ms = load_s = 0.0
    try:
        load_s = wait_healthy(port, proc, timeout=480.0)
        vram_mib = query_vram_mib()
        print(f"  [{label}] Healthy in {load_s}s | VRAM={vram_mib} MiB", flush=True)
        for idx, (pid, ptxt, n_pred_req) in enumerate(PROMPTS):
            t0 = time.time()
            resp = post_completion(port, ptxt, n_pred_req)
            wall_s = round(time.time() - t0, 2)
            tim = resp.get("timings", {})
            pred_n = int(tim.get("predicted_n", 0))
            pred_ms = float(tim.get("predicted_ms", 0.0))
            tps = float(tim.get("predicted_per_second", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            tot_tok += pred_n
            tot_ms += pred_ms
            if idx >= 4:
                warm_tok += pred_n
                warm_ms += pred_ms
            tot_dn += dn
            tot_da += da
            vram_mib = max(vram_mib, query_vram_mib())
            prompts_out.append({
                "id": pid,
                "pred_n": pred_n,
                "pred_ms": round(pred_ms, 2),
                "decode_tok_s": round(tps, 3),
                "draft_n": dn,
                "draft_acc": da,
                "wall_s": wall_s,
                "text_sample": (resp.get("content") or "")[:240],
            })
            print(f"  [{label}] {pid:20s}: {pred_n:2d} tok | {tps:6.3f} tok/s | acc={da}/{dn} | wall={wall_s}s", flush=True)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)
        log_f.close()

    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    stats = parse_stats(log_text)
    m_vhp = re.search(r"geotier_vram_hotpin: pre-warmed ([^\n]+)", log_text)
    if m_vhp:
        stats["vram_hotpin_warm"] = m_vhp.group(1).strip()

    agg_tps = round(tot_tok / (tot_ms / 1000.0), 3) if tot_ms > 0 else 0.0
    warm_tps = round(warm_tok / (warm_ms / 1000.0), 3) if warm_ms > 0 else 0.0
    peak_tps = round(max((p["decode_tok_s"] for p in prompts_out), default=0.0), 3)
    t1_tps = prompts_out[0]["decode_tok_s"] if prompts_out else 0.0
    dio_gib = round(stats.get("direct_io_mib", 0.0) / 1024.0, 2)
    gib_tok = round(dio_gib / max(1, tot_tok), 3)
    t2 = stats.get("tier2_ram", {})

    print(
        f"==> [{label:28s}] AGG={agg_tps:6.3f} | WARM={warm_tps:6.3f} | PEAK={peak_tps:6.3f} | T1={t1_tps:6.3f} | "
        f"NVMe={dio_gib:6.1f}GiB ({gib_tok:.3f}/tok) | T2hit={t2.get('hit_rate_pct',0):5.2f}% | "
        f"VRAM={vram_mib}MiB | acc={tot_da}/{tot_dn} | boot={load_s}s",
        flush=True,
    )
    return {
        "label": label,
        "cfg": cfg,
        "boot_s": load_s,
        "vram_mib": vram_mib,
        "total_tokens": tot_tok,
        "agg_tok_s": agg_tps,
        "warm_tok_s": warm_tps,
        "peak_tok_s": peak_tps,
        "turn1_tok_s": t1_tps,
        "sync_nvme_gib": dio_gib,
        "sync_nvme_gib_per_tok": gib_tok,
        "draft_acc": f"{tot_da}/{tot_dn}",
        "stats": stats,
        "prompts": prompts_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--port", type=int, default=18960)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    hp_96g = "/tmp/kimi_e8rm13_hotpin_96g.bin"
    hp_5090 = "/tmp/kimi_e8rm13_hotpin_5090.bin"
    for p in (hp_96g, hp_96g + ".vram", hp_5090, hp_5090 + ".vram"):
        if os.path.exists(p):
            os.remove(p)

    configs = [
        # 1. Direct apples-to-apples vs v8.0 v80_cc_balanced_p45 (also saves HotPin v2 manifests for 96G Blackwell!)
        {
            "label": "v10_rm13_cc45_n8_save",
            "t1_mib": 61440, "t2_mib": 163840,
            "p_cold": 0.45, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "n_max": 8, "manifest": hp_96g, "vram_hotpin": True, "hotpin_max_mib": 65536,
        },
        # 2. Full v10.0 Champion: TargetMass 0.60 + HotPin v2 (60G VRAM + 64G RAM pre-warm) + DSpark n_max=16
        {
            "label": "v10_rm13_tm60_hpv2_n16",
            "t1_mib": 61440, "t2_mib": 163840,
            "target_mass": 0.60, "p_cold": 0.60, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "n_max": 16, "manifest": hp_96g, "vram_hotpin": True, "hotpin_max_mib": 65536,
        },
        # 3. Peak Speed Mode: CC p_cold=0.35 + HotPin v2 + DSpark n_max=16
        {
            "label": "v10_rm13_cc35_hpv2_n16",
            "t1_mib": 61440, "t2_mib": 163840,
            "p_cold": 0.35, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "n_max": 16, "manifest": hp_96g, "vram_hotpin": True, "hotpin_max_mib": 65536,
        },
        # 4. Strict 32 GB RTX 5090 Cap (31.5 GiB VRAM + 96 GiB RAM = 128 GB consumer PC) — TargetMass 0.60
        {
            "label": "v10_rm13_5090cap_96g_tm60",
            "t1_mib": 1536, "t2_mib": 98304,
            "target_mass": 0.60, "p_cold": 0.60, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "n_max": 16, "manifest": hp_5090, "vram_hotpin": True, "hotpin_max_mib": 32768,
        },
        # 5. Strict 32 GB RTX 5090 Cap — CC p_cold=0.35 + HotPin v2 (warmed from run #4!)
        {
            "label": "v10_rm13_5090cap_96g_cc35",
            "t1_mib": 1536, "t2_mib": 98304,
            "p_cold": 0.35, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "n_max": 16, "manifest": hp_5090, "vram_hotpin": True, "hotpin_max_mib": 32768,
        },
    ]

    results = []
    for cfg in configs:
        res = run_case(args.server, args.model, args.draft, args.port, args.threads, cfg, log_dir)
        results.append(res)
        Path(args.out).write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    print("\n=== ALL v10.0 KIMI-K3.1-PRO-E8RM13 BENCHMARKS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
