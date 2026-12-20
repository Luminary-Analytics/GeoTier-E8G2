#!/usr/bin/env python3
"""
Live 1x NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 188 GB Host RAM, Local NVMe)
2.8T Kimi-K3.1-Pro-E8G2 (727.3 GB) v7.1 Zero-Copy HugePage + 2 MiB Block Shootout!

Proves BOTH:
  (A) Strict RTX 5090 32 GB VRAM Cap (T1=1536 MiB) + High-RAM Zero-Copy HugePage 2 MiB crf_admit:
      - ram0 (same-host NVMe baseline)
      - ram96g  (96 GiB Tier-2 RAM = 128 GB consumer RTX 5090 PC regime!)
      - ram136g (136 GiB Tier-2 RAM = 192 GB workstation RTX 5090 regime!)
  (B) Full 96 GB Single-GPU Blackwell Workstation (T1=60 GiB VRAM + T2=136 GiB Zero-Copy HugePage RAM):
      - n_max=8  (exact apples-to-apples speculative horizon)
      - n_max=16 (2x speculative horizon for agentic coding!)

Runs 4 diverse coding turns + 2 warm steady-state turns (368 decode tokens total per config)
to measure BOTH cold-start AND warm steady-state agentic coding throughput!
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

PROMPTS = [
    (
        "code_dijkstra",
        "Write a concise Python function `dijkstra(graph, start)` using heapq that returns shortest distances:\n\n```python\nimport heapq\n\ndef dijkstra(graph, start):\n",
        48,
    ),
    (
        "code_edit_short",
        "Update this Python class by adding a `peek(self, key)` method and return the full updated code:\n\n```python\nclass RateLimiter:\n    def __init__(self, rate: float, cap: float):\n        self.rate, self.cap, self._b = rate, cap, {}\n    def allow(self, key: str, cost: float = 1.0) -> bool:\n        t = self._b.get(key, self.cap)\n        if t >= cost:\n            self._b[key] = t - cost\n            return True\n        return False\n```\n\nUpdated code:\n```python\nclass RateLimiter:\n",
        64,
    ),
    (
        "code_edit_ttl",
        "Now extend the exact same `RateLimiter` class to also support a `reset(self, key)` method and a `remaining(self, key)` helper. Return the full class:\n\n```python\nclass RateLimiter:\n    def __init__(self, rate: float, cap: float):\n        self.rate, self.cap, self._b = rate, cap, {}\n    def allow(self, key: str, cost: float = 1.0) -> bool:\n        t = self._b.get(key, self.cap)\n        if t >= cost:\n            self._b[key] = t - cost\n            return True\n        return False\n    def peek(self, key: str) -> float:\n        return self._b.get(key, self.cap)\n```\n\nUpdated code:\n```python\nclass RateLimiter:\n",
        64,
    ),
    (
        "code_edit_lru",
        "Update this Python `LRUCache` class by adding a `delete(self, key)` method and return the full updated code:\n\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, cap: int = 128):\n        self.cap = cap\n        self._d = OrderedDict()\n    def get(self, key):\n        if key not in self._d:\n            return None\n        self._d.move_to_end(key)\n        return self._d[key]\n    def put(self, key, val):\n        self._d[key] = val\n        self._d.move_to_end(key)\n        if len(self._d) > self.cap:\n            self._d.popitem(last=False)\n```\n\nUpdated code:\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n",
        64,
    ),
    # Warm steady-state coding turns (testing warmed Tier-1 VRAM + Tier-2 crf_admit RAM!)
    (
        "warm_edit_ratelimit",
        "Add a `clear_all(self)` method to this `RateLimiter` class and return the full updated code:\n\n```python\nclass RateLimiter:\n    def __init__(self, rate: float, cap: float):\n        self.rate, self.cap, self._b = rate, cap, {}\n    def allow(self, key: str, cost: float = 1.0) -> bool:\n        t = self._b.get(key, self.cap)\n        if t >= cost:\n            self._b[key] = t - cost\n            return True\n        return False\n    def peek(self, key: str) -> float:\n        return self._b.get(key, self.cap)\n```\n\nUpdated code:\n```python\nclass RateLimiter:\n",
        64,
    ),
    (
        "warm_edit_lru",
        "Add a `size(self) -> int` method to this `LRUCache` class and return the full updated code:\n\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, cap: int = 128):\n        self.cap = cap\n        self._d = OrderedDict()\n    def get(self, key):\n        if key not in self._d:\n            return None\n        self._d.move_to_end(key)\n        return self._d[key]\n    def put(self, key, val):\n        self._d[key] = val\n        self._d.move_to_end(key)\n        if len(self._d) > self.cap:\n            self._d.popitem(last=False)\n```\n\nUpdated code:\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n",
        64,
    ),
]


def query_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def wait_healthy(port: int, proc: subprocess.Popen, timeout: float = 300.0) -> float:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become healthy")


def post_completion(port: int, prompt: str, n_predict: int) -> dict:
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_stats(log_text: str) -> dict:
    out: dict = {}
    mi = re.search(r"geotier_ram_block_cache: initialized Tier-2 Host-RAM cache: (.+)", log_text)
    if mi:
        out["tier2_init"] = mi.group(1).strip()
    for bucket, pat in [
        ("small", r"llama_moe_cache:\s*ubatch\s*<=\s*8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+)\s*\((\d+) CPU\),\s*hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB"),
        ("large", r"llama_moe_cache:\s*ubatch\s*>\s*8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+)\s*\((\d+) CPU\),\s*hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB"),
    ]:
        m = re.search(pat, log_text)
        if m:
            out[bucket] = {
                "hits": int(m.group(1)),
                "misses": int(m.group(2)),
                "cpu_misses": int(m.group(3)),
                "hit_rate_pct": float(m.group(4)),
                "uploaded_mib": float(m.group(5)),
            }
    md = re.search(r"llama_moe_cache:\s*direct I/O:\s*([\d.]+) MiB read", log_text)
    if md:
        out["direct_io_mib"] = float(md.group(1))
    m2 = re.search(
        r"llama_moe_cache:\s*tier-2 RAM cache \(([\d.]+) GiB,\s*policy=([a-z_]+)\):\s*"
        r"hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+),\s*hit rate\s*=\s*([\d.]+)%,\s*"
        r"bypasses\s*=\s*(\d+),\s*ram_served\s*=\s*([\d.]+) MiB,\s*nvme_miss\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m2:
        out["tier2_ram"] = {
            "cap_gib": float(m2.group(1)),
            "policy": m2.group(2),
            "hits": int(m2.group(3)),
            "misses": int(m2.group(4)),
            "hit_rate_pct": float(m2.group(5)),
            "bypasses": int(m2.group(6)),
            "ram_served_mib": float(m2.group(7)),
            "nvme_miss_mib": float(m2.group(8)),
        }
    return out


def run_case(
    server: str,
    model: str,
    draft: str,
    port: int,
    threads: int,
    label: str,
    t1_mib: int,
    t2_ram_mib: int,
    t2_policy: str,
    block_kib: int,
    n_max: int,
    log_dir: Path,
) -> dict:
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_NUCLEUS_P"] = "0.60"
    env["LLAMA_MOE_P_SHARED"] = "0.95"
    env["LLAMA_MOE_NUCLEUS_MIN_K"] = "4"
    env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = "0"
    if t2_ram_mib > 0:
        env["LLAMA_MOE_RAM_CACHE_MIB"] = str(t2_ram_mib)
        env["LLAMA_MOE_RAM_CACHE_POLICY"] = t2_policy
        env["LLAMA_MOE_RAM_CACHE_HALFLIFE"] = "512.0"
        env["LLAMA_MOE_RAM_CACHE_BLOCK_KIB"] = str(block_kib)
        env["LLAMA_MOE_RAM_CACHE_PINNED"] = "1"
    else:
        env.pop("LLAMA_MOE_RAM_CACHE_MIB", None)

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
        "--moe-cache-mib", str(t1_mib),
        "--spec-type", "ngram-mod",
        "--spec-type", "draft-dspark",
        "--spec-draft-model", draft,
        "--spec-draft-n-max", str(n_max),
        "--spec-draft-p-min", "0.55",
        "-ngld", "99",
        "--verbose",
    ]

    log_path = log_dir / f"{label}.log"
    print(f"\n[{label}] T1={t1_mib}MiB | T2={t2_ram_mib}MiB ({t2_policy}, {block_kib}KiB) | n_max={n_max}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    prompts_out = []
    tot_tok = 0
    tot_ms = 0.0
    warm_tok = 0
    warm_ms = 0.0
    tot_dn = 0
    tot_da = 0
    load_s = 0.0
    vram_mib = 0

    try:
        load_s = wait_healthy(port, proc)
        vram_mib = query_vram_mib()
        print(f"  [{label}] Loaded in {load_s}s | VRAM={vram_mib} MiB", flush=True)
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
                "prompt_n": int(tim.get("prompt_n", 0)),
                "prompt_tok_s": round(float(tim.get("prompt_per_second", 0.0)), 2),
                "pred_n": pred_n,
                "pred_ms": round(pred_ms, 2),
                "decode_tok_s": round(tps, 3),
                "draft_n": dn,
                "draft_acc": da,
                "wall_s": wall_s,
                "text_sample": (resp.get("content") or "")[:160],
            })
            print(f"  [{label}] {pid:20s}: {pred_n:2d} tok | {tps:6.3f} tok/s | acc={da}/{dn} | wall={wall_s}s", flush=True)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    stats = parse_stats(log_text)
    agg_all = round(tot_tok / (tot_ms / 1000.0), 3) if tot_ms > 0 else 0.0
    warm_agg = round(warm_tok / (warm_ms / 1000.0), 3) if warm_ms > 0 else 0.0
    peak_tps = max((p["decode_tok_s"] for p in prompts_out), default=0.0)
    dio_gib = stats.get("direct_io_mib", 0.0) / 1024.0
    t1_small = stats.get("small", {})
    t2 = stats.get("tier2_ram", {})
    print(
        f"==> [{label}] AGG={agg_all:.3f} | WARM={warm_agg:.3f} | PEAK={peak_tps:.3f} tok/s | "
        f"VRAM={vram_mib} MiB | T1_hit={t1_small.get('hit_rate_pct', 0.0):.2f}% | "
        f"T2_hit={t2.get('hit_rate_pct', 0.0):.2f}% ({stats.get('tier2_init', 'off')}) | "
        f"NVMe={dio_gib:.1f} GiB ({dio_gib/max(1,tot_tok):.2f} GiB/tok) | acc={tot_da}/{tot_dn}",
        flush=True,
    )
    return {
        "label": label,
        "load_s": load_s,
        "vram_mib": vram_mib,
        "t1_vram_mib": t1_mib,
        "t2_ram_mib": t2_ram_mib,
        "t2_policy": t2_policy,
        "block_kib": block_kib,
        "n_max": n_max,
        "tot_pred_n": tot_tok,
        "agg_decode_tok_s": agg_all,
        "warm_decode_tok_s": warm_agg,
        "peak_decode_tok_s": peak_tps,
        "tot_draft_n": tot_dn,
        "tot_draft_acc": tot_da,
        "sync_nvme_gib_per_tok": round(dio_gib / max(1, tot_tok), 3),
        "stats": stats,
        "prompts": prompts_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-t2-mib", type=int, default=139264)  # 136 GiB safe inside 188 GB host
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "kimi_v71_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Order: flagship Full-96GB Blackwell first, then RTX 5090 high-RAM PC proofs, then ram0 baseline!
    cases = [
        ("blackwell96_t1_60g_t2_max_n16", 61440, args.max_t2_mib, "crf_admit", 2048, 16),
        ("blackwell96_t1_60g_t2_max_n8",  61440, args.max_t2_mib, "crf_admit", 2048,  8),
        ("rtx5090_cap_t2_max_zchp_2m",     1536, args.max_t2_mib, "crf_admit", 2048,  8),
        ("rtx5090_cap_t2_96g_zchp_2m",     1536, 98304,           "crf_admit", 2048,  8),
        ("rtx5090_cap_ram0_baseline",      1536, 0,               "crf_admit", 2048,  8),
    ]
    results = []
    for cfg in cases:
        results.append(run_case(args.server, args.model, args.draft, args.port, args.threads, *cfg, log_dir))
        out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")

    print(f"\nALL DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
