#!/usr/bin/env python3
"""
Step 2B Benchmark — Direct Apples-to-Apples Evaluation of Unified
GeoTier-VRAMCache (llama_moe_cache + BatchConsensus + Hybrid ngram-mod/DSpark)
under BOTH:
  (A) Real Direct-IO NVMe SSD Streaming (LLAMA_MOE_CACHE_DIRECT_IO=1 -> F_NOCACHE on macOS / O_DIRECT on Linux, bypassing OS page cache!)
  (B) Host-RAM -> GPU VRAM Cache Streaming (LLAMA_MOE_CACHE_DIRECT_IO=0)

Captures exact llama_moe_cache telemetry printed at server exit:
  - ubatch <= 8 & > 8 cache hit rate (%)
  - uploaded MiB over PCIe/UMA
  - direct I/O MiB actually read from NVMe SSD
  - real decode tok/s and draft acceptance rate across a multi-turn coding workload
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

SOURCE_MODULE = '''\
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple


class TokenBucketRateLimiter:
    """Simple per-key token bucket rate limiter."""

    def __init__(self, rate_per_sec: float, capacity: float) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self._buckets: Dict[str, Tuple[float, float]] = {}

    def allow(self, key: str, cost: float = 1.0, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        tokens, last_t = self._buckets.get(key, (self.capacity, t))
        elapsed = max(0.0, t - last_t)
        tokens = min(self.capacity, tokens + elapsed * self.rate_per_sec)
        if tokens >= cost:
            self._buckets[key] = (tokens - cost, t)
            return True
        self._buckets[key] = (tokens, t)
        return False


class SimpleLRUCache:
    def __init__(self, max_size: int = 128) -> None:
        self.max_size = max_size
        self._store: "OrderedDict[str, Any]" = OrderedDict()

    def get(self, key: str) -> Optional[Any]:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value: Any) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self.max_size:
            self._store.popitem(last=False)
        self._store[key] = value
'''

PROMPTS = [
    (
        "edit_refactor",
        "Here is an existing Python module:\n\n```python\n" + SOURCE_MODULE + "\n```\n\n"
        "Return the complete updated Python module adding per-entry TTL expiration to SimpleLRUCache "
        "and a peek_tokens() method to TokenBucketRateLimiter. Code only.",
    ),
    (
        "tool_call_diff",
        "Given the module:\n```python\n" + SOURCE_MODULE + "\n```\n\n"
        "Return a JSON array of 2 edit tool calls with keys tool, path, old_str, new_str to add thread safety "
        "with threading.RLock to both classes. JSON only.",
    ),
    (
        "greenfield_code",
        "Write a clean, self-contained Python implementation of an interval tree supporting insert(lo, hi, val) "
        "and query_overlap(lo, hi) -> list. Include type hints and a brief test at the bottom. Code only.",
    ),
    (
        "followup_refactor",
        "Now write pytest unit tests covering TTL expiration, LRU eviction, burst rate limiting, and thread safety "
        "for the updated TokenBucketRateLimiter and SimpleLRUCache classes. Code only.",
    ),
]


def wait_healthy(port: int, proc: subprocess.Popen, timeout_s: int = 120) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError("llama-server did not become healthy")


def post_chat(port: int, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": "qwen3",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_cache_stats(log_text: str) -> dict:
    res: dict = {}
    for bucket in ["ubatch <= 8", "ubatch  > 8"]:
        m = re.search(
            rf"llama_moe_cache:\s*{re.escape(bucket)}:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+)\s*\((\d+)\s*on the CPU\),\s*hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+)\s*MiB",
            log_text,
        )
        if m:
            key = "small" if "<=" in bucket else "large"
            res[key] = {
                "hits": int(m.group(1)),
                "misses": int(m.group(2)),
                "cpu_misses": int(m.group(3)),
                "hit_rate_pct": float(m.group(4)),
                "uploaded_mib": float(m.group(5)),
            }
    m_dio = re.search(r"llama_moe_cache:\s*direct I/O:\s*([\d.]+)\s*MiB read", log_text)
    if m_dio:
        res["direct_io_mib"] = float(m_dio.group(1))
    m_slots = re.search(r"(\d+)\s+slots\s+\(([\d.]+)%\)", log_text)
    if m_slots:
        res["cache_slots"] = int(m_slots.group(1))
        res["cache_pct_of_model"] = float(m_slots.group(2))
    # Aggregate across small + large
    tot_hits = sum(v["hits"] for k, v in res.items() if k in ("small", "large"))
    tot_miss = sum(v["misses"] for k, v in res.items() if k in ("small", "large"))
    tot_up = sum(v["uploaded_mib"] for k, v in res.items() if k in ("small", "large"))
    if tot_hits + tot_miss > 0:
        res["total_hits"] = tot_hits
        res["total_misses"] = tot_miss
        res["total_hit_rate_pct"] = round(100.0 * tot_hits / (tot_hits + tot_miss), 2)
        res["total_uploaded_mib"] = round(tot_up, 2)
    return res


def run_case(
    server: str,
    model: str,
    draft_q4: str,
    port: int,
    threads: int,
    max_tokens: int,
    label: str,
    moe_cache_mib: int,
    cpu_share: float,
    direct_io: bool,
    spec_types: list[str],
    nuc_p: float,
    p_shared: float,
    min_k: int,
    log_dir: Path,
) -> dict:
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1" if direct_io else "0"
    if 0.0 < nuc_p < 1.0:
        env["LLAMA_MOE_NUCLEUS_P"] = f"{nuc_p:.2f}"
        env["LLAMA_MOE_NUCLEUS_MIN_K"] = str(min_k)
        if p_shared > nuc_p:
            env["LLAMA_MOE_P_SHARED"] = f"{p_shared:.2f}"
        else:
            env.pop("LLAMA_MOE_P_SHARED", None)
    else:
        env.pop("LLAMA_MOE_NUCLEUS_P", None)
        env.pop("LLAMA_MOE_P_SHARED", None)
        env.pop("LLAMA_MOE_NUCLEUS_MIN_K", None)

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
        "--verbose",
    ]
    if moe_cache_mib > 0:
        cmd += ["--moe-cache-mib", str(moe_cache_mib)]
        if cpu_share > 0.0:
            cmd += ["--moe-cache-cpu-share", f"{cpu_share:.2f}"]
    for st in spec_types:
        cmd += ["--spec-type", st]
    if spec_types:
        cmd += ["--spec-draft-n-max", "16"]
        if "draft-dspark" in spec_types:
            cmd += [
                "--spec-draft-model", draft_q4,
                "--spec-draft-p-min", "0.55",
                "-ngld", "99",
            ]

    log_path = log_dir / f"{label}.log"
    print(f"\n[{label}] Launching (cache={moe_cache_mib}MiB, cpu_share={cpu_share}, dio={int(direct_io)}, spec={spec_types}, nuc={nuc_p}/{p_shared})...", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    per_prompt = []
    tot_tok = 0
    tot_ms = 0.0
    tot_draft = 0
    tot_acc = 0
    try:
        wait_healthy(port, proc)
        for pname, ptxt in PROMPTS:
            resp = post_chat(port, ptxt, max_tokens)
            tim = resp.get("timings", {})
            n_pred = int(tim.get("predicted_n", 0))
            p_ms = float(tim.get("predicted_ms", 0.0))
            tps = float(tim.get("predicted_per_second", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            tot_tok += n_pred
            tot_ms += p_ms
            tot_draft += dn
            tot_acc += da
            per_prompt.append({
                "name": pname,
                "predicted_n": n_pred,
                "predicted_ms": round(p_ms, 2),
                "tok_s": round(tps, 2),
                "draft_n": dn,
                "draft_acc": da,
            })
            print(f"  [{label}] {pname:18s}: {n_pred:3d} tok | {tps:6.2f} tok/s | acc={da}/{dn}", flush=True)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    cache_stats = parse_cache_stats(log_text)
    agg_tps = round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0
    dio_mib = cache_stats.get("direct_io_mib", 0.0)
    up_mib = cache_stats.get("total_uploaded_mib", 0.0)
    print(
        f"==> [{label}] AGG={agg_tps:.2f} tok/s ({tot_tok} tok) | "
        f"hit_rate={cache_stats.get('total_hit_rate_pct', 0.0):.2f}% | "
        f"uploaded={up_mib:.1f} MiB ({up_mib/max(1,tot_tok):.2f} MiB/tok) | "
        f"direct_io={dio_mib:.1f} MiB ({dio_mib/max(1,tot_tok):.2f} MiB/tok)",
        flush=True,
    )
    return {
        "label": label,
        "moe_cache_mib": moe_cache_mib,
        "cpu_share": cpu_share,
        "direct_io": direct_io,
        "spec_types": spec_types,
        "nuc_p": nuc_p,
        "p_shared": p_shared,
        "total_tokens": tot_tok,
        "agg_tok_s": agg_tps,
        "tot_draft": tot_draft,
        "tot_acc": tot_acc,
        "cache_stats": cache_stats,
        "uploaded_mib_per_tok": round(up_mib / max(1, tot_tok), 3),
        "direct_io_mib_per_tok": round(dio_mib / max(1, tot_tok), 3),
        "prompts": per_prompt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft-q4", required=True)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "vram_cache_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1536 MiB = ~20% of the 7.58 GiB GeoTier-Sub2-Hybrid model (exact analog of 128 GB RAM / 20% cache for 2.8T Kimi, or ~10-12 GiB VRAM on RTX 5090 for hot layers)
    cases = [
        # --- Part A: Real Direct-IO NVMe SSD Streaming (F_NOCACHE, bypassing OS page cache!) ---
        ("dio_ar_cache1536",               1536, 0.0, True,  [],                             1.00, 1.00, 1),
        ("dio_bc_cache1536",               1536, 0.0, True,  [],                             0.60, 0.95, 2),
        ("dio_hybrid_ar_cache1536",        1536, 0.0, True,  ["ngram-mod", "draft-dspark"],  1.00, 1.00, 1),
        ("dio_hybrid_bc_cache1536",        1536, 0.0, True,  ["ngram-mod", "draft-dspark"],  0.60, 0.95, 2),
        # --- Part B: Host RAM -> GPU VRAM Cache (DIRECT_IO=0, analog of RTX 5090 + 256-384 GB DDR5) ---
        ("ram_ar_nocache",                    0, 0.0, False, [],                             1.00, 1.00, 1),
        ("ram_hybrid_bc_nocache",             0, 0.0, False, ["ngram-mod", "draft-dspark"],  0.60, 0.95, 2),
        ("ram_hybrid_bc_cache1536",        1536, 0.0, False, ["ngram-mod", "draft-dspark"],  0.60, 0.95, 2),
        ("ram_hybrid_bc_cache2560",        2560, 0.0, False, ["ngram-mod", "draft-dspark"],  0.60, 0.95, 2),
        ("ram_hybrid_bc_cache1536_cpu05",  1536, 0.5, False, ["ngram-mod", "draft-dspark"],  0.60, 0.95, 2),
    ]

    results = []
    for cfg in cases:
        r = run_case(args.server, args.model, args.draft_q4, args.port, args.threads, args.max_tokens, *cfg, log_dir)
        results.append(r)

    out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved GeoTier-VRAMCache benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
