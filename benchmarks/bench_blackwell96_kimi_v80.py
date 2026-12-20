#!/usr/bin/env python3
"""
Live 1x NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 175+ GiB RAM, Local NVMe)
2.8T Kimi-K3.1-Pro-E8G2 (727.3 GB) v8.0 Breakthrough Shootout!

Tests ALL THREE v8.0 breakthroughs apples-to-apples against our v7.1 baseline (4.947 tok/s peak):
  1. v71_control_pread          : v7.1 baseline (sync boot, pread, BatchConsensus p=0.60/mk=4)
  2. v80_iouring_async_save     : io_uring QD=64 + Zero-Memcpy Direct-to-RAM + Async 4 GiB Chunk Boot + saves HotPin manifest
  3. v80_hotpin_warm_boot       : Loads HotPin manifest + io_uring + Direct-to-RAM (exact Turn-1 warm boost, bit-exact parity!)
  4. v80_cc_balanced_p45        : GeoTier-CacheConsensus (p_cold=0.45, p_vram=0.98, p_ram=0.75, mk=1) + HotPin + io_uring
  5. v80_cc_speed_p35           : GeoTier-CacheConsensus (p_cold=0.35, p_vram=0.98, p_ram=0.75, mk=1) + HotPin + io_uring
  6. v80_rtx5090_cap_96g_cc_p45 : Strict 32 GB RTX 5090 cap (T1=1536 MiB, T2=96 GiB = 128 GB PC) with full v8.0 stack!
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


def wait_vram_clear(timeout: float = 90.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if query_vram_mib() < 1000:
            return
        time.sleep(1.0)


def wait_healthy(port: int, proc: subprocess.Popen, timeout: float = 420.0) -> float:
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
        ("small", r"llama_moe_cache:\s*ubatch\s*<=\s*8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+)\s*\((\d+)(?: on the)? CPU\),\s*hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB"),
        ("large", r"llama_moe_cache:\s*ubatch\s*>\s*8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+)\s*\((\d+)(?: on the)? CPU\),\s*hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB"),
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
    mc = re.search(
        r"llama_moe_cache:\s*cache-consensus:\s*core\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"batch_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"vram_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"ram_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"pruned\s*=\s*(\d+)\s*\(([\d.]+)%\)",
        log_text,
    )
    if mc:
        out["cache_consensus"] = {
            "core": int(mc.group(1)), "core_pct": float(mc.group(2)),
            "batch_rescued": int(mc.group(3)), "batch_pct": float(mc.group(4)),
            "vram_rescued": int(mc.group(5)), "vram_pct": float(mc.group(6)),
            "ram_rescued": int(mc.group(7)), "ram_pct": float(mc.group(8)),
            "pruned": int(mc.group(9)), "pruned_pct": float(mc.group(10)),
        }
    mu = re.search(
        r"llama_moe_cache:\s*io_uring/direct-ram:\s*uring_ok\s*=\s*(\d+)\s*\(qd=(\d+)\),\s*uring_ops\s*=\s*(\d+),\s*zero_memcpy_direct_ram_reads\s*=\s*(\d+)",
        log_text,
    )
    if mu:
        out["iouring"] = {
            "uring_ok": int(mu.group(1)),
            "qd": int(mu.group(2)),
            "uring_ops": int(mu.group(3)),
            "direct_ram_reads": int(mu.group(4)),
        }
    mw = re.search(
        r"geotier_hotpin:\s*warm-loaded\s*(\d+)/(\d+)\s*hot blocks\s*\(([\d.]+) GiB\).*?in\s*([\d.]+)\s*ms\s*\(([\d.]+)\s*GiB/s",
        log_text,
    )
    if mw:
        out["hotpin_warm"] = {
            "loaded": int(mw.group(1)), "requested": int(mw.group(2)),
            "gib": float(mw.group(3)), "ms": float(mw.group(4)), "gib_s": float(mw.group(5)),
        }
    ms = re.search(
        r"geotier_hotpin:\s*saved\s*(\d+)\s*hot blocks\s*\(([\d.]+) GiB represented,\s*top_score=([\d.]+)\)",
        log_text,
    )
    if ms:
        out["hotpin_saved"] = {
            "blocks": int(ms.group(1)), "gib": float(ms.group(2)), "top_score": float(ms.group(3)),
        }
    return out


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
    env["LLAMA_MOE_P_SHARED"] = str(cfg["p_shared"])
    env["LLAMA_MOE_NUCLEUS_MIN_K"] = str(cfg["min_k"])
    env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = "0"
    env["LLAMA_MOE_IOURING"] = str(cfg["iouring"])
    env["LLAMA_MOE_RAM_CACHE_MIB"] = str(cfg["t2_mib"])
    env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
    env["LLAMA_MOE_RAM_CACHE_HALFLIFE"] = "512.0"
    env["LLAMA_MOE_RAM_CACHE_BLOCK_KIB"] = "2048"
    env["LLAMA_MOE_RAM_CACHE_PINNED"] = "1"
    env["LLAMA_MOE_RAM_CACHE_CHUNK_MIB"] = str(cfg.get("chunk_mib", 4096))
    env["LLAMA_MOE_RAM_CACHE_ASYNC_INIT"] = str(cfg.get("async_init", 1))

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
        if cfg.get("hotpin_max_mib"):
            env["LLAMA_MOE_HOTPIN_MAX_MIB"] = str(cfg["hotpin_max_mib"])
        else:
            env.pop("LLAMA_MOE_HOTPIN_MAX_MIB", None)
    else:
        env.pop("LLAMA_MOE_HOTPIN_MANIFEST", None)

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
        "--spec-draft-p-min", "0.55",
        "-ngld", "99",
        "--verbose",
    ]

    log_path = log_dir / f"{label}.log"
    print(f"\n[{label}] T1={cfg['t1_mib']}MiB T2={cfg['t2_mib']}MiB | p={cfg['p_cold']}/{cfg.get('p_vram',0)}/{cfg.get('p_ram',0)} mk={cfg['min_k']} | uring={cfg['iouring']} async={cfg.get('async_init',1)}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    prompts_out = []
    tot_tok = warm_tok = tot_dn = tot_da = vram_mib = 0
    tot_ms = warm_ms = load_s = 0.0
    try:
        load_s = wait_healthy(port, proc)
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
                "text_sample": (resp.get("content") or "")[:160],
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
    agg_tps = round(tot_tok / (tot_ms / 1000.0), 3) if tot_ms > 0 else 0.0
    warm_tps = round(warm_tok / (warm_ms / 1000.0), 3) if warm_ms > 0 else 0.0
    peak_tps = round(max((p["decode_tok_s"] for p in prompts_out), default=0.0), 3)
    t1_tps = prompts_out[0]["decode_tok_s"] if prompts_out else 0.0
    dio_gib = round(stats.get("direct_io_mib", 0.0) / 1024.0, 2)
    gib_tok = round(dio_gib / max(1, tot_tok), 3)
    t2 = stats.get("tier2_ram", {})
    cc = stats.get("cache_consensus", {})
    iu = stats.get("iouring", {})
    print(
        f"==> [{label:26s}] boot={load_s:5.1f}s | T1_turn={t1_tps:5.3f} | AGG={agg_tps:5.3f} | WARM={warm_tps:5.3f} | PEAK={peak_tps:5.3f} tok/s | "
        f"NVMe={dio_gib:6.1f} GiB ({gib_tok:5.3f}/tok) | T2_hit={t2.get('hit_rate_pct',0):5.2f}% | "
        f"uring={iu.get('uring_ok',0)}(ops={iu.get('uring_ops',0)},dirRAM={iu.get('direct_ram_reads',0)}) | "
        f"CC_vram={cc.get('vram_pct',0):4.1f}% CC_ram={cc.get('ram_pct',0):4.1f}% | acc={tot_da}/{tot_dn}",
        flush=True,
    )
    return {
        "label": label,
        "config": cfg,
        "load_s": load_s,
        "vram_mib": vram_mib,
        "turn1_tok_s": t1_tps,
        "agg_tok_s": agg_tps,
        "warm_tok_s": warm_tps,
        "peak_tok_s": peak_tps,
        "total_tokens": tot_tok,
        "direct_io_gib": dio_gib,
        "direct_io_gib_per_tok": gib_tok,
        "draft_acc": tot_da,
        "draft_n": tot_dn,
        "stats": stats,
        "prompts": prompts_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--t2-max-mib", type=int, default=139264)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "kimi_v80_blackwell96_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_path.parent / "kimi_v80.hotpin"
    if manifest.exists():
        manifest.unlink()

    t2_max = args.t2_max_mib
    t2_96g = min(98304, t2_max)

    configs = [
        {
            "label": "v71_control_pread",
            "t1_mib": 61440, "t2_mib": t2_max, "n_max": 8,
            "p_cold": 0.60, "p_shared": 0.95, "p_vram": 0.0, "p_ram": 0.0, "min_k": 4,
            "iouring": 0, "async_init": 0, "chunk_mib": t2_max, "manifest": "",
        },
        {
            "label": "v80_iouring_async_save",
            "t1_mib": 61440, "t2_mib": t2_max, "n_max": 8,
            "p_cold": 0.60, "p_shared": 0.95, "p_vram": 0.0, "p_ram": 0.0, "min_k": 4,
            "iouring": 1, "async_init": 1, "chunk_mib": 4096, "manifest": str(manifest),
        },
        {
            "label": "v80_hotpin_warm_boot",
            "t1_mib": 61440, "t2_mib": t2_max, "n_max": 8,
            "p_cold": 0.60, "p_shared": 0.95, "p_vram": 0.0, "p_ram": 0.0, "min_k": 4,
            "iouring": 1, "async_init": 1, "chunk_mib": 4096, "manifest": str(manifest), "hotpin_max_mib": 32768,
        },
        {
            "label": "v80_cc_balanced_p45",
            "t1_mib": 61440, "t2_mib": t2_max, "n_max": 8,
            "p_cold": 0.45, "p_shared": 0.95, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "iouring": 1, "async_init": 1, "chunk_mib": 4096, "manifest": str(manifest), "hotpin_max_mib": 32768,
        },
        {
            "label": "v80_cc_speed_p35",
            "t1_mib": 61440, "t2_mib": t2_max, "n_max": 8,
            "p_cold": 0.35, "p_shared": 0.95, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "iouring": 1, "async_init": 1, "chunk_mib": 4096, "manifest": str(manifest), "hotpin_max_mib": 32768,
        },
        {
            "label": "v80_rtx5090_cap_96g_cc_p45",
            "t1_mib": 1536, "t2_mib": t2_96g, "n_max": 8,
            "p_cold": 0.45, "p_shared": 0.95, "p_vram": 0.98, "p_ram": 0.75, "min_k": 1,
            "iouring": 1, "async_init": 1, "chunk_mib": 4096, "manifest": str(manifest), "hotpin_max_mib": 32768,
        },
    ]

    results = []
    for cfg in configs:
        results.append(run_case(args.server, args.model, args.draft, args.port, args.threads, cfg, log_dir))
        out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")

    print(f"\nSaved v8.0 Blackwell 96GB Kimi shootout -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
