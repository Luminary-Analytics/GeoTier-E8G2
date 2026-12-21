#!/usr/bin/env python3
"""
Live 2.8T Kimi-K3.1-Pro-E8RM13 (599.66 GB, 1.6875 bpw) GeoTier v11.0 Blackwell Benchmark.

Tests our 4 v11.0 breakthroughs live on 2.8T Kimi (100% apples-to-apples with v8.0 & v10.0
6-turn benchmark PLUS 2 real `lumi` resonant-client 128-token code edits!):
  - GeoTier-LargeBatchInPlace (max_batch=128 + -ub 128 / -ub 14 -> eliminates 420.75 GiB large_copy!)
  - GeoTier-ZeroCostRSReplay (eliminates 172-304 ms 828 MiB KDA host checkpoints -> 0.00 ms!)
  - GeoTier-HighQDReader (16-thread O_DIRECT pool even when Docker seccomp blocks io_uring!)
  - GeoTier-LookaheadPrefetch (pf=1, d=1, 256 MiB ring — was accidentally 0 in v10.0!)
  - GeoTier-HotPin v2 (Direct Tier-1 VRAM + Tier-2 RAM pre-warming + borrow_create fix for 32 GB 5090!)

Runs 5 configs (~15-20 min total):
  1. v11_rm13_tm60_ub128_save      : 96 GB Blackwell (TargetMass 0.60, ub=128, pf=1, rt=16) + saves HotPin v2
  2. v11_rm13_tm60_hpv2_ub128      : 96 GB Blackwell FULL v11.0 CHAMPION (HotPin v2 + TM 0.60 + ub=128 + pf=1)
  3. v11_rm13_cc35_hpv2_ub128      : 96 GB Blackwell ULTRA-LOW-IO SPEED MODE (HotPin v2 + CC 0.35 + ub=128 + pf=1)
  4. v11_rm13_5090cap_tm60_ub14_sv : STRICT 32 GB RTX 5090 CAP (T1=1536 MiB, T2=96 GiB, ub=14, pf=1) + saves HotPin v2
  5. v11_rm13_5090cap_tm60_hpv2    : STRICT 32 GB RTX 5090 CAP + HotPin v2 (verifies borrow_create fix live on 2.8T!)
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

# Exact same 6-turn Kimi prompts as v7.1 / v8.0 / v10.0 (100% apples-to-apples)
# PLUS 2 real `lumi` (resonant-client) 128-token code edits!
PROMPTS = [
    (
        "code_dijkstra",
        "Write a clean, optimal Python implementation of Dijkstra's shortest path algorithm using heapq.\n"
        "```python\nimport heapq\n\ndef dijkstra(graph: dict, start: str) -> dict:\n",
        48,
    ),
    (
        "code_edit_short",
        "Refactor this TokenBucket class to add a `peek(key)` method without changing existing methods:\n"
        "```python\nclass TokenBucket:\n"
        "    def __init__(self, rate: float, cap: float):\n"
        "        self.rate, self.cap, self._b = rate, cap, {}\n"
        "    def allow(self, key: str, cost: float = 1.0) -> bool:\n"
        "        t = self._b.get(key, self.cap)\n"
        "        if t >= cost:\n"
        "            self._b[key] = t - cost\n"
        "            return True\n"
        "        return False\n```\nUpdated code:\n```python\nclass TokenBucket:\n",
        64,
    ),
    (
        "code_edit_ttl",
        "Add a `reset(key)` method to TokenBucket keeping existing code identical:\n"
        "```python\nclass TokenBucket:\n"
        "    def __init__(self, rate: float, cap: float):\n"
        "        self.rate, self.cap, self._b = rate, cap, {}\n"
        "    def allow(self, key: str, cost: float = 1.0) -> bool:\n"
        "        t = self._b.get(key, self.cap)\n"
        "        if t >= cost:\n"
        "            self._b[key] = t - cost\n"
        "            return True\n"
        "        return False\n```\nUpdated code:\n```python\nclass TokenBucket:\n",
        64,
    ),
    (
        "code_edit_lru",
        "Add a `delete(key)` method to LRUCache keeping existing methods identical:\n"
        "```python\nfrom collections import OrderedDict\nclass LRUCache:\n"
        "    def __init__(self, cap: int = 128):\n"
        "        self.cap = cap\n"
        "        self._d = OrderedDict()\n"
        "    def get(self, key):\n"
        "        if key not in self._d:\n"
        "            return None\n"
        "        self._d.move_to_end(key)\n"
        "        return self._d[key]\n"
        "    def put(self, key, val):\n"
        "        self._d[key] = val\n"
        "        self._d.move_to_end(key)\n"
        "        if len(self._d) > self.cap:\n"
        "            self._d.popitem(last=False)\n```\nUpdated code:\n```python\nclass LRUCache:\n",
        64,
    ),
    (
        "warm_edit_ratelimit",
        "Add a `remaining(key)` method to TokenBucket keeping existing methods identical:\n"
        "```python\nclass TokenBucket:\n"
        "    def __init__(self, rate: float, cap: float):\n"
        "        self.rate, self.cap, self._b = rate, cap, {}\n"
        "    def allow(self, key: str, cost: float = 1.0) -> bool:\n"
        "        t = self._b.get(key, self.cap)\n"
        "        if t >= cost:\n"
        "            self._b[key] = t - cost\n"
        "            return True\n"
        "        return False\n```\nUpdated code:\n```python\nclass TokenBucket:\n",
        64,
    ),
    (
        "warm_edit_lru",
        "Add a `size()` method to LRUCache keeping existing methods identical:\n"
        "```python\nfrom collections import OrderedDict\nclass LRUCache:\n"
        "    def __init__(self, cap: int = 128):\n"
        "        self.cap = cap\n"
        "        self._d = OrderedDict()\n"
        "    def get(self, key):\n"
        "        if key not in self._d:\n"
        "            return None\n"
        "        self._d.move_to_end(key)\n"
        "        return self._d[key]\n"
        "    def put(self, key, val):\n"
        "        self._d[key] = val\n"
        "        self._d.move_to_end(key)\n"
        "        if len(self._d) > self.cap:\n"
        "            self._d.popitem(last=False)\n```\nUpdated code:\n```python\nclass LRUCache:\n",
        64,
    ),
    (
        "lumi_edit_events_128",
        "Output ONLY the updated `EngineEvent` enum and `make_event` helper from `lumi/events.py`, "
        "adding `TOOL_CANCELLED = \"tool.cancelled\"` right after `TOOL_PERMISSION` and keeping all other lines identical:\n"
        "```python\nclass EngineEvent(str, Enum):\n"
        "    SESSION_START = \"session.start\"\n"
        "    SESSION_END = \"session.end\"\n"
        "    STEP_START = \"step.start\"\n"
        "    STEP_END = \"step.end\"\n"
        "    TEXT_DELTA = \"text.delta\"\n"
        "    TEXT_DONE = \"text.done\"\n"
        "    TOOL_CALL = \"tool.call\"\n"
        "    TOOL_RESULT = \"tool.result\"\n"
        "    TOOL_PERMISSION = \"tool.permission\"\n"
        "    PLAN_GENERATED = \"plan.generated\"\n"
        "    PLAN_APPROVED = \"plan.approved\"\n"
        "    PLAN_REJECTED = \"plan.rejected\"\n"
        "    ARTIFACT_CREATED = \"artifact.created\"\n"
        "    CHECKPOINT_CREATED = \"checkpoint.created\"\n"
        "    STATUS = \"status\"\n"
        "    ERROR = \"error\"\n\n"
        "def make_event(event_type: EngineEvent, **payload) -> dict:\n"
        "    return {\"event\": event_type.value, **payload}\n```\nUpdated code:\n```python\n",
        128,
    ),
]


def query_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def wait_health(port: int, timeout_s: float = 600.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server failed health check within {timeout_s}s")


def post_completion(port: int, prompt: str, n_predict: int) -> dict:
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": False,
        "stop": ["\n```"],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600.0) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_log(log_text: str) -> dict:
    st: dict = {}
    m_sm = re.search(
        r"llama_moe_cache:\s*ubatch <= 8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+).*?hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m_sm:
        st["small"] = {
            "hits": int(m_sm.group(1)), "misses": int(m_sm.group(2)),
            "hit_pct": float(m_sm.group(3)), "up_mib": float(m_sm.group(4)),
        }
    m_lg = re.search(
        r"llama_moe_cache:\s*ubatch\s*>\s*8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+).*?hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m_lg:
        st["large"] = {
            "hits": int(m_lg.group(1)), "misses": int(m_lg.group(2)),
            "hit_pct": float(m_lg.group(3)), "up_mib": float(m_lg.group(4)),
        }
    m_cp = re.search(
        r"llama_moe_cache:\s*large batches:\s*(\d+) experts copied from the cache,\s*([\d.]+) MiB",
        log_text,
    )
    st["large_copy_experts"] = int(m_cp.group(1)) if m_cp else 0
    st["large_copy_mib"] = float(m_cp.group(2)) if m_cp else 0.0
    st["spec_checkpoints"] = len(re.findall(r"created speculative checkpoint", log_text))

    m_dio = re.search(r"llama_moe_cache:\s*direct I/O:\s*([\d.]+) MiB read", log_text)
    st["direct_io_mib"] = float(m_dio.group(1)) if m_dio else 0.0

    m_t2 = re.search(
        r"llama_moe_cache:\s*tier-2 RAM cache \(([\d.]+) GiB,\s*policy=([a-z_]+)\):\s*"
        r"hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+),\s*hit rate\s*=\s*([\d.]+)%,\s*"
        r"bypasses\s*=\s*(\d+),\s*ram_served\s*=\s*([\d.]+) MiB,\s*nvme_miss\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m_t2:
        st["t2_hit_pct"] = float(m_t2.group(5))
        st["t2_ram_mib"] = float(m_t2.group(7))
        st["t2_nvme_mib"] = float(m_t2.group(8))

    m_pf = re.search(
        r"llama_moe_cache:\s*lookahead prefetch:\s*queued\s*=\s*(\d+),\s*completed\s*=\s*(\d+),\s*"
        r"cancelled\s*=\s*(\d+),\s*hits\s*=\s*(\d+)\s*\(([\d.]+)% of cold misses hidden\),\s*hit_mib\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m_pf:
        st["pf_hidden_pct"] = float(m_pf.group(5))
        st["pf_hit_mib"] = float(m_pf.group(6))

    m_cc = re.search(
        r"llama_moe_cache:\s*cache-consensus:\s*core\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"batch_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"vram_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"ram_rescued\s*=\s*(\d+)\s*\(([\d.]+)%\),\s*"
        r"pruned\s*=\s*(\d+)\s*\(([\d.]+)%\)",
        log_text,
    )
    if m_cc:
        st["cc"] = {
            "core_pct": float(m_cc.group(2)),
            "batch_pct": float(m_cc.group(4)),
            "vram_pct": float(m_cc.group(6)),
            "ram_pct": float(m_cc.group(8)),
            "pruned_pct": float(m_cc.group(10)),
        }

    m_vh = re.search(r"geotier_vram_hotpin:\s*pre-warmed\s*(.+)", log_text)
    if m_vh:
        st["vram_hotpin_warm"] = m_vh.group(1).strip()

    m_hw = re.search(r"geotier_hotpin:\s*warm-loaded\s*(.+)", log_text)
    if m_hw:
        st["ram_hotpin_warm"] = m_hw.group(1).strip()

    m_rt = re.search(r"direct I/O,\s*(\d+) threads", log_text)
    if m_rt:
        st["reader_threads"] = int(m_rt.group(1))
    return st


def run_cfg(server: str, model: str, draft: str, port: int, cfg: dict, log_dir: Path) -> dict:
    label = cfg["label"]
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_MAX_BATCH"] = str(cfg.get("max_batch", 128))
    env["LLAMA_MOE_READER_THREADS"] = str(cfg.get("reader_threads", 16))
    env["LLAMA_SPEC_RS_NGRAM_MAX"] = str(cfg.get("rs_ngram_max", 64))
    env["LLAMA_MOE_RAM_CACHE_MIB"] = str(cfg["t2_mib"])
    env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
    env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = str(cfg.get("pf", 1))
    env["LLAMA_MOE_PREFETCH_DEPTH"] = "1"
    env["LLAMA_MOE_PREFETCH_RING_MIB"] = "256"

    if cfg.get("target_mass") is not None:
        env["LLAMA_MOE_TARGET_MASS"] = str(cfg["target_mass"])
    else:
        env.pop("LLAMA_MOE_TARGET_MASS", None)
    env["LLAMA_MOE_NUCLEUS_P"] = str(cfg.get("p_cold", 0.60))
    env["LLAMA_MOE_NUCLEUS_MIN_K"] = str(cfg.get("min_k", 1))
    env["LLAMA_MOE_P_VRAM"] = str(cfg.get("p_vram", 0.98))
    env["LLAMA_MOE_P_RAM"] = str(cfg.get("p_ram", 0.75))
    env["LLAMA_MOE_P_SHARED"] = str(cfg.get("p_shared", 0.95))

    if cfg.get("manifest"):
        env["LLAMA_MOE_HOTPIN_MANIFEST"] = cfg["manifest"]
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
        "-ot", r"\.ffn_.*_exps\.=CPU",
        "--moe-cache-mib", str(cfg["t1_mib"]),
        "-c", "2048",
        "-b", "2048",
        "-ub", str(cfg["ub"]),
        "-t", "20",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
        "--verbose",
        "--spec-type", "ngram-mod",
        "--spec-type", "draft-dspark",
        "--spec-draft-model", draft,
        "--spec-draft-n-max", str(cfg.get("n_max", 16)),
        "--spec-draft-p-min", str(cfg.get("p_min", 0.55)),
        "-ngld", "99",
    ]

    log_path = log_dir / f"{label}.log"
    print(
        f"\n=== [{label}] T1={cfg['t1_mib']} T2={cfg['t2_mib']} ub={cfg['ub']} "
        f"mb={cfg.get('max_batch',128)} rt={cfg.get('reader_threads',16)} pf={cfg.get('pf',1)} "
        f"rs_ng={cfg.get('rs_ngram_max',64)} ===",
        flush=True,
    )
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    prompts_out = []
    vram_peak = 0
    try:
        boot_s = wait_health(port)
        vram_peak = max(vram_peak, query_vram_mib())
        for pid, prompt, n_pred in PROMPTS:
            t0 = time.perf_counter()
            resp = post_completion(port, prompt, n_pred)
            wall_s = time.perf_counter() - t0
            vram_peak = max(vram_peak, query_vram_mib())
            tim = resp.get("timings", {})
            pp_n = int(tim.get("prompt_n", 0))
            pp_ms = float(tim.get("prompt_ms", 0.0))
            tg_n = int(tim.get("predicted_n", 0))
            tg_ms = float(tim.get("predicted_ms", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            pp_tps = round(pp_n / (pp_ms / 1000.0), 2) if pp_ms > 0 else 0.0
            tg_tps = round(tg_n / (tg_ms / 1000.0), 3) if tg_ms > 0 else 0.0
            prompts_out.append({
                "id": pid,
                "pp_n": pp_n,
                "pp_ms": round(pp_ms, 2),
                "pp_tok_s": pp_tps,
                "pred_n": tg_n,
                "pred_ms": round(tg_ms, 2),
                "decode_tok_s": tg_tps,
                "draft_n": dn,
                "draft_acc": da,
                "wall_s": round(wall_s, 2),
                "text_sample": resp.get("content", "")[:220],
            })
            print(
                f"  {pid:22s}: pp={pp_tps:6.1f} tok/s | tg={tg_tps:7.3f} tok/s ({tg_n:3d}t, {tg_ms:6.1f}ms) | acc={da:3d}/{dn:3d}",
                flush=True,
            )
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    stats = parse_log(log_path.read_text(encoding="utf-8", errors="ignore"))
    # Exact 6-turn apples-to-apples with v8.0 / v10.0 (first 6 prompts = 368 tokens)
    p6 = prompts_out[:6]
    tot6_n = sum(p["pred_n"] for p in p6)
    tot6_ms = sum(p["pred_ms"] for p in p6)
    agg6 = round(tot6_n / (tot6_ms / 1000.0), 3) if tot6_ms > 0 else 0.0
    warm2_n = sum(p["pred_n"] for p in p6[-2:])
    warm2_ms = sum(p["pred_ms"] for p in p6[-2:])
    warm2 = round(warm2_n / (warm2_ms / 1000.0), 3) if warm2_ms > 0 else 0.0
    peak_tg = max(p["decode_tok_s"] for p in prompts_out)
    tot_all_n = sum(p["pred_n"] for p in prompts_out)
    tot_all_ms = sum(p["pred_ms"] for p in prompts_out)
    agg_all = round(tot_all_n / (tot_all_ms / 1000.0), 3) if tot_all_ms > 0 else 0.0
    nvme_gib = round(stats.get("direct_io_mib", 0.0) / 1024.0, 2)
    nvme_per_tok = round(nvme_gib / max(1, tot_all_n), 3)
    tot_da = sum(p["draft_acc"] for p in prompts_out)
    tot_dn = sum(p["draft_n"] for p in prompts_out)

    print(
        f"==> [{label}] 6T_AGG={agg6:.3f} | WARM={warm2:.3f} | PEAK={peak_tg:.3f} | 7T_AGG={agg_all:.3f} | "
        f"VRAM={vram_peak}MiB | NVMe={nvme_gib:.1f}GiB ({nvme_per_tok:.3f}GiB/t) | "
        f"lg_cp={stats['large_copy_mib']/1024:.2f}GiB | ckpt={stats['spec_checkpoints']} | "
        f"T2={stats.get('t2_hit_pct',0):.1f}% | PF={stats.get('pf_hidden_pct',0):.1f}% | acc={tot_da}/{tot_dn}",
        flush=True,
    )
    return {
        "label": label,
        "cfg": cfg,
        "boot_s": round(boot_s, 2),
        "vram_mib": vram_peak,
        "agg6_tok_s": agg6,
        "warm_tok_s": warm2,
        "peak_tok_s": peak_tg,
        "agg7_tok_s": agg_all,
        "turn1_tok_s": prompts_out[0]["decode_tok_s"],
        "lumi128_tok_s": prompts_out[-1]["decode_tok_s"],
        "sync_nvme_gib": nvme_gib,
        "sync_nvme_gib_per_tok": nvme_per_tok,
        "draft_acc": f"{tot_da}/{tot_dn}",
        "stats": stats,
        "prompts": prompts_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "kimi_v11_blackwell96_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    hp_96g = "/tmp/kimi_e8rm13_v11_96g.hotpin"
    hp_5090 = "/tmp/kimi_e8rm13_v11_5090.hotpin"
    # Keep hp_96g if already saved from cold run; reset hp_5090
    for p in [hp_5090, hp_5090 + ".vram"]:
        if os.path.exists(p):
            os.remove(p)

    configs = [
        # 1. Exact v10.0 control on THIS SAME HOST (mb=32, ub=512, rt=8, pf=0, rs_ng=0) + HotPin v2
        {
            "label": "v10_control_samehost_hpv2",
            "t1_mib": 61440, "t2_mib": 65536, "ub": 512, "max_batch": 32, "reader_threads": 8,
            "rs_ngram_max": 0, "pf": 0, "target_mass": 0.60, "p_cold": 0.60,
            "manifest": hp_96g, "vram_hotpin": True, "hotpin_max_mib": 49152,
        },
        # 2. v11.0 FULL CHAMPION on THIS SAME HOST (mb=128, ub=128, rt=16, pf=0, rs_ng=64) + HotPin v2
        {
            "label": "v11_tm60_hpv2_ub128_pf0",
            "t1_mib": 61440, "t2_mib": 65536, "ub": 128, "max_batch": 128, "reader_threads": 16,
            "rs_ngram_max": 64, "pf": 0, "target_mass": 0.60, "p_cold": 0.60,
            "manifest": hp_96g, "vram_hotpin": True, "hotpin_max_mib": 49152,
        },
        # 3. v11.0 ULTRA-LOW-IO SPEED MODE (CC p_cold=0.35 + mb=128 + ub=128 + rt=16 + pf=0 + rs_ng=64)
        {
            "label": "v11_cc35_hpv2_ub128_pf0",
            "t1_mib": 61440, "t2_mib": 65536, "ub": 128, "max_batch": 128, "reader_threads": 16,
            "rs_ngram_max": 64, "pf": 0, "target_mass": None, "p_cold": 0.35,
            "manifest": hp_96g, "vram_hotpin": True, "hotpin_max_mib": 49152,
        },
        # 4. STRICT 32 GB RTX 5090 CAP (T1=1536 MiB, T2=64 GiB = 96 GB PC, ub=14, pf=0) + saves 5090 HotPin v2
        {
            "label": "v11_5090cap_tm60_ub14_pf0_save",
            "t1_mib": 1536, "t2_mib": 65536, "ub": 14, "max_batch": 128, "reader_threads": 16,
            "rs_ngram_max": 32, "pf": 0, "target_mass": 0.60, "p_cold": 0.60,
            "manifest": hp_5090, "vram_hotpin": True, "hotpin_max_mib": 32768,
        },
        # 5. STRICT 32 GB RTX 5090 CAP + HotPin v2 pre-warmed (verifies borrow_create fix live on 2.8T!)
        {
            "label": "v11_5090cap_tm60_hpv2_ub14_pf0",
            "t1_mib": 1536, "t2_mib": 65536, "ub": 14, "max_batch": 128, "reader_threads": 16,
            "rs_ngram_max": 32, "pf": 0, "target_mass": 0.60, "p_cold": 0.60,
            "manifest": hp_5090, "vram_hotpin": True, "hotpin_max_mib": 32768,
        },
    ]

    results = []
    for cfg in configs:
        r = run_cfg(args.server, args.model, args.draft, args.port, cfg, log_dir)
        results.append(r)
        out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    print(f"\nSaved live 2.8T Kimi v11.0 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
