#!/usr/bin/env python3
"""
Live 2.8T Kimi-K3.1-Pro-E8RM13-Coder-336E (222.80 GiB) Benchmark on 256 GB Mac Studio M3 Ultra (Metal v12.2).

Runs 100% in unified RAM (zero SSD streaming!) using our v12.2 tiled hardware `simdgroup_matrix`
Metal E8RM13 kernel + `Kimi-K3.1-Pro-DSpark-Q4_0` + `ngram-mod` speculative decoding.

Tries `-ngl 99` (full Metal GPU offload) first; if macOS default `iogpu.wired_limit_mb` (~192 GiB)
rejects 223 GiB Metal allocation, automatically falls back to `-ngl 78` (~184 GiB Metal + ~39 GiB
32-core M3 Ultra NEON SDOT, still 100% in unified RAM with zero SSD streaming and zero sudo!).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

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
    (
        "math_quality_gate",
        "Solve step by step: If 3x + 7 = 28, what is x^2 - 5x + 1? Answer concisely with the final integer:\nSolution:",
        64,
    ),
]


def wait_health(proc: subprocess.Popen, port: int, timeout_s: float = 300.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server timed out after {timeout_s}s")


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


def run_one(server: str, model: str, draft: str, port: int, ngl: int, label: str, log_dir: Path, ot_regex: str | None = None, extra_env: dict | None = None) -> dict:
    env = os.environ.copy()
    env["LLAMA_SPEC_RS_NGRAM_MAX"] = "64"
    if extra_env:
        env.update(extra_env)

    cmd = [
        server,
        "-m", model,
        "-ngl", str(ngl),
    ]
    if ot_regex:
        cmd.extend(["-ot", ot_regex])
    cmd.extend([
        "-c", "2048",
        "-b", "2048",
        "-ub", "512",
        "-t", "24",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
        "--spec-type", "ngram-mod",
        "--spec-type", "draft-dspark",
        "--spec-draft-model", draft,
        "--spec-draft-n-max", "16",
        "--spec-draft-p-min", "0.55",
        "-ngld", "99",
    ])
    log_path = log_dir / f"{label}.log"
    print(f"\n=== [{label}] ngl={ngl} ot={ot_regex} ===", flush=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    prompts_out = []
    try:
        boot_s = wait_health(proc, port)
        print(f"  Server healthy in {boot_s:.1f}s!", flush=True)
        for pid, prompt, n_pred in PROMPTS:
            t0 = time.perf_counter()
            resp = post_completion(port, prompt, n_pred)
            wall_s = time.perf_counter() - t0
            tim = resp.get("timings", {})
            pp_n = int(tim.get("prompt_n", 0))
            pp_ms = float(tim.get("prompt_ms", 0.0))
            tg_n = int(tim.get("predicted_n", 0))
            tg_ms = float(tim.get("predicted_ms", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            pp_tps = round(pp_n / (pp_ms / 1000.0), 2) if pp_ms > 0 else 0.0
            tg_tps = round(tg_n / (tg_ms / 1000.0), 3) if tg_ms > 0 else 0.0
            txt = resp.get("content", "")
            prompts_out.append({
                "id": pid,
                "pp_n": pp_n, "pp_ms": round(pp_ms, 2), "pp_tok_s": pp_tps,
                "pred_n": tg_n, "pred_ms": round(tg_ms, 2), "decode_tok_s": tg_tps,
                "draft_n": dn, "draft_acc": da, "wall_s": round(wall_s, 2),
                "text_sample": txt[:240],
            })
            print(
                f"  {pid:22s}: pp={pp_tps:6.1f} tok/s | tg={tg_tps:7.3f} tok/s ({tg_n:3d}t, {tg_ms:6.1f}ms) | acc={da:3d}/{dn:3d}",
                flush=True,
            )
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_f.close()

    p6 = prompts_out[:6]
    agg6 = round(sum(p["pred_n"] for p in p6) / (sum(p["pred_ms"] for p in p6) / 1000.0), 3)
    warm2 = round(sum(p["pred_n"] for p in p6[-2:]) / (sum(p["pred_ms"] for p in p6[-2:]) / 1000.0), 3)
    peak_tg = max(p["decode_tok_s"] for p in prompts_out)
    tot_da = sum(p["draft_acc"] for p in prompts_out)
    tot_dn = sum(p["draft_n"] for p in prompts_out)
    print(
        f"==> [{label}] 6T_AGG={agg6:.3f} | WARM={warm2:.3f} | PEAK={peak_tg:.3f} | "
        f"LUMI128={prompts_out[6]['decode_tok_s']:.3f} | MATH={prompts_out[7]['decode_tok_s']:.3f} | acc={tot_da}/{tot_dn}",
        flush=True,
    )
    for p in prompts_out:
        if p["id"] in ("code_dijkstra", "lumi_edit_events_128", "math_quality_gate"):
            print(f"    QUALITY [{p['id']}]: {p['text_sample'][:180]!r}", flush=True)
    return {
        "label": label, "ngl": ngl, "boot_s": round(boot_s, 2),
        "agg6_tok_s": agg6, "warm_tok_s": warm2, "peak_tok_s": peak_tg,
        "lumi128_tok_s": prompts_out[6]["decode_tok_s"],
        "math_tok_s": prompts_out[7]["decode_tok_s"],
        "draft_acc": f"{tot_da}/{tot_dn}", "prompts": prompts_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "mac_studio_kimi_336e_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    results = []
    # Keep ALL 93 backbone/KDA/DSA layers on Metal (-ngl 99 so DSpark device-buffer works natively!),
    # and pin only the last 19 or 25 MoE expert layers to 32-core M3 Ultra CPU NEON SDOT in unified RAM
    # so Metal stays safely inside macOS's default ~192 GiB wired_limit_mb with ZERO sudo & ZERO SSD!
    candidates = [
        (99, r"blk\.(7[4-9]|8[0-9]|9[0-2])\.ffn_.*_exps\.=CPU", "mac_studio_m3ultra_336e_v12_2_m73_c19"),
        (99, r"blk\.(6[8-9]|7[0-9]|8[0-9]|9[0-2])\.ffn_.*_exps\.=CPU", "mac_studio_m3ultra_336e_v12_2_m67_c25"),
    ]
    for ngl, ot_re, label in candidates:
        try:
            r = run_one(args.server, args.model, args.draft, args.port, ngl, label, log_dir, ot_regex=ot_re)
            results.append(r)
            # Also compare against v11 scalar Metal (NO_MM_ID=1) on the exact same split!
            r_old = run_one(
                args.server, args.model, args.draft, args.port, ngl,
                label.replace("v12_2", "v11_scalar"), log_dir, ot_regex=ot_re,
                extra_env={"GEOTIER_E8RM13_NO_MM_ID": "1"},
            )
            results.append(r_old)
            break
        except Exception as exc:
            print(f"[warn] {label} failed: {exc}", flush=True)
            log_tail = (log_dir / f"{label}.log").read_text(errors="ignore")[-1200:]
            print(f"  log tail:\n{log_tail}", flush=True)

    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved Mac Studio 256 GB Kimi-336E results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
