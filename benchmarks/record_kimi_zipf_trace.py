#!/usr/bin/env python3
"""
Record Kimi-K3.1-Pro-E8RM13's exact 896-expert coding+math routing trace (MCT1 format)
using llama-server + LLAMA_MOE_CACHE_TRACE on a held-out calibration corpus.

Important:
  - Runs with TargetMass/Nucleus DISABLED (p=1.0) so ALL top-16 router-selected experts
    per layer are faithfully recorded for every prefill & decode token!
  - Uses -ub 64 and LLAMA_MOE_CACHE_MAX_BATCH=64 so prefill tokens AND decode tokens
    go through the llama_moe_cache trace hook.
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
    raise RuntimeError(f"llama-server did not become healthy within {timeout_s}s")


def post_completion(port: int, prompt: str, n_predict: int) -> dict:
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600.0) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True, help="JSON list of calibration prompts/segments")
    ap.add_argument("--trace-out", required=True)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--t1-mib", type=int, default=61440)
    ap.add_argument("--t2-mib", type=int, default=180224)
    ap.add_argument("--n-predict", type=int, default=1)
    ap.add_argument("--max-segments", type=int, default=36)
    ap.add_argument("--max-chars", type=int, default=420, help="Truncate each segment to fit 1 single 128-token ubatch")
    ap.add_argument("--ub", type=int, default=128)
    args = ap.parse_args()

    raw_calib = json.loads(Path(args.calib).read_text(encoding="utf-8"))
    if isinstance(raw_calib, dict):
        segments = raw_calib.get("segments") or raw_calib.get("prompts") or list(raw_calib.values())
    else:
        segments = raw_calib
    prompts: list[str] = []
    for item in segments[: args.max_segments]:
        if isinstance(item, str):
            txt = item
        elif isinstance(item, dict):
            txt = str(item.get("prompt") or item.get("text") or item.get("content") or "")
        else:
            txt = ""
        txt = txt.strip()
        if txt:
            if args.max_chars > 0 and len(txt) > args.max_chars:
                txt = txt[: args.max_chars]
            prompts.append(txt)
    print(f"Loaded {len(prompts)} calibration segments (max_chars={args.max_chars}, ub={args.ub}) from {args.calib}", flush=True)

    trace_path = Path(args.trace_out)
    if trace_path.exists():
        trace_path.unlink()

    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_TRACE"] = str(trace_path)
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_MAX_BATCH"] = str(args.ub)
    env["LLAMA_MOE_READER_THREADS"] = "32"
    env["LLAMA_MOE_RAM_CACHE_MIB"] = str(args.t2_mib)
    env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
    env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = "0"
    # Disable nucleus / target-mass pruning so EVERY top-16 expert is faithfully logged!
    env.pop("LLAMA_MOE_TARGET_MASS", None)
    env["LLAMA_MOE_NUCLEUS_P"] = "1.0"

    cmd = [
        args.server,
        "-m", args.model,
        "-ngl", "99",
        "-ot", r"\.ffn_.*_exps\.=CPU",
        "--moe-cache-mib", str(args.t1_mib),
        "-c", "2048",
        "-b", "2048",
        "-ub", str(args.ub),
        "-t", "16",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--no-warmup",
    ]
    log_path = trace_path.with_suffix(".server.log")
    print(f"Launching llama-server for trace recording -> {trace_path}", flush=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    total_pp = 0
    total_tg = 0
    t_start = time.perf_counter()
    try:
        boot_s = wait_health(args.port)
        print(f"llama-server healthy in {boot_s:.1f}s", flush=True)
        for i, p in enumerate(prompts, 1):
            t0 = time.perf_counter()
            resp = post_completion(args.port, p, args.n_predict)
            dt = time.perf_counter() - t0
            tim = resp.get("timings", {})
            pp_n = int(tim.get("prompt_n", 0))
            tg_n = int(tim.get("predicted_n", 0))
            total_pp += pp_n
            total_tg += tg_n
            sz_mb = trace_path.stat().st_size / (1024 * 1024) if trace_path.exists() else 0.0
            print(
                f"  [{i:2d}/{len(prompts)}] pp={pp_n:4d} tg={tg_n:2d} in {dt:5.1f}s | "
                f"cum={total_pp + total_tg:6d} tok | trace={sz_mb:5.2f} MiB",
                flush=True,
            )
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    total_s = time.perf_counter() - t_start
    sz_mb = trace_path.stat().st_size / (1024 * 1024) if trace_path.exists() else 0.0
    print(
        f"TRACE COMPLETE: {total_pp} pp + {total_tg} tg = {total_pp + total_tg} tokens in {total_s:.1f}s "
        f"-> {trace_path} ({sz_mb:.2f} MiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
