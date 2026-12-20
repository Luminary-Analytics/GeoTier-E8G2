#!/usr/bin/env python3
"""
Standardized Coding (HumanEval, 164 problems, real exec() pass@1) and Math (GSM8K)
benchmark harness for llama-cpp-e8g2 models & GeoTier-Nucleus dynamic top-p routing.

Starts llama-server on 127.0.0.1, evaluates problems concurrently via /v1/completions
and /v1/chat/completions (greedy temp=0), executes HumanEval unit tests in isolated
subprocesses with strict timeouts, and saves full reproducible JSON results.

Usage:
    python3 bench_coding_math_suite.py \
      --server ~/Repos/llama-cpp-e8g2/build/bin/llama-server \
      --model ~/models/e8g2_bench/olmoe-E8G2-pgd.gguf \
      --label "OLMoE-PGD-E8G2" \
      --humaneval 164 --gsm8k 100 \
      --nucleus-p 1.0 \
      --out results.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


def wait_server_healthy(port: int, proc: subprocess.Popen, timeout_s: int = 180) -> None:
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
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def post_json(url: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_humaneval_completion(prompt: str, raw: str, entry_point: str) -> str:
    """Cleanly extract Python function body/code from completion or chat output."""
    text = raw
    # If chat model wrapped in ```python ... ```
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        block = m.group(1)
        if f"def {entry_point}" in block:
            return block
        # Indented body inside fence
        return prompt + block

    # If raw text defines the full function directly
    if f"def {entry_point}(" in text:
        idx = text.find(f"def {entry_point}(")
        # Keep imports from prompt
        header_lines = []
        for ln in prompt.splitlines():
            if ln.startswith(("from ", "import ")):
                header_lines.append(ln)
        return "\n".join(header_lines) + "\n\n" + text[idx:]

    # Standard raw completion: truncate at next top-level def/class/if __name__/comment banner
    stop_markers = ["\ndef ", "\nclass ", "\nif __name__", "\n#", "\n```", "\nprint(", "\nassert "]
    cut = len(text)
    for sm in stop_markers:
        pos = text.find(sm)
        if pos != -1 and pos < cut:
            cut = pos
    body = text[:cut]
    return prompt + body


def run_humaneval_test(code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    full_script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full_script)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-B", tf_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            text=True,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1] if err else f"rc={proc.returncode}")[:180]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:180]
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def eval_humaneval(
    port: int,
    n_problems: int,
    workers: int,
    use_chat: bool,
    max_tokens: int,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    items = [ds[i] for i in range(min(n_problems, len(ds)))]
    t0 = time.time()

    def solve_one(item: dict[str, Any]) -> dict[str, Any]:
        prompt = item["prompt"]
        ep = item["entry_point"]
        if use_chat:
            res = post_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": "local",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are an expert Python programmer. Complete the given Python function cleanly and concisely inside a single ```python code block with no extra commentary.",
                        },
                        {
                            "role": "user",
                            "content": f"Complete this Python function:\n```python\n{prompt}\n```",
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
            )
            raw = res["choices"][0]["message"].get("content") or ""
            gen_toks = res.get("usage", {}).get("completion_tokens", 0)
        else:
            res = post_json(
                f"http://127.0.0.1:{port}/v1/completions",
                {
                    "prompt": prompt,
                    "temperature": 0.0,
                    "n_predict": max_tokens,
                    "stop": ["\ndef ", "\nclass ", "\nif __name__", "\n```", "<|endoftext|>", "<|im_end|>"],
                },
            )
            raw = res.get("content") or res.get("choices", [{}])[0].get("text", "")
            gen_toks = res.get("tokens_predicted", res.get("usage", {}).get("completion_tokens", 0))

        code = extract_humaneval_completion(prompt, raw, ep)
        passed, msg = run_humaneval_test(code, item["test"], ep)
        return {
            "task_id": item["task_id"],
            "passed": passed,
            "error": msg if not passed else "",
            "gen_tokens": gen_toks,
        }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(solve_one, it) for it in items]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: int(r["task_id"].split("/")[1]))
    n_pass = sum(1 for r in results if r["passed"])
    dt = time.time() - t0
    tot_toks = sum(r["gen_tokens"] for r in results)
    return {
        "n_total": len(results),
        "n_pass": n_pass,
        "pass_at_1": round(100.0 * n_pass / max(1, len(results)), 2),
        "wall_s": round(dt, 2),
        "total_gen_tokens": tot_toks,
        "agg_tok_s": round(tot_toks / max(1e-6, dt), 2),
        "items": results,
    }


def extract_gsm8k_gold(answer_str: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_str)
    if not m:
        return ""
    return m.group(1).replace(",", "").strip()


def extract_gsm8k_pred(text: str) -> str:
    # Prefer explicit #### answer or \boxed{...} or "Final answer: ..."
    m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    m = re.search(r"\\boxed\{\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return ""
    return nums[-1].replace(",", "").strip()


def num_equal(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def eval_gsm8k(port: int, n_problems: int, workers: int, max_tokens: int) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [ds[i] for i in range(min(n_problems, len(ds)))]
    t0 = time.time()

    def solve_one(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, item = idx_item
        q = item["question"]
        gold = extract_gsm8k_gold(item["answer"])
        res = post_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": "local",
                "messages": [
                    {
                        "role": "system",
                        "content": "Solve the math problem step by step concisely, and put the final numeric answer at the end after #### (for example: #### 42).",
                    },
                    {"role": "user", "content": q},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            },
        )
        raw = res["choices"][0]["message"].get("content") or ""
        pred = extract_gsm8k_pred(raw)
        ok = num_equal(pred, gold)
        gen_toks = res.get("usage", {}).get("completion_tokens", 0)
        return {"idx": idx, "gold": gold, "pred": pred, "correct": ok, "gen_tokens": gen_toks}

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(solve_one, (i, it)) for i, it in enumerate(items)]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: r["idx"])
    n_ok = sum(1 for r in results if r["correct"])
    dt = time.time() - t0
    tot_toks = sum(r["gen_tokens"] for r in results)
    return {
        "n_total": len(results),
        "n_correct": n_ok,
        "accuracy": round(100.0 * n_ok / max(1, len(results)), 2),
        "wall_s": round(dt, 2),
        "total_gen_tokens": tot_toks,
        "agg_tok_s": round(tot_toks / max(1e-6, dt), 2),
        "items": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--nucleus-p", type=float, default=1.0)
    ap.add_argument("--nucleus-min-k", type=int, default=1)
    ap.add_argument("--p-shared", type=float, default=None)
    ap.add_argument("--p-vram", type=float, default=None)
    ap.add_argument("--p-ram", type=float, default=None)
    ap.add_argument("--moe-cache-mib", type=int, default=0)
    ap.add_argument("--ram-cache-mib", type=int, default=0)
    ap.add_argument("--direct-io", action="store_true")
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--spec-type", default="draft-dspark")
    ap.add_argument("--draft-n-max", type=int, default=8)
    ap.add_argument("--draft-p-min", type=float, default=0.55)
    ap.add_argument("--humaneval", type=int, default=164)
    ap.add_argument("--humaneval-chat", action="store_true")
    ap.add_argument("--gsm8k", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    env = os.environ.copy()
    if 0.0 < args.nucleus_p < 1.0:
        env["LLAMA_MOE_NUCLEUS_P"] = f"{args.nucleus_p:.4f}"
        env["LLAMA_MOE_NUCLEUS_MIN_K"] = str(args.nucleus_min_k)
        if args.p_shared is not None and args.p_shared > args.nucleus_p:
            env["LLAMA_MOE_P_SHARED"] = f"{args.p_shared:.4f}"
        else:
            env.pop("LLAMA_MOE_P_SHARED", None)
        if args.p_vram is not None and args.p_vram > args.nucleus_p:
            env["LLAMA_MOE_P_VRAM"] = f"{args.p_vram:.4f}"
        else:
            env.pop("LLAMA_MOE_P_VRAM", None)
        if args.p_ram is not None and args.p_ram > args.nucleus_p:
            env["LLAMA_MOE_P_RAM"] = f"{args.p_ram:.4f}"
        else:
            env.pop("LLAMA_MOE_P_RAM", None)
    else:
        env.pop("LLAMA_MOE_NUCLEUS_P", None)
        env.pop("LLAMA_MOE_P_SHARED", None)
        env.pop("LLAMA_MOE_P_VRAM", None)
        env.pop("LLAMA_MOE_P_RAM", None)

    if args.direct_io:
        env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    if args.ram_cache_mib > 0:
        env["LLAMA_MOE_RAM_CACHE_MIB"] = str(args.ram_cache_mib)
        env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
        env["LLAMA_MOE_RAM_CACHE_HALFLIFE"] = "512.0"
    if args.prefetch:
        env["LLAMA_MOE_PREFETCH_LOOKAHEAD"] = "1"
        env["LLAMA_MOE_PREFETCH_RING_MIB"] = "128"

    cmd = [
        args.server,
        "-m", args.model,
        "-ngl", str(args.ngl),
        "-t", str(args.threads),
        "-c", str(args.ctx),
        "-np", str(args.slots),
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if args.moe_cache_mib > 0:
        cmd += ["-ot", "exps=CPU", "--moe-cache-mib", str(args.moe_cache_mib)]
    if args.draft_model:
        cmd += [
            "--spec-type", args.spec_type,
            "--spec-draft-model", args.draft_model,
            "--spec-draft-n-max", str(args.draft_n_max),
            "--spec-draft-p-min", f"{args.draft_p_min:.2f}",
            "-ngld", "99",
        ]
    log_path = Path(args.out).with_suffix(".server.log")
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_server_healthy(args.port, proc)
        out: dict[str, Any] = {
            "label": args.label,
            "model": args.model,
            "size_gb": round(os.path.getsize(args.model) / 1e9, 3),
            "nucleus_p": args.nucleus_p,
            "nucleus_min_k": args.nucleus_min_k,
        }
        if args.humaneval > 0:
            print(f"[{args.label}] Running HumanEval ({args.humaneval} problems, chat={args.humaneval_chat})...", flush=True)
            he = eval_humaneval(args.port, args.humaneval, args.slots, args.humaneval_chat, args.max_tokens)
            out["humaneval"] = he
            print(f"[{args.label}] HumanEval pass@1 = {he['pass_at_1']:.2f}% ({he['n_pass']}/{he['n_total']}) in {he['wall_s']}s ({he['agg_tok_s']} tok/s)", flush=True)
        if args.gsm8k > 0:
            print(f"[{args.label}] Running GSM8K ({args.gsm8k} problems)...", flush=True)
            gs = eval_gsm8k(args.port, args.gsm8k, args.slots, args.max_tokens)
            out["gsm8k"] = gs
            print(f"[{args.label}] GSM8K acc = {gs['accuracy']:.2f}% ({gs['n_correct']}/{gs['n_total']}) in {gs['wall_s']}s ({gs['agg_tok_s']} tok/s)", flush=True)

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
