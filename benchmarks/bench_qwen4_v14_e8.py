#!/usr/bin/env python3
"""
Strict Quality, Execution, Native Tool-Calling, Vision, and Speed Gate
for GeoField-Qwen4-35B-A3B-v14 (E8G2 and E8RM13) + MTP + mmproj.
Zero external dependencies (stdlib Python 3 only).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import struct
import time
import urllib.request
import zlib
from pathlib import Path


def chat(base_url: str, messages: list[dict], *, tools: list[dict] | None = None, max_tokens: int = 768, temp: float = 0.0) -> dict:
    payload: dict = {
        "model": "qwen4",
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    body["_wall_s"] = round(time.monotonic() - t0, 3)
    return body


def make_shapes_png_b64() -> str:
    """Create a crisp 320x160 PNG with 4 red squares on top and 3 blue squares on bottom."""
    w, h = 320, 160
    rows = []
    for y in range(h):
        row = bytearray(1 + w * 3)
        row[0] = 0
        for x in range(w):
            r, g, b = 255, 255, 255
            # Top row: 4 red squares (y in 20..60, x in [20..60, 95..135, 170..210, 245..285])
            if 20 <= y < 60:
                for sx in (20, 95, 170, 245):
                    if sx <= x < sx + 40:
                        r, g, b = 220, 30, 30
            # Bottom row: 3 blue squares (y in 95..135, x in [45..85, 140..180, 235..275])
            if 95 <= y < 135:
                for sx in (45, 140, 235):
                    if sx <= x < sx + 40:
                        r, g, b = 30, 70, 220
            idx = 1 + x * 3
            row[idx] = r
            row[idx + 1] = g
            row[idx + 2] = b
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(ctype: bytes, cdata: bytes) -> bytes:
        crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        return struct.pack(">I", len(cdata)) + ctype + cdata + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


MATH_TESTS = [
    ("algebra_gate", "Solve 3x + 7 = 28 for x, then compute x^2 - 5x + 1. End with 'FINAL: <integer>'.", "15"),
    ("mod_pow", "Compute (7^13) mod 100. End with 'FINAL: <integer>'.", "7"),
    ("combinatorics", "How many distinct 4-letter strings can be formed by rearranging the letters of 'AABC'? End with 'FINAL: <integer>'.", "12"),
    ("gsm_trains", "A train leaves at 60 mph and travels for 2.5 hours, then speeds up to 80 mph for 1.5 hours. How many total miles did it travel? End with 'FINAL: <integer>'.", "270"),
    ("gsm_widgets", "A factory makes 18 widgets per hour. After 4 hours, 9 widgets are found defective and discarded, and the remaining widgets are packed equally into boxes of 9. How many boxes are filled? End with 'FINAL: <integer>'.", "7"),
    ("sum_squares", "What is the sum of the squares of the first 10 positive integers (1^2 + 2^2 + ... + 10^2)? End with 'FINAL: <integer>'.", "385"),
    ("gcd_lcm", "Compute LCM(24, 36) + GCD(84, 126). End with 'FINAL: <integer>'.", "114"),
    ("percent", "An item costs $250. It is discounted by 20%, and then a 10% sales tax is applied to the discounted price. What is the final price in dollars? End with 'FINAL: <integer>'.", "220"),
    ("fib_12", "With F(1)=1, F(2)=1, F(n)=F(n-1)+F(n-2), what is F(12)? End with 'FINAL: <integer>'.", "144"),
    ("system_eq", "If 2a + 3b = 29 and 5a - b = 30, what is a * b? End with 'FINAL: <integer>'.", "35"),
]

CODE_TESTS = [
    (
        "dijkstra",
        "Write a Python function `dijkstra(n, edges, src)` where `edges` is a list of `(u, v, w)` directed weighted edges (w >= 0). Return a list of length `n` with shortest distances from `src` (`float('inf')` if unreachable). Output only a ```python code block.",
        """
assert dijkstra(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0, 3, 1, 4]
assert dijkstra(3, [(0,1,2)], 0) == [0, 2, float('inf')]
""",
    ),
    (
        "lru_cache",
        "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if missing) and `put(key: int, value: int) -> None`, both O(1). Output only a ```python code block.",
        """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40
""",
    ),
    (
        "merge_intervals",
        "Write a Python function `merge_intervals(intervals)` that merges overlapping `[start, end]` intervals and returns them sorted. Output only a ```python code block.",
        """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
""",
    ),
    (
        "toposort",
        "Write a Python function `topo_sort(n, edges)` returning a valid topological order of nodes `0..n-1` for directed edges `(u, v)`, or `[]` if a cycle exists. Output only a ```python code block.",
        """
order = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])
assert len(order) == 4 and set(order) == {0,1,2,3}
assert order.index(0) < order.index(1) < order.index(3)
assert order.index(0) < order.index(2) < order.index(3)
assert topo_sort(2, [(0,1),(1,0)]) == []
""",
    ),
    (
        "edit_distance",
        "Write a Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance. Output only a ```python code block.",
        """
assert edit_distance("horse", "ros") == 3
assert edit_distance("intention", "execution") == 5
assert edit_distance("", "abc") == 3
""",
    ),
    (
        "fenwick",
        "Write a Python class `FenwickTree(n: int)` supporting 0-indexed `add(i, delta)` and inclusive `prefix_sum(i)` plus `range_sum(l, r)` in O(log n). Output only a ```python code block.",
        """
ft = FenwickTree(6)
for i, v in enumerate([3, 2, -1, 6, 5, 4]):
    ft.add(i, v)
assert ft.prefix_sum(3) == 10
assert ft.range_sum(1, 4) == 12
ft.add(2, 5)
assert ft.range_sum(1, 4) == 17
""",
    ),
    (
        "token_bucket",
        "Write a Python class `TokenBucket(capacity: float, refill_rate: float, now: float = 0.0)` with `allow(cost: float, now: float) -> bool` handling backward clock jumps safely (`max(0.0, now - last)`), capping tokens at `capacity`, and deducting only when `tokens >= cost`. Output only a ```python code block.",
        """
tb = TokenBucket(10.0, 2.0, now=100.0)
assert tb.allow(6.0, now=100.0) is True
assert tb.allow(5.0, now=100.0) is False
assert tb.allow(5.0, now=95.0) is False
assert tb.allow(5.0, now=101.0) is True
assert tb.allow(10.0, now=200.0) is True
""",
    ),
    (
        "lis",
        "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the strictly longest increasing subsequence in O(n log n). Output only a ```python code block.",
        """
assert lis_length([10,9,2,5,3,7,101,18]) == 4
assert lis_length([0,1,0,3,2,3]) == 4
assert lis_length([7,7,7,7]) == 1
assert lis_length([]) == 0
""",
    ),
]

LUMI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the workspace.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read a file from the workspace.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_edit",
            "description": "Edit a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["path", "old", "new"],
            },
        },
    },
]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def extract_final_int(text: str) -> str:
    m = re.search(r"FINAL:\s*\$?(-?\d+)", text)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8098")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    results: dict = {"tag": args.tag, "math": [], "code": [], "tool_call": {}, "vision": {}, "speeds": []}

    # 1. Math Gate (10 problems)
    math_pass = 0
    for name, prompt, expected in MATH_TESTS:
        r = chat(args.base_url, [{"role": "user", "content": prompt}], max_tokens=512)
        msg = r["choices"][0]["message"].get("content") or ""
        got = extract_final_int(msg)
        ok = (got == expected)
        if ok:
            math_pass += 1
        t = r.get("timings") or {}
        if t.get("predicted_per_second"):
            results["speeds"].append(t["predicted_per_second"])
        results["math"].append({
            "id": name, "pass": ok, "expected": expected, "got": got,
            "tok_s": round(t.get("predicted_per_second", 0.0), 2),
            "draft_acc": round(t.get("draft_n_accepted", 0) / max(1, t.get("draft_n", 1)), 3) if t.get("draft_n") else None,
        })
        print(f"  [math] {name:15s}: {'PASS' if ok else 'FAIL'} (got={got}, exp={expected}) | {t.get('predicted_per_second',0):.1f} tok/s", flush=True)

    # 2. Executable Coding Gate (8 algorithmic problems)
    code_pass = 0
    for name, prompt, tests in CODE_TESTS:
        r = chat(args.base_url, [{"role": "user", "content": prompt}], max_tokens=768)
        msg = r["choices"][0]["message"].get("content") or ""
        code = extract_code(msg)
        err = ""
        ok = False
        try:
            ns: dict = {}
            exec(code, ns)
            exec(tests, ns)
            ok = True
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        if ok:
            code_pass += 1
        t = r.get("timings") or {}
        if t.get("predicted_per_second"):
            results["speeds"].append(t["predicted_per_second"])
        results["code"].append({
            "id": name, "pass": ok, "error": err,
            "tok_s": round(t.get("predicted_per_second", 0.0), 2),
        })
        print(f"  [code] {name:15s}: {'PASS' if ok else 'FAIL'} {err[:60]} | {t.get('predicted_per_second',0):.1f} tok/s", flush=True)

    # 3. Native Parallel OpenAI Tool Calling Gate (Lumi style)
    r_tc = chat(
        args.base_url,
        [
            {"role": "system", "content": "You are Lumi, an autonomous coding agent. Use parallel tool calls to gather context efficiently."},
            {"role": "user", "content": "Tests are failing in our repo. In parallel right now, run `pytest -q`, read `src/rate_limiter.py`, and read `tests/test_rate_limiter.py`."},
        ],
        tools=LUMI_TOOLS,
        max_tokens=512,
    )
    msg_tc = r_tc["choices"][0]["message"]
    tcs = msg_tc.get("tool_calls") or []
    tc_names = [c["function"]["name"] for c in tcs]
    tc_ok = ("bash" in tc_names and tc_names.count("file_read") >= 2)
    t_tc = r_tc.get("timings") or {}
    results["tool_call"] = {
        "pass": tc_ok,
        "calls": tc_names,
        "count": len(tcs),
        "tok_s": round(t_tc.get("predicted_per_second", 0.0), 2),
        "prefill_tok_s": round(t_tc.get("prompt_per_second", 0.0), 2),
    }
    print(f"  [tool] parallel_3     : {'PASS' if tc_ok else 'FAIL'} calls={tc_names} | {t_tc.get('predicted_per_second',0):.1f} tok/s (pp {t_tc.get('prompt_per_second',0):.1f})", flush=True)

    # 4. Multimodal Vision Gate (4 red squares + 3 blue squares)
    img_b64 = make_shapes_png_b64()
    r_vis = chat(
        args.base_url,
        [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": "Count the exact number of red squares and blue squares in this image. Reply with 'RED=<n> BLUE=<m>'."},
            ],
        }],
        max_tokens=256,
    )
    vis_msg = r_vis["choices"][0]["message"].get("content") or ""
    vis_ok = ("4" in vis_msg and "3" in vis_msg)
    t_vis = r_vis.get("timings") or {}
    results["vision"] = {
        "pass": vis_ok,
        "reply": vis_msg[:200],
        "tok_s": round(t_vis.get("predicted_per_second", 0.0), 2),
    }
    print(f"  [vis ] shapes_4r_3b   : {'PASS' if vis_ok else 'FAIL'} reply={vis_msg[:80]!r} | {t_vis.get('predicted_per_second',0):.1f} tok/s", flush=True)

    avg_speed = sum(results["speeds"]) / max(1, len(results["speeds"]))
    results["summary"] = {
        "math_pass": f"{math_pass}/{len(MATH_TESTS)}",
        "code_pass": f"{code_pass}/{len(CODE_TESTS)}",
        "tool_call_pass": tc_ok,
        "vision_pass": vis_ok,
        "mean_decode_tok_s": round(avg_speed, 2),
        "peak_decode_tok_s": round(max(results["speeds"], default=0.0), 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
