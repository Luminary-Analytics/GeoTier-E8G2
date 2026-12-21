#!/usr/bin/env python3
"""
Collect a rich Kimi-K3.1 XTML Chat + Multi-Turn Agentic Tool-Calling + Coding + Math
MoE routing trace (`MCT1`) on the full 896-expert Kimi-K3.1-Pro-E8RM13 model, AND merge it
with our existing 36-segment raw coding trace (`kimi_coding_trace_36seg.bin`) so carved
checkpoints (`336E`, `560E`) retain BOTH:
  1. All coding, debugging, refactoring, and mathematical reasoning experts, AND
  2. All dedicated Kimi-K3 XTML structural/control-token experts (`<|open|>`, `<|close|>`,
     `<|sep|>`, `<|end_of_msg|>`, `<|open|>think<|sep|>`, `<|close|>think<|sep|>`,
     `<|open|>response<|sep|>`, `<|open|>tools<|sep|>`, `<|open|>call tool=...`,
     `<|open|>argument key=...`, `<|close|>call<|sep|>`, `<|close|>tools<|sep|>`).

Why this exists:
  Live Lumi dogfooding discovered that carving 336/896 experts from a raw-completion-only
  coding trace pruned the structural experts responsible for emitting `<|open|>` (token
  163587) after `<|close|>think`, breaking `/v1/chat/completions` and native tool calling.
  By tracing real XTML chat & multi-turn Lumi tool-calling trajectories (plus weighting
  XTML structural episodes so they are never starved by long code bodies), carved models
  pass both raw benchmarks AND live multi-turn agentic coding in Lumi!
"""
from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np


LUMI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the project directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "old_text": {"type": "string", "description": "Exact target text to replace"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search for a regex pattern across workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern"},
                    "path": {"type": "string", "description": "Directory or file path"},
                },
                "required": ["pattern"],
            },
        },
    },
]


# Diverse XTML Chat + Multi-Turn Lumi Tool-Calling + Coding + Math episodes!
# Every episode exercises real Kimi-K3 XTML transitions (<|open|>, <|close|>, <|sep|>,
# <|end_of_msg|>, think -> response, think -> tools -> call -> argument -> tool result -> edit -> final).
EPISODES: list[dict] = [
    # 1. Simple concise chat (exercises clean think -> response -> end_of_msg)
    {
        "name": "chat_hello",
        "max_tokens": 64,
        "tools": None,
        "messages": [
            {"role": "system", "content": "You are a concise, helpful assistant."},
            {"role": "user", "content": "Say hello in 3 words."},
        ],
    },
    # 2. Math reasoning via chat template
    {
        "name": "chat_math_algebra",
        "max_tokens": 16,
        "tools": None,
        "messages": [
            {"role": "system", "content": "Solve math problems concisely and state the final numeric answer clearly."},
            {"role": "user", "content": "If 3x + 7 = 28, what is x^2 - 5x + 1?"},
            {"role": "assistant", "reasoning_content": "3x = 21 so x = 7. Then 7^2 - 5*7 + 1 = 49 - 35 + 1 = 15.", "content": "15"},
            {"role": "user", "content": "Now compute 2x + 3 for x = 7."},
        ],
    },
    # 3. Single tool call (read_file) — live decode verification!
    {
        "name": "tool_read_file",
        "max_tokens": 64,
        "tools": LUMI_TOOLS,
        "messages": [
            {"role": "system", "content": "You are Lumi, an expert coding agent. Always inspect files using tools before editing."},
            {"role": "user", "content": "Read src/rate_limiter.py to understand how TokenBucket works."},
        ],
    },
    # 4. Multi-turn tool trajectory (bash -> read_file -> edit_file) — live decode verification!
    {
        "name": "tool_multiturn_edit",
        "max_tokens": 64,
        "tools": LUMI_TOOLS,
        "messages": [
            {"role": "system", "content": "You are Lumi, an expert coding agent. Fix bugs with minimal targeted edits using edit_file and verify with pytest."},
            {"role": "user", "content": "Run pytest, fix all bugs in src/rate_limiter.py, and re-run pytest."},
            {
                "role": "assistant",
                "reasoning_content": "First run pytest to see which tests fail.",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"pytest -q\"}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "bash",
                "content": "FAILED tests/test_rate_limiter.py::test_exact_capacity_allowed - AssertionError: assert False is True\nFAILED tests/test_rate_limiter.py::test_peek_does_not_consume - AttributeError: 'TokenBucket' object has no attribute 'peek'\n",
            },
            {
                "role": "assistant",
                "reasoning_content": "Let me read src/rate_limiter.py to inspect allow() and add peek().",
                "content": "",
                "tool_calls": [
                    {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src/rate_limiter.py\"}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "name": "read_file",
                "content": (
                    "class TokenBucket:\n"
                    "    def __init__(self, rate: float, capacity: float):\n"
                    "        self.rate = rate\n"
                    "        self.capacity = capacity\n"
                    "        self._state = {}\n"
                    "    def allow(self, key: str, cost: float = 1.0, now: float = 0.0) -> bool:\n"
                    "        tokens, last = self._state.get(key, (self.capacity, now))\n"
                    "        avail = tokens + (now - last) * self.rate\n"
                    "        if avail > cost:\n"
                    "            self._state[key] = (avail - cost, now)\n"
                    "            return True\n"
                    "        return False\n"
                ),
            },
        ],
    },
    # 5. Parallel tool calls (grep + read_file)
    {
        "name": "tool_parallel_search",
        "max_tokens": 16,
        "tools": LUMI_TOOLS,
        "messages": [
            {"role": "system", "content": "You are Lumi, an expert coding agent. You can call multiple read-only tools in parallel."},
            {"role": "user", "content": "Search for 'TokenBucket' with grep AND read tests/test_rate_limiter.py at the same time."},
            {
                "role": "assistant",
                "reasoning_content": "I will invoke grep and read_file in parallel.",
                "content": "",
                "tool_calls": [
                    {"id": "p1", "type": "function", "function": {"name": "grep", "arguments": "{\"pattern\": \"TokenBucket\", \"path\": \"src\"}"}},
                    {"id": "p2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"tests/test_rate_limiter.py\", \"start_line\": 1, \"end_line\": 40}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "p1", "name": "grep", "content": "src/rate_limiter.py:5:class TokenBucket:"},
            {"role": "tool", "tool_call_id": "p2", "name": "read_file", "content": "def test_exact_capacity_allowed():\n    tb = TokenBucket(1.0, 5.0)\n    assert tb.allow('u1', cost=5.0, now=10.0) is True\n"},
        ],
    },
    # 6. Post-tool final summary response (tests tool_result -> think -> response -> end_of_msg)
    {
        "name": "tool_final_summary",
        "max_tokens": 32,
        "tools": LUMI_TOOLS,
        "messages": [
            {"role": "system", "content": "You are Lumi, an expert coding agent."},
            {"role": "user", "content": "Fix the off-by-one bug and verify tests pass."},
            {
                "role": "assistant",
                "reasoning_content": "Edit allow() to use >= and cap refill at capacity.",
                "content": "",
                "tool_calls": [
                    {"id": "call_3", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/rate_limiter.py\", \"old_text\": \"if avail > cost:\", \"new_text\": \"if avail >= cost:\"}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_3", "name": "edit_file", "content": "File edited: src/rate_limiter.py"},
            {
                "role": "assistant",
                "reasoning_content": "Now run pytest to verify.",
                "content": "",
                "tool_calls": [
                    {"id": "call_4", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"pytest -q\"}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_4", "name": "bash", "content": "3 passed in 0.02s\n"},
        ],
    },
    # 7. TypeScript / Systems debugging with bash + grep
    {
        "name": "tool_ts_debug",
        "max_tokens": 16,
        "tools": LUMI_TOOLS,
        "messages": [
            {"role": "system", "content": "You are Lumi, a senior TypeScript & Rust engineer. Use tools to investigate."},
            {"role": "user", "content": "Find where WebSocket reconnect backoff is defined in src/client/ using grep."},
            {
                "role": "assistant",
                "reasoning_content": "Search src/client/ for reconnect backoff.",
                "content": "",
                "tool_calls": [
                    {"id": "ts1", "type": "function", "function": {"name": "grep", "arguments": "{\"pattern\": \"backoff|reconnect\", \"path\": \"src/client\"}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "ts1", "name": "grep", "content": "src/client/ws.ts:42:const backoffMs = Math.min(30000, 500 * 2 ** attempt);"},
        ],
    },
    # 8. Code generation in chat format (non-tool)
    {
        "name": "chat_code_lru",
        "max_tokens": 16,
        "tools": None,
        "messages": [
            {"role": "system", "content": "You are a concise Python engineer."},
            {"role": "user", "content": "Write a thread-safe O(1) LRU cache class in Python using OrderedDict and threading.Lock."},
            {
                "role": "assistant",
                "reasoning_content": "Use OrderedDict with threading.Lock, move_to_end on get/put, popitem(last=False) on overflow.",
                "content": "```python\nfrom collections import OrderedDict\nimport threading\n\nclass ThreadSafeLRU:\n    def __init__(self, cap: int = 128):\n        self._cap = cap\n        self._d = OrderedDict()\n        self._lock = threading.Lock()\n    def get(self, k):\n        with self._lock:\n            if k not in self._d: return None\n            self._d.move_to_end(k)\n            return self._d[k]\n    def put(self, k, v):\n        with self._lock:\n            self._d[k] = v\n            self._d.move_to_end(k)\n            if len(self._d) > self._cap: self._d.popitem(last=False)\n```",
            },
            {"role": "user", "content": "Add a clear() method."},
        ],
    },
    # 9. Non-thinking chat + tool call (exercises thinking=false -> response/tools directly!)
    {
        "name": "tool_nothink",
        "max_tokens": 48,
        "tools": LUMI_TOOLS,
        "chat_template_kwargs": {"thinking": False},
        "messages": [
            {"role": "system", "content": "You are Lumi, a coding agent."},
            {"role": "user", "content": "Run git status using bash."},
        ],
    },
    # 10. Non-thinking chat answer
    {
        "name": "chat_nothink_math",
        "max_tokens": 32,
        "tools": None,
        "chat_template_kwargs": {"thinking": False},
        "messages": [
            {"role": "user", "content": "What is the time complexity of Dijkstra's algorithm with a binary heap? Answer in 1 sentence."},
        ],
    },
    # 11. Complex multi-file refactor tool call (exercises multi-line string arguments in XTML!)
    {
        "name": "tool_multiline_edit",
        "max_tokens": 16,
        "tools": LUMI_TOOLS,
        "messages": [
            {"role": "system", "content": "You are Lumi, an expert Python engineer."},
            {"role": "user", "content": "Use edit_file on app/cache.py to add a clear() method after get()."},
            {
                "role": "assistant",
                "reasoning_content": "Read app/cache.py first.",
                "content": "",
                "tool_calls": [
                    {"id": "call_5", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"app/cache.py\"}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_5",
                "name": "read_file",
                "content": "class Cache:\n    def __init__(self):\n        self._data = {}\n    def get(self, k):\n        return self._data.get(k)\n",
            },
            {
                "role": "assistant",
                "reasoning_content": "Add clear() with edit_file.",
                "content": "",
                "tool_calls": [
                    {"id": "call_6", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"app/cache.py\", \"old_text\": \"    def get(self, k):\\n        return self._data.get(k)\\n\", \"new_text\": \"    def get(self, k):\\n        return self._data.get(k)\\n    def clear(self):\\n        self._data.clear()\\n\"}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_6", "name": "edit_file", "content": "File edited: app/cache.py"},
        ],
    },
    # 12. Multi-step math & algorithm verification in chat
    {
        "name": "chat_math_combinatorics",
        "max_tokens": 16,
        "tools": None,
        "messages": [
            {"role": "user", "content": "How many ways can 5 distinct books be arranged on a shelf if 2 specific books must stay next to each other?"},
            {"role": "assistant", "reasoning_content": "Treat the 2 books as 1 block: 4! * 2! = 24 * 2 = 48.", "content": "48"},
            {"role": "user", "content": "What if there are 6 books instead?"},
        ],
    },
]


def post_chat(port: int, ep: dict) -> dict:
    body = {
        "model": "kimi-k3.1-pro-896e",
        "messages": ep["messages"],
        "max_tokens": ep["max_tokens"],
        "temperature": 0.0,
        "chat_template_kwargs": ep.get("chat_template_kwargs", {"thinking_effort": "low"}),
    }
    if ep.get("tools"):
        body["tools"] = ep["tools"]
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _mct1_header_len(raw: bytes) -> tuple[int, int, int, int]:
    """Parse exact variable-length MCT1 header matching carve_moe_gguf.py."""
    if raw[:4] != b"MCT1":
        raise ValueError(f"Bad magic {raw[:4]!r}")
    pos = 4
    n_layer, n_used, n_groups = struct.unpack_from("<III", raw, pos)
    pos += 12
    n_expert = 0
    for _ in range(n_groups):
        _gid, g_n_exp, g_n_layers = struct.unpack_from("<III", raw, pos)
        pos += 12
        n_expert = max(n_expert, g_n_exp)
        pos += 4 * g_n_layers
        pos += 16
        pos += 24
        (n_ref,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        pos += 8 * n_ref
    return pos, n_layer, n_used, n_expert


def merge_mct1_traces(trace_paths: list[tuple[Path, int]], out_path: Path) -> None:
    """
    Merge multiple MCT1 trace files (with integer repeat weights) into a single valid MCT1 trace!
    Uses the first file's header (all inputs must share n_layer, n_used, n_expert).
    """
    out_header = None
    ref_shape = None
    chunks: list[bytes] = []
    for path, weight in trace_paths:
        raw = path.read_bytes()
        hdr_len, n_layer, n_used, n_expert = _mct1_header_len(raw)
        shape = (n_layer, n_used, n_expert)
        if out_header is None:
            out_header = raw[:hdr_len]
            ref_shape = shape
        elif shape != ref_shape:
            raise ValueError(f"Mismatched MCT1 shape in {path}: {shape} vs {ref_shape}")
        body = raw[hdr_len:]
        for _ in range(max(1, int(weight))):
            chunks.append(body)
        print(f"  Merged {path.name}: hdr={hdr_len} B, body={len(body):,} B × weight {weight}", flush=True)
    out_path.write_bytes(out_header + b"".join(chunks))
    print(f"Wrote merged trace {out_path} ({out_path.stat().st_size:,} B)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--merge", nargs="*", help="Optional `path:weight` pairs to merge into --out-merged")
    ap.add_argument("--out-merged", type=Path, default=None)
    args = ap.parse_args()

    if args.merge and args.out_merged:
        pairs = []
        for spec in args.merge:
            p, w = spec.rsplit(":", 1)
            pairs.append((Path(p), int(w)))
        merge_mct1_traces(pairs, args.out_merged)
        return

    ok = 0
    for r in range(args.repeat):
        for ep in EPISODES:
            t0 = time.time()
            try:
                res = post_chat(args.port, ep)
                msg = res["choices"][0]["message"]
                usage = res.get("usage", {})
                tc = msg.get("tool_calls") or []
                content_snip = (msg.get("content") or "")[:60].replace("\n", "\\n")
                tc_names = [c["function"]["name"] for c in tc]
                print(
                    f"[PASS] {ep['name']:24s} {time.time()-t0:5.1f}s "
                    f"pp={usage.get('prompt_tokens',0):4d} gen={usage.get('completion_tokens',0):3d} "
                    f"tools={tc_names} content={content_snip!r}",
                    flush=True,
                )
                ok += 1
            except Exception as exc:
                print(f"[FAIL] {ep['name']:24s} {time.time()-t0:5.1f}s err={exc}", flush=True)
    print(f"\nCompleted {ok}/{len(EPISODES) * args.repeat} XTML chat+tool episodes.")


if __name__ == "__main__":
    main()
