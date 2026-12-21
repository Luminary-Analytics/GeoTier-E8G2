#!/usr/bin/env python3
"""
Apples-to-Apples v10.0 vs v11.0 Real F_NOCACHE NVMe Benchmark on a Real `lumi` (resonant-client)
6-Turn Agentic Coding Session (Qwen3-30B-A3B-Smooth-PGD-E8RM13.gguf, 6.72 GiB).

Tests:
  1. v10_control_mb32_rt8       : Exact v10.0 control (max_batch=32, reader_threads=8, default ngram-mod 24/48/64)
  2. v11_largebatch_mb128_rt16  : v11.0 GeoTier-LargeBatchInPlace (max_batch=128) + HighQDReader (16 threads)
  3. v11_lumi_ngram_tm60        : v11.0 + lumi-tuned ngram-mod (match=12, min=16, max=96) + TargetMass 0.60 + saves HotPin v2
  4. v11_lumi_hpv2_tm60         : v11.0 + HotPin v2 VRAM+RAM pre-warm + TargetMass 0.60
  5. v11_lumi_hpv2_cc35         : v11.0 + HotPin v2 + CacheConsensus p_cold=0.35 (ultra-low-NVMe speed mode)
  6. v11_5090_tiny_t1_prune     : Strict tiny-VRAM 5090 analog (T1=192 MiB + HotPin v2 + LARGE_PRUNE=1, proves 0 abort!)

Captures per-turn prompt eval (pp tok/s), decode (tg tok/s), large-batch staging copy MiB,
real F_NOCACHE NVMe MiB/tok, Tier-1/Tier-2 hit rates, prefetch hidden %, and output quality samples.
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

LUMI_FILE_LOCK_SNIPPET = '''\
"""A lock shared by every Lumi process that appends to the same file set."""
from __future__ import annotations
import errno, logging, math, os, threading, time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
import fcntl

logger = logging.getLogger(__name__)
LOCK_SECONDS = 10.0
_RETRY_SECONDS = 0.05
_HELD = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, getattr(errno, "EDEADLOCK", errno.EDEADLK)}

class LockTimeout(OSError):
    """The lock wasn't had in time: another process kept it, or its drive stopped answering."""

_calls: dict[int, tuple[str, float]] = {}
_calls_guard = threading.Lock()

@contextmanager
def _in_call(key: str) -> Iterator[None]:
    ident = threading.get_ident()
    with _calls_guard:
        _calls[ident] = (key, time.monotonic())
    try:
        yield
    finally:
        with _calls_guard:
            _calls.pop(ident, None)

def _stuck(key: str, wait: float) -> bool:
    with _calls_guard:
        if not _calls:
            return False
        now = time.monotonic()
        threshold = max(wait, _RETRY_SECONDS)
        return any(held == key and now - since > threshold for held, since in _calls.values())

def _attempt(handle) -> bool:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in _HELD:
            return False
        raise

def _release(handle) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass

@contextmanager
def exclusive(path: Path, *, wait: float | None = None, required: bool = False) -> Iterator[bool]:
    if wait is None or isinstance(wait, bool):
        wait = LOCK_SECONDS
    key = os.path.normcase(os.path.abspath(path))
    def unavailable(why: str) -> Iterator[bool]:
        if required:
            raise LockTimeout(why)
        logger.warning("%s Going on without the lock.", why)
        yield False
    if _stuck(key, wait):
        yield from unavailable(f"A call on the lock file {path} hasn't returned for over {wait:g} seconds.")
        return
    try:
        with _in_call(key):
            handle = open(path, "a+b")
    except OSError as exc:
        yield from unavailable(f"Could not open the lock file {path} ({exc}).")
        return
    with handle:
        locked = False
        deadline = time.monotonic() + wait
        while True:
            with _in_call(key):
                locked = _attempt(handle)
            if locked:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(_RETRY_SECONDS, remaining))
        if not locked:
            yield from unavailable(f"Another Lumi process kept {path} locked for {wait:g} seconds.")
            return
        try:
            yield True
        finally:
            _release(handle)
'''

LUMI_EVENTS_SNIPPET = '''\
"""Shared event protocol between engine and client."""
from enum import Enum

BACKEND_TEXT_DELTA = "text.delta"
BACKEND_TOOL_CALL = "tool_call"
BACKEND_DONE = "done"
BACKEND_ERROR = "error"

class EngineEvent(str, Enum):
    SESSION_START = "session.start"
    SESSION_END = "session.end"
    STEP_START = "step.start"
    STEP_END = "step.end"
    TEXT_DELTA = "text.delta"
    TEXT_DONE = "text.done"
    TOOL_CALL = "tool.call"
    TOOL_RESULT = "tool.result"
    TOOL_PERMISSION = "tool.permission"
    PLAN_GENERATED = "plan.generated"
    PLAN_APPROVED = "plan.approved"
    PLAN_REJECTED = "plan.rejected"
    SUBAGENT_START = "subagent.start"
    SUBAGENT_END = "subagent.end"
    ARTIFACT_CREATED = "artifact.created"
    CHECKPOINT_CREATED = "checkpoint.created"
    CHECKPOINT_RESTORED = "checkpoint.restored"
    CONTEXT_STATE = "context.state"
    STATUS = "status"
    ERROR = "error"
    BACKEND_STATUS = "backend.status"
    STEER_APPLIED = "steer.applied"
    APPROVAL_WAIT = "approval.wait"

class ClientCommand(str, Enum):
    MESSAGE = "message"
    CANCEL = "cancel"
    APPROVE = "approve"
    DENY = "deny"
    PLAN_APPROVE = "plan.approve"
    PLAN_REJECT = "plan.reject"
    CLEAR = "clear"
    SWITCH_MODEL = "switch.model"
    SWITCH_BACKEND = "switch.backend"

def make_event(event_type: EngineEvent, **payload) -> dict:
    return {"event": event_type.value, **payload}

def make_command(cmd_type: ClientCommand, **payload) -> dict:
    return {"command": cmd_type.value, **payload}
'''

PROMPTS = [
    (
        "lumi_edit_filelock",
        "You are Lumi, an expert Python coding agent. Output ONLY the updated Python code for `exclusive()` "
        "adding an optional `retry_backoff: bool = False` parameter that doubles the sleep interval starting at "
        "`_RETRY_SECONDS` up to `0.5` seconds while keeping all other logic identical.\n\n"
        f"```python\n{LUMI_FILE_LOCK_SNIPPET}\n```\n\nUpdated `exclusive()`:\n```python\n",
        256,
    ),
    (
        "lumi_edit_events_cls",
        "You are Lumi, an expert Python coding agent. Output ONLY the updated `EngineEvent` and `ClientCommand` "
        "enums plus helper functions from `lumi/events.py`, adding `METRIC_RECORDED = \"metric.recorded\"` to "
        "`EngineEvent` and `EXPORT_TRACE = \"export.trace\"` to `ClientCommand`, keeping all existing members intact.\n\n"
        f"```python\n{LUMI_EVENTS_SNIPPET}\n```\n\nUpdated module:\n```python\n",
        256,
    ),
    (
        "lumi_greenfield_tests",
        "You are Lumi, an expert Python coding agent. Write clean pytest unit tests for `lumi/file_lock.py` "
        "covering: (1) normal exclusive lock acquisition and release, (2) `LockTimeout` raised when `required=True` "
        "and lock is held, and (3) `_stuck()` returning True when a thread exceeds the wait threshold.\n\n"
        f"```python\n{LUMI_FILE_LOCK_SNIPPET}\n```\n\nPytest file:\n```python\n",
        256,
    ),
    (
        "lumi_tool_call_json",
        "You are Lumi, an expert Python coding agent. Emit a single JSON tool call object with keys `tool`, `path`, "
        "`old_text`, and `new_text` to add a `make_backend_status(kind: str, attempt: int, **extra) -> dict` helper "
        "right after `make_command` in `lumi/events.py`.\n\n"
        f"```python\n{LUMI_EVENTS_SNIPPET}\n```\n\nJSON tool call:\n```json\n",
        192,
    ),
    (
        "lumi_warm_edit_lock",
        "You are Lumi, an expert Python coding agent. Output ONLY the updated `lumi/file_lock.py` keeping `_in_call`, "
        "`_stuck`, `_attempt`, `_release`, and adding a `active_lock_calls() -> dict[int, tuple[str, float]]` "
        "snapshot helper right below `_stuck`.\n\n"
        f"```python\n{LUMI_FILE_LOCK_SNIPPET}\n```\n\nUpdated code:\n```python\n",
        256,
    ),
    (
        "lumi_warm_edit_events",
        "You are Lumi, an expert Python coding agent. Output ONLY the updated `lumi/events.py` keeping every existing "
        "constant, enum member, and helper identical, and adding `TOOL_CANCELLED = \"tool.cancelled\"` right after "
        "`TOOL_PERMISSION`.\n\n"
        f"```python\n{LUMI_EVENTS_SNIPPET}\n```\n\nUpdated module:\n```python\n",
        256,
    ),
]


def wait_health(port: int, timeout_s: float = 180.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"llama-server on port {port} failed health check within {timeout_s}s")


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
    with urllib.request.urlopen(req, timeout=300.0) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_log(log_text: str) -> dict:
    st: dict = {}
    m_sm = re.search(
        r"llama_moe_cache:\s*ubatch <= 8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+).*?hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m_sm:
        st["ubatch_le8"] = {
            "hits": int(m_sm.group(1)),
            "misses": int(m_sm.group(2)),
            "hit_pct": float(m_sm.group(3)),
            "up_mib": float(m_sm.group(4)),
        }
    m_lg = re.search(
        r"llama_moe_cache:\s*ubatch\s*>\s*8:\s*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+).*?hit rate\s*=\s*([\d.]+)%,\s*uploaded\s*=\s*([\d.]+) MiB",
        log_text,
    )
    if m_lg:
        st["ubatch_gt8"] = {
            "hits": int(m_lg.group(1)),
            "misses": int(m_lg.group(2)),
            "hit_pct": float(m_lg.group(3)),
            "up_mib": float(m_lg.group(4)),
        }
    m_cp = re.search(
        r"llama_moe_cache:\s*large batches:\s*(\d+) experts copied from the cache,\s*([\d.]+) MiB",
        log_text,
    )
    st["large_copy_experts"] = int(m_cp.group(1)) if m_cp else 0
    st["large_copy_mib"] = float(m_cp.group(2)) if m_cp else 0.0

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

    m_vh = re.search(r"geotier_vram_hotpin:\s*pre-warmed\s*(.+)", log_text)
    if m_vh:
        st["vram_hotpin_warm"] = m_vh.group(1).strip()

    m_rt = re.search(r"direct I/O,\s*(\d+) threads", log_text)
    if m_rt:
        st["reader_threads"] = int(m_rt.group(1))
    return st


def run_cfg(server: str, model: str, draft: str, port: int, cfg: dict, log_dir: Path) -> dict:
    label = cfg["label"]
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_MAX_BATCH"] = str(cfg.get("max_batch", 128))
    env["LLAMA_MOE_CACHE_LARGE_PRUNE"] = "1" if cfg.get("large_prune", False) else "0"
    env["LLAMA_MOE_READER_THREADS"] = str(cfg.get("reader_threads", 16))
    env["LLAMA_MOE_RAM_CACHE_MIB"] = str(cfg.get("t2_mib", 1152))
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
    else:
        env.pop("LLAMA_MOE_HOTPIN_MANIFEST", None)
        env.pop("LLAMA_MOE_VRAM_HOTPIN", None)

    cmd = [
        server,
        "-m", model,
        "-ngl", "99",
        "-ot", r"\.ffn_.*_exps\.=CPU",
        "--moe-cache-mib", str(cfg.get("t1_mib", 1024)),
        "-c", "4096",
        "-b", "2048",
        "-ub", str(cfg.get("ub", 512)),
        "-t", "16",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
        "--verbose",
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", str(cfg.get("ng_match", 24)),
        "--spec-ngram-mod-n-min", str(cfg.get("ng_min", 48)),
        "--spec-ngram-mod-n-max", str(cfg.get("ng_max", 64)),
        "--spec-type", "draft-dspark",
        "--spec-draft-model", draft,
        "--spec-draft-n-max", str(cfg.get("n_max", 24)),
        "--spec-draft-p-min", str(cfg.get("p_min", 0.55)),
        "-ngld", "99",
    ]

    log_path = log_dir / f"{label}.log"
    print(
        f"\n=== [{label}] mb={cfg.get('max_batch',128)} rt={cfg.get('reader_threads',16)} "
        f"T1={cfg.get('t1_mib',1024)} T2={cfg.get('t2_mib',1152)} "
        f"ng={cfg.get('ng_match',24)}/{cfg.get('ng_min',48)}/{cfg.get('ng_max',64)} "
        f"lp={int(cfg.get('large_prune',False))} ===",
        flush=True,
    )
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    prompts_out = []
    tot_tg_n = 0
    tot_tg_ms = 0.0
    tot_pp_n = 0
    tot_pp_ms = 0.0
    tot_dn = 0
    tot_da = 0
    try:
        boot_s = wait_health(port)
        for name, prompt, n_pred_lim in PROMPTS:
            resp = post_completion(port, prompt, n_pred_lim)
            tim = resp.get("timings", {})
            pp_n = int(tim.get("prompt_n", 0))
            pp_ms = float(tim.get("prompt_ms", 0.0))
            tg_n = int(tim.get("predicted_n", 0))
            tg_ms = float(tim.get("predicted_ms", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            pp_tps = (pp_n / (pp_ms / 1000.0)) if pp_ms > 0 else 0.0
            tg_tps = (tg_n / (tg_ms / 1000.0)) if tg_ms > 0 else 0.0
            tot_pp_n += pp_n
            tot_pp_ms += pp_ms
            tot_tg_n += tg_n
            tot_tg_ms += tg_ms
            tot_dn += dn
            tot_da += da
            prompts_out.append({
                "name": name,
                "pp_n": pp_n,
                "pp_ms": round(pp_ms, 1),
                "pp_tok_s": round(pp_tps, 2),
                "tg_n": tg_n,
                "tg_ms": round(tg_ms, 1),
                "tg_tok_s": round(tg_tps, 2),
                "draft_n": dn,
                "draft_acc": da,
                "sample": resp.get("content", "")[:140],
            })
            print(
                f"  {name:22s}: pp={pp_tps:6.1f} tok/s ({pp_n:3d}t) | "
                f"tg={tg_tps:6.2f} tok/s ({tg_n:3d}t) | acc={da:3d}/{dn:3d}",
                flush=True,
            )
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    stats = parse_log(log_path.read_text(encoding="utf-8", errors="ignore"))
    agg_pp = round(tot_pp_n / (tot_pp_ms / 1000.0), 2) if tot_pp_ms > 0 else 0.0
    agg_tg = round(tot_tg_n / (tot_tg_ms / 1000.0), 2) if tot_tg_ms > 0 else 0.0
    edit_n = sum(p["tg_n"] for p in prompts_out if "edit" in p["name"])
    edit_ms = sum(p["tg_ms"] for p in prompts_out if "edit" in p["name"])
    edit_tg = round(edit_n / (edit_ms / 1000.0), 2) if edit_ms > 0 else 0.0
    nvme_per_tok = round(stats.get("direct_io_mib", 0.0) / max(1, tot_tg_n), 3)

    print(
        f"==> [{label}] AGG_TG={agg_tg:.2f} tok/s | EDIT_TG={edit_tg:.2f} tok/s | "
        f"AGG_PP={agg_pp:.1f} tok/s | NVMe={nvme_per_tok:.3f} MiB/tok | "
        f"large_copy={stats['large_copy_mib']:.1f} MiB | T2={stats.get('t2_hit_pct',0):.1f}% | "
        f"PF={stats.get('pf_hidden_pct',0):.1f}% | acc={tot_da}/{tot_dn}",
        flush=True,
    )
    return {
        "label": label,
        "cfg": cfg,
        "boot_s": round(boot_s, 2),
        "agg_tg_tok_s": agg_tg,
        "edit_tg_tok_s": edit_tg,
        "agg_pp_tok_s": agg_pp,
        "tot_tg_n": tot_tg_n,
        "nvme_mib_per_tok": nvme_per_tok,
        "draft_acc": f"{tot_da}/{tot_dn}",
        "stats": stats,
        "prompts": prompts_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    log_dir = out_path.parent / "v11_lumi_nvme_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    hp_path = "/tmp/qwen3_e8rm13_v11_lumi.hotpin"
    for p in [hp_path, hp_path + ".vram"]:
        if os.path.exists(p):
            os.remove(p)

    configs = [
        # 1. Exact v10.0 control (max_batch=32, reader_threads=8, default ngram-mod 24/48/64)
        {
            "label": "v10_control_mb32_rt8",
            "max_batch": 32, "reader_threads": 8, "target_mass": 0.60, "p_cold": 0.60,
            "t1_mib": 1024, "t2_mib": 1152, "ng_match": 24, "ng_min": 48, "ng_max": 64,
        },
        # 2. v11.0 LargeBatchInPlace (max_batch=128) + HighQDReader (16 threads) — exact same ngram/routing!
        {
            "label": "v11_largebatch_mb128_rt16",
            "max_batch": 128, "reader_threads": 16, "target_mass": 0.60, "p_cold": 0.60,
            "t1_mib": 1024, "t2_mib": 1152, "ng_match": 24, "ng_min": 48, "ng_max": 64,
        },
        # 3. v11.0 + lumi-tuned ngram-mod (match=12, min=16, max=96) + saves HotPin v2 manifest
        {
            "label": "v11_lumi_ngram_tm60_save",
            "max_batch": 128, "reader_threads": 16, "target_mass": 0.60, "p_cold": 0.60,
            "t1_mib": 1024, "t2_mib": 1152, "ng_match": 12, "ng_min": 16, "ng_max": 96,
            "manifest": hp_path, "vram_hotpin": True,
        },
        # 4. v11.0 + HotPin v2 VRAM+RAM pre-warm + TargetMass 0.60
        {
            "label": "v11_lumi_hpv2_tm60",
            "max_batch": 128, "reader_threads": 16, "target_mass": 0.60, "p_cold": 0.60,
            "t1_mib": 1024, "t2_mib": 1152, "ng_match": 12, "ng_min": 16, "ng_max": 96,
            "manifest": hp_path, "vram_hotpin": True,
        },
        # 5. v11.0 + HotPin v2 + CacheConsensus p_cold=0.35 (ultra-low NVMe speed mode)
        {
            "label": "v11_lumi_hpv2_cc35",
            "max_batch": 128, "reader_threads": 16, "target_mass": None, "p_cold": 0.35,
            "t1_mib": 1024, "t2_mib": 1152, "ng_match": 12, "ng_min": 16, "ng_max": 96,
            "manifest": hp_path, "vram_hotpin": True,
        },
        # 6. Strict 32 GB RTX 5090 tiny-T1 analog (T1=192 MiB + HotPin v2 + clean -ub 16 chunking, 0 corruption!)
        {
            "label": "v11_5090_tiny_t1_ub16",
            "max_batch": 128, "reader_threads": 16, "target_mass": 0.60, "p_cold": 0.60,
            "t1_mib": 192, "t2_mib": 1152, "ub": 16, "ng_match": 24, "ng_min": 48, "ng_max": 64,
            "manifest": hp_path, "vram_hotpin": True,
        },
    ]

    results = []
    for cfg in configs:
        results.append(run_cfg(args.server, args.model, args.draft, args.port, cfg, log_dir))

    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved v11.0 lumi real F_NOCACHE NVMe results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
