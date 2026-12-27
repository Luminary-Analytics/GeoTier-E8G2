#!/usr/bin/env python3
"""
GeoTier v13.5 Turnkey Calibration Hessian & MoE Expert-Energy Collector (`collect_kimi_hessians.py`).

Drives `llama-completion` with `LLAMA_GEOTIER_HESSIAN_DIR` across a diverse coding + math +
XTML agentic calibration corpus, slicing layers into RAM-safe chunks (e.g. 24 layers per pass
so peak host RAM stays < 16 GB even on 32 GB machines!), and verifies all `.ghes` rotated
Hessians (`H_tr` 90% + `H_val` 10%) + `expert_energy.json` for:
  1. `gsq_rco_repack_kimi.py` (`GSQ-E8 + GeoTier-RCO` 13.5 GB 93/93-layer Kimi backbone!)
  2. `GeoTier-RCO` heterogeneous MoE expert pruning!

Usage:
  # Local $0 format self-test (writes + reads synthetic GHES + merges expert_energy.json):
  python3 collect_kimi_hessians.py --self-test

  # Collect Hessians across all 93 layers of Kimi-K3.1-Pro (31 layers per pass):
  python3 collect_kimi_hessians.py \
    --llama-bin /path/to/llama-completion \
    --model /path/to/336E/Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf \
    --out-dir /path/to/kimi_hessians \
    --n-layers 93 --layers-per-pass 31
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


# Built-in diverse multi-domain calibration corpus (Coding + Math + XTML Agentic Tool Calling)
DEFAULT_CALIB_CORPUS = """<|im_system|>system<|im_middle|>You are an expert software engineer and mathematician.<|im_end|>
<|im_user|>user<|im_middle|>Implement a lock-free ring buffer and a thread-safe LRU cache in Python, plus explain Dijkstra's algorithm with Fibonacci heaps.<|im_end|>
<|im_assistant|>assistant<|im_middle|><|open|>think<|sep|>Let's carefully derive both data structures and analyze the amortized complexity O(E + V log V) for Dijkstra with a Fibonacci heap, handling edge cases such as capacity <= 0 and negative edge weights.<|close|>think<|sep|><|open|>response<|sep|>```python
from collections import OrderedDict
import threading

class LRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._lock = threading.RLock()
        self._data: OrderedDict[str, object] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str):
        with self._lock:
            if key not in self._data:
                self.misses += 1
                return None
            self.hits += 1
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: str, value: object) -> None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = value
            if len(self._data) > self.capacity:
                self._data.popitem(last=False)
```
For Dijkstra's algorithm on a graph G=(V,E) with non-negative weights w(u,v) >= 0:
- Extract-Min runs |V| times in O(log V) amortized time.
- Decrease-Key runs at most |E| times in O(1) amortized time.
Total complexity: O(E + V log V).<|close|>response<|sep|><|im_end|>
<|im_user|>user<|im_middle|>Solve: If 3x + 7 = 28, find x^2 - 5x + 1. Also compute the eigenvalues of [[4, 1], [2, 3]] and prove that sqrt(2) is irrational.<|im_end|>
<|im_assistant|>assistant<|im_middle|><|open|>think<|sep|>1) 3x = 21 -> x = 7 -> 49 - 35 + 1 = 15.
2) det([[4-L, 1], [2, 3-L]]) = (4-L)(3-L) - 2 = L^2 - 7L + 10 = (L-5)(L-2) = 0 -> eigenvalues 5 and 2.
3) Assume sqrt(2) = p/q in lowest terms -> 2q^2 = p^2 -> p even -> p=2k -> q^2 = 2k^2 -> q even, contradiction.<|close|>think<|sep|><|open|>response<|sep|>1. x = 7, so x^2 - 5x + 1 = 15.
2. Characteristic polynomial is L^2 - 7L + 10 = (L - 5)(L - 2), so the eigenvalues are 5 and 2.
3. Proof by contradiction: if sqrt(2) = p/q with gcd(p,q) = 1, then p^2 = 2q^2 implies 2 | p, so p = 2k and 2q^2 = 4k^2 implies 2 | q, contradicting gcd(p,q) = 1.<|close|>response<|sep|><|im_end|>
<|im_user|>user<|im_middle|>Debug a C++17 memory pool race condition and run pytest using tools.<|im_end|>
<|im_assistant|>assistant<|im_middle|><|open|>think<|sep|>I should first run pytest via bash, then inspect the failing file.<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool="bash"<|sep|><|open|>argument key="command"<|sep|>pytest -q<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|im_end|>
"""


def validate_ghes_dir(out_dir: Path) -> dict:
    ghes_files = sorted(out_dir.glob("*.ghes"))
    gact_files = sorted(out_dir.glob("*.gact"))
    dims: dict[int, int] = {}
    min_tr, min_val = 10**9, 10**9
    min_tok = 10**9
    for gf in ghes_files:
        with open(gf, "rb") as f:
            magic = f.read(4)
            assert magic == b"GHES", f"Bad magic in {gf}"
            ver, in_dim, n_tr, n_val = struct.unpack("<IIQQ", f.read(24))
            assert ver == 1 and in_dim > 0 and (in_dim % 256 == 0)
            expected_sz = 28 + 2 * in_dim * in_dim * 4
            assert gf.stat().st_size == expected_sz, f"Truncated GHES {gf}: {gf.stat().st_size} != {expected_sz}"
            dims[in_dim] = dims.get(in_dim, 0) + 1
            min_tr = min(min_tr, n_tr)
            min_val = min(min_val, n_val)
    for af in gact_files:
        with open(af, "rb") as f:
            magic = f.read(4)
            assert magic == b"GACT", f"Bad magic in {af}"
            ver, in_dim, n_tok = struct.unpack("<IIQ", f.read(16))
            assert ver == 1 and in_dim > 0 and (in_dim % 256 == 0)
            expected_sz = 20 + n_tok * in_dim * 2
            assert af.stat().st_size == expected_sz, f"Truncated GACT {af}: {af.stat().st_size} != {expected_sz}"
            dims[in_dim] = dims.get(in_dim, 0) + 1
            min_tok = min(min_tok, n_tok)
    return {
        "n_gact_files": len(gact_files),
        "n_ghes_files": len(ghes_files),
        "dims_histogram": dims,
        "min_gact_tokens": 0 if not gact_files else min_tok,
        "min_n_tr": 0 if not ghes_files else min_tr,
        "min_n_val": 0 if not ghes_files else min_val,
        "has_expert_energy": (out_dir / "expert_energy.json").exists(),
    }


def merge_expert_energy(pass_jsons: list[Path], dst_json: Path) -> None:
    merged: dict[str, dict] = {}
    for pj in pass_jsons:
        if not pj.exists():
            continue
        data = json.loads(pj.read_text(encoding="utf-8"))
        for il_s, obj in data.items():
            if il_s not in merged:
                merged[il_s] = obj
            else:
                merged[il_s]["counts"] = [a + b for a, b in zip(merged[il_s]["counts"], obj["counts"])]
                merged[il_s]["energy"] = [a + b for a, b in zip(merged[il_s]["energy"], obj["energy"])]
    dst_json.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def run_self_test() -> None:
    print("=== Running collect_kimi_hessians.py --self-test ===")
    from gsq_rco_repack_kimi import load_gact_hessian, load_ghes_file
    from gsq_e8_pack import load_geotier_tables
    import torch

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. Synthetic valid .gact v1 file (V2 fast FP16 format!)
        D, n_tok = 256, 64
        x_f16 = np.random.default_rng(7).normal(0.0, 0.5, size=(n_tok, D)).astype(np.float16)
        gact_p = td_p / "blk.0.attn_q.weight.gact"
        with open(gact_p, "wb") as f:
            f.write(b"GACT")
            f.write(struct.pack("<IIQ", 1, D, n_tok))
            f.write(x_f16.tobytes())

        # 2. Synthetic valid .ghes v1 file (backward-compatible!)
        h_tr = np.eye(D, dtype=np.float32) * 2.5
        h_val = np.eye(D, dtype=np.float32) * 2.4
        ghes_p = td_p / "blk.0.attn_o.weight.ghes"
        with open(ghes_p, "wb") as f:
            f.write(b"GHES")
            f.write(struct.pack("<IIQQ", 1, D, 900, 100))
            f.write(h_tr.tobytes())
            f.write(h_val.tobytes())

        # 3. Synthetic expert_energy merge
        p1 = td_p / "ee_0.json"
        p2 = td_p / "ee_1.json"
        p1.write_text(json.dumps({"0": {"counts": [10, 5], "energy": [1.5, 0.2]}}))
        p2.write_text(json.dumps({"1": {"counts": [8, 12], "energy": [0.9, 3.1]}}))
        merge_expert_energy([p1, p2], td_p / "expert_energy.json")

        stats = validate_ghes_dir(td_p)
        assert stats["n_gact_files"] == 1 and stats["min_gact_tokens"] == n_tok
        assert stats["n_ghes_files"] == 1 and stats["min_n_tr"] == 900 and stats["min_n_val"] == 100
        assert stats["has_expert_energy"]
        tables_np = load_geotier_tables()
        rht_signs = torch.from_numpy(tables_np["rht_signs"])
        g_tr, g_va, g_ntr = load_gact_hessian(gact_p, torch.device("cpu"), rht_signs)
        assert g_tr is not None and g_tr.shape == (D, D) and g_va is not None and g_ntr > 0
        t_tr, t_val = load_ghes_file(ghes_p, torch.device("cpu"))
        assert t_tr.shape == (D, D) and t_val is not None and t_val.shape == (D, D)
        assert float(torch.max(torch.abs(t_tr - torch.eye(D) * 2.5)).item()) < 1e-6
        print(f"[PASS] GACT v1 + GHES v1 round-trip + expert_energy merge verified: {stats}")
    print("=== ALL collect_kimi_hessians.py SELF-TESTS PASSED ===")


def main() -> None:
    ap = argparse.ArgumentParser(description="GeoTier v13.5 V2 FP16 Activation (GACT) & Expert-Energy Collector")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--llama-bin", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--corpus-file", type=Path, default=None)
    ap.add_argument("--n-layers", type=int, default=93)
    ap.add_argument("--layers-per-pass", type=int, default=93)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--val-mod", type=int, default=10)
    ap.add_argument("--ngl", type=int, default=84)
    ap.add_argument("--vram-cache-mib", type=int, default=1024)
    ap.add_argument("--ram-cache-mib", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.llama_bin and args.model and args.out_dir, "Pass --llama-bin, --model, --out-dir (or --self-test)"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = args.corpus_file
    if corpus_path is None:
        corpus_path = args.out_dir / "_calib_corpus.txt"
        corpus_path.write_text(DEFAULT_CALIB_CORPUS * 3, encoding="utf-8")

    pass_ee_files: list[Path] = []
    t0 = time.monotonic()
    for l0 in range(0, args.n_layers, args.layers_per_pass):
        l1 = min(args.n_layers - 1, l0 + args.layers_per_pass - 1)
        pass_dir = args.out_dir / f"_pass_{l0}_{l1}"
        pass_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "LLAMA_GEOTIER_HESSIAN_DIR": str(pass_dir),
            "LLAMA_GEOTIER_HESSIAN_LAYERS": f"{l0}:{l1}",
            "LLAMA_GEOTIER_HESSIAN_VAL_MOD": str(args.val_mod),
            "LLAMA_GEOTIER_HESSIAN_MAX_TOKENS": str(args.max_tokens),
            "LLAMA_MOE_CACHE_DIRECT_IO": "1",
            "LLAMA_MOE_RAM_CACHE_MIB": str(args.ram_cache_mib),
            "LLAMA_MOE_RAM_CACHE_POLICY": "crf_admit",
            "GGML_CUDA_DISABLE_GRAPHS": "1",
        })
        cmd = [
            str(args.llama_bin),
            "-m", str(args.model),
            "-ngl", str(args.ngl),
            "-cmoe",
            "--moe-cache-mib", str(args.vram_cache_mib),
            "-fa", "on", "-c", "2048", "-b", "256", "-ub", "256",
            "-t", str(args.threads),
            "-no-cnv", "-f", str(corpus_path), "-n", "1", "--no-display-prompt",
        ]
        print(f"=== Pass layers {l0}..{l1} ===", flush=True)
        subprocess.check_call(cmd, env=env)
        for ext in ("*.gact", "*.ghes"):
            for gf in pass_dir.glob(ext):
                gf.replace(args.out_dir / gf.name)
        ee = pass_dir / "expert_energy.json"
        if ee.exists():
            pass_ee_files.append(ee)

    if pass_ee_files:
        merge_expert_energy(pass_ee_files, args.out_dir / "expert_energy.json")
    stats = validate_ghes_dir(args.out_dir)
    print(f"\nDONE in {time.monotonic()-t0:.1f}s! Stats: {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()
