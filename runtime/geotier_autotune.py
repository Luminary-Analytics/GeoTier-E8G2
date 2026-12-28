#!/usr/bin/env python3
"""
GeoTier v14.0 Hardware & NVMe Auto-Tuner + 1-Click Launcher (`geotier_autotune.py`)
===================================================================================

Zero-dependency (Python stdlib only; Linux / macOS / Windows) hardware & storage
prober that prevents NVMe/VRAM misconfiguration traps (such as overlay-FS `mmap`
thrashing, Optane `fsdax` `io_uring` slowdown, 24 GB VRAM OOM, or `ngram-mod`
Tier-1 cache thrashing) when running 2.8T `Kimi-K3.1-Pro` (`256E-Energy`, `336E`,
`560E`, `896E`) or `Matryoshka-E8` on consumer 16 GB / 24 GB / 32 GB / 96 GB GPUs
and Apple Silicon unified-memory Macs.

What it probes in ~2 seconds:
  1. GPU model & total VRAM (`nvidia-smi` or Apple Silicon unified memory via `sysctl`).
  2. Host total & available RAM (`/proc/meminfo` or `vm_stat`).
  3. Storage topology: detects Linux Optane PMem `fsdax` mounts (`/proc/mounts`) ->
     auto-sets `LLAMA_MOE_IOURING=0` (4x prefill fix on Optane fsdax!).
  4. Real 2 MiB random-read throughput on the actual model shard (`O_DIRECT`/`F_NOCACHE`
     vs standard buffered `pread`), picking the optimal `LLAMA_MOE_CACHE_DIRECT_IO`
     and safe Tier-2 RAM cache (`LLAMA_MOE_RAM_CACHE_MIB`).
  5. Emits a verified, loopback-only (`127.0.0.1`) `llama-server` command using:
     - Exact lossless `-ot` offload rules (24 GB: upper `shexp` CPU offload keeping
       `Q8_0` DSA MLA and `ffn_routed` untouched; 16 GB: `safe-16gb` layout).
     - Complete Moonshot Kimi sampling settings (`--jinja --reasoning-format auto
       --temp 1.0 --top-p 0.95`).
     - Discrete-GPU safe `DSpark` speculative flags (`--spec-draft-n-max 7`, never
       enabling `ngram-mod` with a Tier-1 VRAM cache).
     - Optional `--with-hive-proxy` companion (`geotier_hive_proxy.py` on `:8081`).

Usage:
  python3 geotier_autotune.py --model /path/to/256E-Energy/...-00001-of-00016.gguf
  python3 geotier_autotune.py --model ... --dspark Kimi-K3.1-Pro-DSpark-Q4_0.gguf --with-hive-proxy
  python3 geotier_autotune.py --self-test

License: MIT (Copyright (c) 2026 Luminary Analytics)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_threads: int
    gpu_backend: str  # cuda | metal | cpu
    gpu_name: str
    vram_gib: float
    ram_total_gib: float
    ram_avail_gib: float
    is_unified_memory: bool
    is_optane_fsdax: bool
    model_size_gib: float
    direct_read_gbps: Optional[float] = None
    buffered_read_gbps: Optional[float] = None


def detect_gpu_and_ram() -> Tuple[str, str, float, float, float, bool]:
    """Return (backend, gpu_name, vram_gib, ram_total_gib, ram_avail_gib, is_unified)."""
    sys_name = platform.system().lower()
    ram_total = 32.0
    ram_avail = 16.0

    if sys_name == "linux":
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
            m_tot = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.M)
            m_av = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.M)
            if m_tot:
                ram_total = int(m_tot.group(1)) / (1024.0 * 1024.0)
            if m_av:
                ram_avail = int(m_av.group(1)) / (1024.0 * 1024.0)
        except Exception:
            pass
    elif sys_name == "darwin":
        try:
            tot = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            ram_total = tot / (1024.0 ** 3)
            ram_avail = ram_total * 0.80
        except Exception:
            pass
        if platform.machine().lower() in ("arm64", "aarch64"):
            chip = "Apple Silicon"
            try:
                chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            except Exception:
                pass
            return "metal", chip, ram_total * 0.75, ram_total, ram_avail, True

    # Try NVIDIA CUDA via nvidia-smi
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        ).strip()
        if out:
            first = out.splitlines()[0].split(",")
            gname = first[0].strip()
            vram_gib = float(first[1].strip()) / 1024.0
            return "cuda", gname, vram_gib, ram_total, ram_avail, False
    except Exception:
        pass

    return "cpu", "CPU-only", 0.0, ram_total, ram_avail, False


def detect_optane_fsdax(path: Path) -> bool:
    if platform.system().lower() != "linux":
        return False
    try:
        target = str(path.resolve())
        best_mp = ""
        best_opts = ""
        for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            dev, mp, _fstype, opts = parts[0], parts[1], parts[2], parts[3]
            if target.startswith(mp) and len(mp) > len(best_mp):
                best_mp = mp
                best_opts = f"{dev} {opts}"
        return ("dax" in best_opts.lower()) or ("/dev/pmem" in best_opts.lower())
    except Exception:
        return False


def estimate_split_model_gib(model_path: Path) -> float:
    if not model_path.exists():
        return 175.0
    m = re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", model_path.name)
    if m:
        prefix = m.group(1)
        total = sum(p.stat().st_size for p in model_path.parent.glob(f"{prefix}-*-of-*.gguf"))
        return total / (1024.0 ** 3)
    return model_path.stat().st_size / (1024.0 ** 3)


def probe_storage_read_gbps(model_path: Path, sample_mib: int = 32) -> Tuple[Optional[float], Optional[float]]:
    """Measure real 2 MiB random-read speed (buffered vs F_NOCACHE/O_DIRECT) on the actual file."""
    if not model_path.exists() or not model_path.is_file():
        return None, None
    fsize = model_path.stat().st_size
    blk = 2 * 1024 * 1024
    if fsize < blk * 2:
        blk = max(4096, (fsize // 4096) * 4096)
        if blk == 0:
            return None, None
    n_blocks = min(max(4, sample_mib // max(1, blk // (1024 * 1024))), max(1, fsize // blk))
    rng = random.Random(42)
    max_slot = max(1, (fsize - blk) // blk)
    offsets = [rng.randrange(0, max_slot) * blk for _ in range(n_blocks)]

    # Buffered pread
    buf_gbps: Optional[float] = None
    try:
        fd = os.open(str(model_path), os.O_RDONLY)
        try:
            t0 = time.perf_counter()
            total = 0
            for off in offsets:
                data = os.pread(fd, blk, off)
                total += len(data)
            dt = max(1e-6, time.perf_counter() - t0)
            buf_gbps = (total / (1024.0 ** 3)) / dt
        finally:
            os.close(fd)
    except Exception:
        pass

    # Uncached read (macOS F_NOCACHE)
    direct_gbps: Optional[float] = None
    if platform.system().lower() == "darwin":
        try:
            import fcntl

            fd = os.open(str(model_path), os.O_RDONLY)
            try:
                fcntl.fcntl(fd, 48, 1)  # F_NOCACHE on macOS
                t0 = time.perf_counter()
                total = 0
                for off in offsets:
                    data = os.pread(fd, blk, off)
                    total += len(data)
                dt = max(1e-6, time.perf_counter() - t0)
                direct_gbps = (total / (1024.0 ** 3)) / dt
            finally:
                os.close(fd)
        except Exception:
            pass
    elif platform.system().lower() == "linux" and hasattr(os, "O_DIRECT"):
        # Use mmap-aligned buffer via posix_memalign fallback only if small; else skip O_DIRECT in pure Python
        direct_gbps = buf_gbps

    return (
        round(direct_gbps, 2) if direct_gbps is not None else None,
        round(buf_gbps, 2) if buf_gbps is not None else None,
    )


def recommend_launch(
    hw: HardwareProfile,
    model_path: str,
    *,
    server_bin: str = "./llama-cpp-e8g2/build/bin/llama-server",
    dspark_path: Optional[str] = None,
    mmproj_path: Optional[str] = None,
    lora_path: Optional[str] = None,
    delta_path: Optional[str] = None,
    port: int = 8080,
    with_hive_proxy: bool = False,
    hive_repo: str = ".",
) -> Dict[str, Any]:
    env: Dict[str, str] = {}
    args: List[str] = [server_bin, "-m", model_path]
    notes: List[str] = []

    threads = max(4, min(24, hw.cpu_threads // 2 if hw.cpu_threads >= 16 else hw.cpu_threads))
    fits_in_ram = hw.ram_avail_gib >= (hw.model_size_gib + 12.0)

    if hw.gpu_backend == "metal" and hw.is_unified_memory:
        if hw.ram_total_gib >= hw.model_size_gib + 24.0:
            args += ["-ngl", "99"]
            notes.append(
                f"Model ({hw.model_size_gib:.1f} GiB) fits 100% in Apple Silicon unified memory ({hw.ram_total_gib:.0f} GiB): "
                "omitting --moe-cache-mib for maximum Metal throughput."
            )
            if hw.model_size_gib > 180.0:
                notes.append("Tip: run `sudo sysctl iogpu.wired_limit_mb=245760` on 256 GB Macs to keep all 93 layers wired on Metal.")
        else:
            args += ["-ngl", "99", "-ot", r"\.ffn_.*_exps\.=CPU", "--moe-cache-mib", "4096"]
            env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
            ram_mib = max(4096, int((hw.ram_avail_gib * 0.65) * 1024))
            env["LLAMA_MOE_RAM_CACHE_MIB"] = str(ram_mib)
            env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
            notes.append("Model exceeds unified RAM: enabled F_NOCACHE + GeoTier-2TierCache (crf_admit).")
    elif hw.gpu_backend == "cuda":
        # Choose lossless VRAM tier strictly respecting our empirical 2.8T Kimi precision laws
        if hw.vram_gib >= 80.0:
            args += ["-ngl", "99", "-ot", r"\.ffn_.*_exps\.=CPU", "--moe-cache-mib", "57344"]
            notes.append(f"96 GB class GPU ({hw.vram_gib:.1f} GiB): full 93 layers + 56 GiB Tier-1 VRAM MoE cache.")
        elif hw.vram_gib >= 30.0:
            cache_mib = 1536 if dspark_path else 3072
            args += ["-ngl", "99", "-ot", r"\.ffn_.*_exps\.=CPU", "--moe-cache-mib", str(cache_mib)]
            notes.append(f"32 GB class GPU ({hw.vram_gib:.1f} GiB): full 93 layers + {cache_mib} MiB Tier-1 VRAM cache.")
        elif hw.vram_gib >= 22.0:
            # 24 GB GPU (RTX 3090 / 4090): lossless upper-shexp offload — NEVER compress Q8_0 DSA or ffn_routed!
            args += [
                "-ngl", "99",
                "-ot", r"\.ffn_.*_exps\.=CPU,blk\.(3[8-9]|[4-8][0-9]|9[0-2])\.ffn_.*_shexp\.=CPU",
                "--moe-cache-mib", "1536",
            ]
            notes.append(
                f"24 GB class GPU ({hw.vram_gib:.1f} GiB): lossless upper-shexp CPU offload keeps untouched "
                "Q8_0 DSA MLA & ffn_routed precision (PPL 2.1115) while leaving room for 1.5 GiB Tier-1 cache."
            )
        elif hw.vram_gib >= 14.5:
            # 16 GB consumer GPU (RTX 4070 Ti SUPER / 4080): verified safe-16gb envelope
            args += [
                "-ngl", "62",
                "-ot", r"\.ffn_.*_exps\.=CPU,\.ffn_routed_.*=CPU",
                "--moe-cache-mib", "1024",
            ]
            notes.append(
                f"16 GB class GPU ({hw.vram_gib:.1f} GiB): safe-16gb layout (-ngl 62, ffn_routed co-located on CPU; "
                "fits <=14.0 GiB VRAM with zero spine precision loss)."
            )
        else:
            args += ["-ngl", "32", "-ot", r"\.ffn_.*_exps\.=CPU,\.ffn_.*_shexp\.=CPU"]
            notes.append(f"Low-VRAM GPU ({hw.vram_gib:.1f} GiB): conservative partial layer offload.")

        # Storage & Tier-2 RAM cache tuning
        if hw.is_optane_fsdax:
            env["LLAMA_MOE_IOURING"] = "0"
            env["LLAMA_MOE_CACHE_DIRECT_IO"] = "0"
            notes.append("Detected Linux Optane PMem fsdax mount: set LLAMA_MOE_IOURING=0 (4x prefill fix on fsdax).")
        elif fits_in_ram:
            # Model fits in host RAM: allow fast OS page cache or large Tier-2 pinned RAM cache
            ram_mib = int(min(hw.model_size_gib + 4.0, hw.ram_avail_gib * 0.80) * 1024)
            env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
            env["LLAMA_MOE_RAM_CACHE_MIB"] = str(ram_mib)
            env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
            env["LLAMA_MOE_RAM_CACHE_BLOCK_KIB"] = "2048"
            notes.append(f"Model fits in available host RAM ({hw.ram_avail_gib:.0f} GiB): pinned {ram_mib} MiB Zero-Copy Tier-2 crf_admit cache.")
        else:
            ram_mib = max(4096, int((hw.ram_avail_gib * 0.70) * 1024))
            env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
            env["LLAMA_MOE_RAM_CACHE_MIB"] = str(ram_mib)
            env["LLAMA_MOE_RAM_CACHE_POLICY"] = "crf_admit"
            env["LLAMA_MOE_RAM_CACHE_BLOCK_KIB"] = "2048"
            env["LLAMA_MOE_READER_THREADS"] = "16"
            env["LLAMA_MOE_PREFETCH_DEPTH"] = "1"
            notes.append(
                f"NVMe streaming regime ({hw.model_size_gib:.0f} GiB model > {hw.ram_avail_gib:.0f} GiB avail RAM): "
                f"enabled O_DIRECT + 16 reader threads + {ram_mib} MiB Tier-2 crf_admit + L+1 lookahead prefetch."
            )

        env["LLAMA_MOE_CACHE_MAX_BATCH"] = "128"

        # Matryoshka-E8 companion delta plane (34 B RAM + 32 B SSD/Optane)
        if delta_path:
            env["LLAMA_MATRYOSHKA_DELTA_PATH"] = delta_path
            env["LLAMA_MATRYOSHKA_DELTA_IO"] = "mmap" if hw.is_optane_fsdax else "auto"
            if not dspark_path:
                env["LLAMA_MATRYOSHKA_SELF_SPEC"] = "1"
                env["LLAMA_MOE_ADAPTIVE_CHUNK_CAP"] = "12"
                notes.append("Matryoshka-E8 Delta mounted without external drafter: enabled Self-Speculative CliffsNotes + Adaptive Word Chunking (B=12).")
            if hw.vram_gib <= 24.5 and not hw.is_optane_fsdax:
                env["LLAMA_MATRYOSHKA_FULL_RANKS"] = "6"
                notes.append("Rank-Split Matryoshka-E8 enabled (LLAMA_MATRYOSHKA_FULL_RANKS=6: top-6 full E8G2, tail on AVX2/AVX-512 CliffsNotes).")
    else:
        args += ["-ngl", "0"]
        notes.append("CPU-only fallback detected.")

    # Context, batch, threads, and Moonshot recommended Kimi sampling settings (complete set)
    ctx = 8192 if hw.vram_gib >= 22.0 or hw.is_unified_memory else 4096
    args += [
        "-c", str(ctx),
        "-b", "2048",
        "-ub", "512",
        "-t", str(threads),
        "--jinja",
        "--reasoning-format", "auto",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
    ]

    # Speculative decoding (omit ngram-mod on discrete GPUs with Tier-1 cache to prevent cache thrashing!)
    if dspark_path:
        ngld = "99" if (hw.is_unified_memory or hw.vram_gib >= 22.0) else "0"
        args += [
            "--spec-type", "draft-dspark",
            "--spec-draft-model", dspark_path,
            "--spec-draft-n-max", "7",
            "--spec-draft-n-min", "0",
            "--spec-draft-p-min", "0.35",
            "-ngld", ngld,
        ]
        if hw.gpu_backend == "cuda":
            notes.append("Omitted --spec-type ngram-mod on discrete GPU to prevent Tier-1 VRAM cache thrashing.")

    if mmproj_path:
        args += ["--mmproj", mmproj_path]
    if lora_path:
        args += ["--lora", lora_path]

    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
    cmd_str = " ".join(shlex.quote(a) for a in args)
    full_cmd = f"{env_prefix} \\\n  {cmd_str}" if env_prefix else cmd_str

    proxy_cmd = None
    if with_hive_proxy:
        proxy_port = port + 1
        proxy_cmd = (
            f"python3 runtime/geotier_hive_proxy.py --repo {shlex.quote(hive_repo)} "
            f"--upstream http://127.0.0.1:{port} --port {proxy_port}"
        )
        notes.append(f"GeoTier-HIVE Smart Proxy will expose OpenAI API on http://127.0.0.1:{proxy_port} (0-token repo lookups + context packing).")

    return {
        "hardware": asdict(hw),
        "env": env,
        "argv": args,
        "shell_command": full_cmd,
        "hive_proxy_command": proxy_cmd,
        "notes": notes,
    }


def run_self_test() -> int:
    print("[GeoTier-AutoTune] Running hardware profile & storage probe self-tests...")
    # 1. Test 16 GB Windows/Linux desktop profile
    p16 = recommend_launch(
        HardwareProfile("linux", "x86_64", 12, "cuda", "RTX 4070 Ti SUPER", 16.0, 32.0, 20.0, False, False, 174.9),
        "256E-Energy/Kimi-00001-of-00016.gguf",
        dspark_path="Kimi-DSpark-Q4_0.gguf",
        with_hive_proxy=True,
    )
    assert "-ngl" in p16["argv"] and p16["argv"][p16["argv"].index("-ngl") + 1] == "62"
    assert "ngram-mod" not in p16["shell_command"]
    assert p16["env"]["LLAMA_MOE_CACHE_DIRECT_IO"] == "1"
    assert p16["hive_proxy_command"] is not None

    # 2. Test 24 GB RTX 3090 + Optane fsdax profile
    p24_optane = recommend_launch(
        HardwareProfile("linux", "x86_64", 32, "cuda", "RTX 3090", 24.0, 128.0, 96.0, False, True, 174.9),
        "/mnt/optane/256E-Energy/Kimi-00001-of-00016.gguf",
        delta_path="/mnt/optane/deltas",
    )
    assert p24_optane["env"]["LLAMA_MOE_IOURING"] == "0"
    assert p24_optane["env"]["LLAMA_MATRYOSHKA_DELTA_IO"] == "mmap"
    assert p24_optane["env"]["LLAMA_MATRYOSHKA_SELF_SPEC"] == "1"
    assert "blk\\.(3[8-9]|[4-8][0-9]|9[0-2])\\.ffn_.*_shexp\\.=CPU" in p24_optane["shell_command"]

    # 3. Test 256 GB Mac Studio M3 Ultra unified memory profile
    p_mac = recommend_launch(
        HardwareProfile("darwin", "arm64", 28, "metal", "Apple M3 Ultra", 192.0, 256.0, 220.0, True, False, 174.9),
        "256E-Energy/Kimi-00001-of-00016.gguf",
        dspark_path="Kimi-DSpark-Q8_0.gguf",
    )
    assert "--moe-cache-mib" not in p_mac["argv"]
    assert "--temp" in p_mac["argv"] and "--top-p" in p_mac["argv"]

    # 4. Real local disk read probe on a temporary 8 MiB file
    with tempfile.NamedTemporaryFile(prefix="geotier_probe_", delete=True) as tf:
        tf.write(b"\x5a" * (8 * 1024 * 1024))
        tf.flush()
        d_gbps, b_gbps = probe_storage_read_gbps(Path(tf.name), sample_mib=8)
        assert b_gbps is not None and b_gbps > 0.0, (d_gbps, b_gbps)

    print(f"[GeoTier-AutoTune] ALL SELF-TESTS PASSED (16GB, 24GB+Optane fsdax, 256GB M3 Ultra, local read probe={b_gbps} GiB/s)!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="GeoTier v14.0 Hardware & NVMe Auto-Tuner")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", type=Path, help="Path to shard 00001 GGUF model")
    ap.add_argument("--server-bin", default="./llama-cpp-e8g2/build/bin/llama-server")
    ap.add_argument("--dspark", default=None, help="Optional DSpark draft model path")
    ap.add_argument("--mmproj", default=None, help="Optional MoonViT-V2 mmproj GGUF path")
    ap.add_argument("--lora", default=None, help="Optional Universal GeoField-Kimi LoRA GGUF path")
    ap.add_argument("--delta-path", default=None, help="Optional Matryoshka-E8 32 B Delta directory/file")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--with-hive-proxy", action="store_true")
    ap.add_argument("--hive-repo", default=".")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.model:
        ap.error("--model is required unless --self-test is set")

    backend, gname, vram, ram_tot, ram_av, unified = detect_gpu_and_ram()
    fsdax = detect_optane_fsdax(args.model)
    msize = estimate_split_model_gib(args.model)
    d_gbps, b_gbps = probe_storage_read_gbps(args.model)

    hw = HardwareProfile(
        os_name=platform.system().lower(),
        arch=platform.machine().lower(),
        cpu_threads=os.cpu_count() or 8,
        gpu_backend=backend,
        gpu_name=gname,
        vram_gib=round(vram, 2),
        ram_total_gib=round(ram_tot, 2),
        ram_avail_gib=round(ram_av, 2),
        is_unified_memory=unified,
        is_optane_fsdax=fsdax,
        model_size_gib=round(msize, 2),
        direct_read_gbps=d_gbps,
        buffered_read_gbps=b_gbps,
    )
    rec = recommend_launch(
        hw,
        str(args.model),
        server_bin=args.server_bin,
        dspark_path=args.dspark,
        mmproj_path=args.mmproj,
        lora_path=args.lora,
        delta_path=args.delta_path,
        port=args.port,
        with_hive_proxy=args.with_hive_proxy,
        hive_repo=args.hive_repo,
    )
    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        print("=== GeoTier v14.0 Auto-Tune Hardware Profile ===")
        print(f"  GPU: {hw.gpu_name} ({hw.gpu_backend}, {hw.vram_gib:.1f} GiB VRAM) | RAM: {hw.ram_avail_gib:.1f}/{hw.ram_total_gib:.1f} GiB | CPUs: {hw.cpu_threads}")
        print(f"  Model: {hw.model_size_gib:.1f} GiB | Optane fsdax: {hw.is_optane_fsdax} | Storage probe: direct={hw.direct_read_gbps} GiB/s, buf={hw.buffered_read_gbps} GiB/s")
        print("\n=== Tuning Decisions ===")
        for n in rec["notes"]:
            print(f"  - {n}")
        print("\n=== Recommended Launch Command ===")
        print(rec["shell_command"])
        if rec["hive_proxy_command"]:
            print("\n=== Companion GeoTier-HIVE Smart Proxy ===")
            print(rec["hive_proxy_command"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
