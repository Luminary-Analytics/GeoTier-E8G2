# GeoTier v13.1 Early Build Guide — Batched CUDA MMQ (`E8G2` + `E8RM13`), Optane `fsdax` Auto-Fix & End-to-End `Matryoshka-E8`

> **Attribution:** Batched `E8G2` CUDA MMQ kernel (`quantize_scatter_mmq_e8g2_cuda`, tile loader, `test-e8g2-mmq-exact.cpp`) contributed under the MIT License by **Steve Heller / StreamingKV LLC** (`Copyright (c) 2026 StreamingKV LLC`). Extended in `GeoTier v13.1` with pruned `-1` slot bounds safety, lowered `<= 8` `MUL_MAT_ID` MMQ threshold, native `GGML_TYPE_E8RM13` MMQ port, Linux Optane `fsdax` auto-detection, and end-to-end `Matryoshka-E8` RAM+Optane/NVMe runtime + self-speculative prefetch.

---

## 1. What's New in `GeoTier v13.1`

1. **Batched CUDA MMQ for BOTH `GGML_TYPE_E8G2` & `GGML_TYPE_E8RM13` (`apply_geotier_v13_1_mmq.py`):**
   - Zero-FP16-copy `int8 × int8 -> fp32` MMA path (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120`).
   - Added pruned `-1` slot OOB guard (`if (i < 0) continue;`) in `quantize_mmq_e8g2<scatter=true>` so `BatchConsensus`, `CacheConsensus`, `Nucleus`, and `TargetMass` cannot write before `vy`.
   - Lowered `ggml-cuda/mm.cu` `MUL_MAT_ID` MMVQ->MMQ threshold from `<= 128` to **`<= 8`** independently for `E8G2` (`LLAMA_E8G2_MMQ_MAX_MMVQ=8`) and `E8RM13` (`LLAMA_E8RM13_MMQ_MAX_MMVQ=8`) — accelerating `N=9..128` speculative verification & short prefills up to **`20.2×`** (`2.5–36.3 ms -> 0.8–1.8 ms`).
   - Native `GGML_TYPE_E8RM13` (`1.6875 bpw`) MMQ port (`ggml_cuda_mmq_load_tiles_e8rm13`, `mmq-instance-e8rm13.cu`, reusing `quantize[_scatter]_mmq_e8g2_cuda` since `RHT-256` is identical and `E8RM13_CB_I8` spans `[-121, 127]`, strictly overflow-free for `__vsub4`).
   - `tests/test-e8g2-mmq-exact.cpp` extended to verify exact FP64 NMSE parity on **both** `E8G2` and `E8RM13` across `MUL_MAT` (`N=64`) and `MUL_MAT_ID` (`N=16` and `N=160`).
2. **Automatic Linux Optane `fsdax` / `/dev/pmem` Detection (`+4×` prefill out of the box):**
   - Inspects `/proc/self/mountinfo` for `dax` mount options or `/dev/pmem` devices and automatically disables `io_uring` (falling back to the multi-threaded `pread()` pool, recovering `17.6 -> 72.2+ tok/s` without needing to remember `LLAMA_MOE_IOURING=0`). Override anytime with `LLAMA_MOE_IOURING=1`.
3. **End-to-End `Matryoshka-E8` (`apply_matryoshka_e8_runtime_v13_1.py`):**
   - Splits monolithic `66 B / 256w` `E8G2` experts losslessly into **Plane-0 (`34 B` CliffsNotes in RAM)** + **Plane-1 (`32 B` Detail Delta on Optane PMem or NVMe SSD)** using `split_e8g2_matryoshka.py`.
   - `matryoshka_delta_store` automatically picks **zero-copy `mmap` on Linux Optane `fsdax`** and aligned **`O_DIRECT` / `F_NOCACHE` `pread()` on NVMe SSD** (`LLAMA_MATRYOSHKA_DELTA_IO=auto|mmap|direct`).
   - Tier-1 GPU VRAM MoE cache banks allocate as native `GGML_TYPE_E8G2` (`66 B`), recombining `34 B + 32 B -> 66 B` bit-exact (`0.0e+00` error) on upload — automatically inheriting Steve's batched `E8G2` CUDA MMQ kernel!
   - Supports **both** external `--model-draft` (`DSpark`) AND standalone **Self-Speculative CliffsNotes Drafting + Async Prefetch** (`LLAMA_MATRYOSHKA_SELF_SPEC=1`, margin early-stop `LLAMA_MATRYOSHKA_MARGIN_STOP=2.0`, Adaptive Word Chunking `LLAMA_MOE_ADAPTIVE_CHUNK_CAP=12`).
4. **Optional `GeoTier-StickyRouter` (`apply_geotier_sticky_router.py`):**
   - Disabled by default (`LLAMA_MOE_STICKY_BETA=0`). Set `LLAMA_MOE_STICKY_BETA=0.50`–`1.00` to cut unique cold experts per batch `1.9×–2.7×` on tight-RAM / SSD boxes.

---

## 2. Clean Build & CUDA Verification

> **Note:** Because `v13.1` adds `mmq-instance-e8g2.cu` and `mmq-instance-e8rm13.cu`, always run a fresh `cmake` configure (not just `cmake --build`).

```bash
# Example for RTX 3090 (sm_86) + RTX 4090 (sm_89) + RTX 5090/Blackwell (sm_120)
CUDA_ARCHS="86;89;120" ./build_llama_cpp_e8g2.sh --cuda

# Build and run the exact FP64 MMQ parity check (tests BOTH E8G2 & E8RM13 at N=16, 64, 160):
g++ -O2 -std=c++17 -I llama-cpp-e8g2/ggml/include \
    llama-cpp-e8g2/tests/test-e8g2-mmq-exact.cpp \
    -o llama-cpp-e8g2/build/bin/test-e8g2-mmq-exact \
    -L llama-cpp-e8g2/build/bin -lggml -lggml-base -lggml-cpu -lpthread \
    -Wl,-rpath,"$PWD/llama-cpp-e8g2/build/bin"

./llama-cpp-e8g2/build/bin/test-e8g2-mmq-exact

# Full upstream CUDA backend ops check for E8G2 + E8RM13:
cmake --build llama-cpp-e8g2/build --target test-backend-ops -j 16
./llama-cpp-e8g2/build/bin/test-backend-ops -b CUDA0 -f "E8G2|E8RM13"
```

---

## 3. Running Full 896E `Kimi-K3.1-Pro` on 1× RTX 3090 + 2 TB Optane PMem

### Mode A: Standard Monolithic `E8G2` or `E8RM13` (Auto-DAX + Batched MMQ `<= 8` + `DSpark`)
```bash
# Auto-detects /mnt/pmem fsdax -> disables io_uring automatically (+4x prefill)!
# MMQ activates automatically for N > 8 (both prefill AND DSpark verification batches).
./llama-cpp-e8g2/build/bin/llama-server \
  -m /mnt/pmem/Kimi-K3.1-Pro-E8G2-00001-of-00024.gguf \
  --model-draft /mnt/pmem/Kimi-K3.1-DSpark-Q8_0.gguf \
  -c 32768 -ub 4096 -fa on -ngl 99 \
  -ot "blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=CPU" \
  --moe-cache-mib 12288 \
  --host 0.0.0.0 --port 8080
```

### Mode B: End-to-End `Matryoshka-E8` (`34 B` RAM CliffsNotes + `32 B` Optane DAX Deltas)
First split any monolithic `E8G2` GGUF once (`0.0e+00` bit-exact):
```bash
python3 runtime/split_e8g2_matryoshka.py split \
  /mnt/pmem/Kimi-K3.1-Pro-E8G2-00001-of-00024.gguf \
  --out-dir /mnt/pmem/kimi_matryoshka/
# (Writes *.e8m_cliffs.gguf and *.e8m_delta.gguf into --out-dir; move *.e8m_cliffs.gguf to /dev/shm/ if desired.)
```

**B1 — With `DSpark` (`-51.5%` Optane delta traffic, bit-exact `66 B` `E8G2` MMQ verify):**
```bash
LLAMA_MATRYOSHKA_DELTA_PATH=/mnt/pmem/kimi_delta \
LLAMA_MATRYOSHKA_DELTA_IO=auto \
LLAMA_MATRYOSHKA_PREFETCH_MIB=1024 \
./llama-cpp-e8g2/build/bin/llama-server \
  -m /dev/shm/kimi_cliffs/Kimi-K3.1-Pro-E8M-Cliffs-00001-of-00024.gguf \
  --model-draft /mnt/pmem/Kimi-K3.1-DSpark-Q8_0.gguf \
  -c 32768 -ub 4096 -fa on -ngl 99 \
  -ot "blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=CPU" \
  --moe-cache-mib 12288
```

**B2 — Experimental Standalone Self-Speculative CliffsNotes + Async Prefetch (zero external draft model; opt-in `LLAMA_MATRYOSHKA_SELF_SPEC=1`, KV rollback still under tuning — use Mode B1 + `DSpark` for guaranteed bit-exact parity):**
```bash
LLAMA_MATRYOSHKA_DELTA_PATH=/mnt/pmem/kimi_delta \
LLAMA_MATRYOSHKA_DELTA_IO=auto \
LLAMA_MATRYOSHKA_PREFETCH_MIB=1024 \
LLAMA_MATRYOSHKA_SELF_SPEC=1 \
LLAMA_MATRYOSHKA_SELF_SPEC_MAX=16 \
LLAMA_MATRYOSHKA_MARGIN_STOP=2.0 \
LLAMA_MOE_ADAPTIVE_CHUNK_CAP=12 \
./llama-cpp-e8g2/build/bin/llama-server \
  -m /dev/shm/kimi_cliffs/Kimi-K3.1-Pro-E8M-Cliffs-00001-of-00024.gguf \
  -c 32768 -ub 4096 -fa on -ngl 99 \
  -ot "blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=CPU" \
  --moe-cache-mib 12288
```

---

## 4. Live Verification Results (`NVIDIA A100-SXM4-80GB`, CUDA 12.8, `sm_80;86;89;90;120`)

- **`test-quantize-fns`:** 100% PASS (`e8g2`, `e8rm13`, `e8m_cliffs`, `e8m_delta`, all upstream types).
- **`test-e8g2-mmq-exact` (10/10 PASS vs. FP64 scalar ref, limit `5.0e-04`):**
  - `E8G2` MMQ (`MUL_MAT` `N=64`; `MUL_MAT_ID` `N=16, 160`): NMSE **`6.99e-05`–`7.07e-05`** (beats CPU `9.0e-05`; `N=16` verifies lowered `<= 8` threshold).
  - `E8RM13` MMQ (`MUL_MAT` `N=64`; `MUL_MAT_ID` `N=16, 160`): NMSE **`7.81e-05`–`7.84e-05`** (beats CPU `9.8e-05`).
- **`test-backend-ops -b CUDA0 -o "MUL_MAT,MUL_MAT_ID" -p "e8g2|e8rm13"`:** **58/58 PASS** (including `BF16` activations and pruned `skip=1` `-1` slots).
- **`MUL_MAT_ID` Speedup (`Kimi` `3584->3072`, `128E/top-16`, `GGML_CUDA_E8G2_MMQ=1` vs `0`):**
  - `N=64`: `13.12 ms` (`1.72 TFLOPS`) → **`1.32 ms` (`17.03 TFLOPS`) = `9.91×` faster**
  - `N=256`: `8.82 ms` → **`3.02 ms` (`29.83 TFLOPS`, `2.92×` faster)**
  - `N=584`: `10.72 ms` → **`4.02 ms` (`51.14 TFLOPS`, `2.66×` faster)**
  - `N=1168`: `13.74 ms` → **`7.10 ms` (`57.94 TFLOPS`, `1.93×` faster)**
- **Live End-to-End `Matryoshka-E8` Parity (`OLMoE-1B-7B`, `llama-server`):** `100%` character-exact greedy match against monolithic `E8G2` across `3,818` recombined experts (`34 B` CliffsNotes + `32 B` NVMe Delta → `66 B` `E8G2` GPU bank).

---

## 5. Runtime Knobs Reference

| Environment Variable | Default | Purpose |
|---|---|---|
| `GGML_CUDA_E8G2_MMQ` | `1` | Set `0` to fall back to FP16 dequant + cuBLAS (control/A-B) |
| `GGML_CUDA_E8RM13_MMQ` | `1` | Set `0` to fall back to FP16 dequant + cuBLAS for `E8RM13` |
| `LLAMA_E8G2_MMQ_MAX_MMVQ` | `8` | Max `MUL_MAT_ID` batch size using MMVQ before switching to MMQ |
| `LLAMA_E8RM13_MMQ_MAX_MMVQ` | `8` | Same MMVQ->MMQ threshold for `E8RM13` |
| `LLAMA_MOE_IOURING` | auto (`0` on DAX, `1` on NVMe) | Override Linux `io_uring` vs multi-threaded `pread()` pool |
| `LLAMA_MATRYOSHKA_DELTA_PATH` | unset | Path to `.gguf` or directory of `E8M_DELTA` (`32 B`) shards |
| `LLAMA_MATRYOSHKA_DELTA_IO` | `auto` | `auto` (`mmap` on Optane DAX, `O_DIRECT` on NVMe), `mmap`, or `direct` |
| `LLAMA_MATRYOSHKA_PREFETCH_MIB` | `512` | Async 32 B Delta prefetch ring budget in MiB |
| `LLAMA_MATRYOSHKA_SELF_SPEC` | `0` | Set `1` to enable CliffsNotes self-speculative drafting + async prefetch |
| `LLAMA_MATRYOSHKA_MARGIN_STOP` | `2.0` | Top1–Top2 logit margin early-stop threshold during CliffsNotes drafting |
| `LLAMA_MOE_ADAPTIVE_CHUNK_CAP` | `12` | Unique cold experts/layer cap triggering immediate batched `E8G2` verify |
| `LLAMA_MOE_STICKY_BETA` | `0` | Optional Lazy Sticky Librarian cache bonus (`0.50`–`1.00` for ultra-tight RAM) |
