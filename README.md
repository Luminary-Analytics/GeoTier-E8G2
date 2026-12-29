# GeoTier-E8G2: Universal 4 KB Codebook 2-Bit & 1.69-Bit Compression from 7B to 2.8T Frontier MoEs

[![Paper (Zenodo v12.3 / Local v13.5)](https://img.shields.io/badge/Paper-v13.5%20PDF-blue)](paper/geotier_e8g2_paper.pdf)
[![Hugging Face 2.8T Coder (187.7 GB / 239 GB / 383 GB)](https://img.shields.io/badge/HuggingFace-Kimi%20K3.1%20Coder%20(188GB%20%7C%20239GB%20%7C%20383GB)-brightgreen)](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF)
[![Hugging Face 30B Qwen3 (7.2 GB)](https://img.shields.io/badge/HuggingFace-Qwen3--30B--A3B%20E8RM13%20(7.2GB)-teal)](https://huggingface.co/LuminaryAnalytics/Qwen3-30B-A3B-E8RM13-GGUF)
[![Hugging Face 2.8T Full E8RM-13 (599.7 GB)](https://img.shields.io/badge/HuggingFace-Kimi%20K3.1%20Full%20E8RM13%20(599.7GB)-yellowgreen)](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-GGUF)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Official open-source repository for `E8G2` (`2.0625 bpw`), `E8RM-13` (`1.6875 bpw`), `Matryoshka-E8` (`1.06+1.00 bpw` bit-exact split), `GSQ-E8`, `GeoTier-DomainCarve` (`v2` XTML-protected & `v13.5` Energy-Weighted `256E-Energy`), and the GeoTier runtime through `v13.5`** by [Luminary Analytics](https://thedataforge.ai).
> Compress **2.8T `moonshotai/Kimi-K3.1-Pro`** **29.9× smaller than BF16** down to **`187.74 GB` (`174.85 GiB`, `256E-Energy`, `PPL = 2.1115` vs `2.0932`, `-51.5 GB` vs `336E-v2`)**, **`239.23 GB` (`336E-v2`)**, and **`383.40 GB` (`560E-v2`)** — running at **`33.02 tok/s` peak on 1× 96 GB Blackwell**, **`19.04 tok/s` peak under a strict 32 GB RTX 5090 cap** (`0.007 GiB/t` NVMe), **`72.2–107.6 tok/s` prefill on 1× 24 GB RTX 3090 + Optane PMem** via MIT-licensed batched CUDA MMQ kernels contributed by **StreamingKV LLC (Steve Heller)**, and **`15.34–16.98 tok/s` (`0.000 GiB/t` SSD) on a 256 GB Mac Studio M3 Ultra** (verified live in **Lumi** with 3 parallel native OpenAI tool calls, multi-bug `file_edit`, `3/3 pytest`, and `LEAKED_XTML_DELTAS=0`), plus **7.21 GB `Qwen3-30B-A3B-E8RM13`** at **`1,514 tok/s` prefill & `97–102 tok/s` live chat decode**!

### NEW in `GeoTier v13.1–v14.1` (`50.34 tok/s` Peak / `38.62 tok/s` 5090-Cap / `31.53 tok/s` 24 GB / `13.76 tok/s` 16 GB on `256E-Energy`!)
- **NEW Published 3-Platform Prebuilt Release — [`GeoTier v14.1`](https://github.com/Luminary-Analytics/GeoTier-E8G2/releases/tag/v14.1):** Prebuilt static binaries for **macOS Apple Silicon Metal**, **Linux x86\_64 CUDA 12.8**, and **Windows x86\_64 CUDA 12.8** (with verified `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` bundled), adding bit-exact `e8g2_fast_v13` + `E8G2` `MUL_MAT_ID` (`1.09×–1.27×`, `81/81` bit-identical) + `E8RM13` `MUL_MAT` (`1.07×–1.45×`, `25/25` bit-identical), all Matryoshka silent-fallback safety guards, 16-thread delta reader, multi-split `-XXXXX-of-YYYYY.gguf` naming preservation, and `geotier_autotune.py`.
- **NEW Live 4-Tier `Kimi-K3.1-Pro-256E-Energy` (`187.74 GB` / `174.85 GiB`, `29.9×` vs BF16, `PPL = 2.1115` vs `2.0932`) Benchmark** *(1× RTX PRO 6000 Blackwell, `8.2 GB/s` 1T `O_DIRECT` bare-metal XFS NVMe RAID-0, `DSpark-Q4_0` + `TargetMass 0.60` + `HotPin v2`, exact 6-turn coding workload; JSON in `benchmarks/results/blackwell96_kimi_v14_1_256e_energy_results.json`)*:

| Strict VRAM + RAM Tier (`256E-Energy`, `187.74 GB`) | Peak VRAM | Sync NVMe (`GiB/tok`) | T2 RAM Hit | Turn-1 (`dijkstra`) | **6-Turn AGG** | **Warm AGG** | **Peak Edit (`62/62`)** | Draft Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **96 GB Blackwell Peak (`HotPin v2`)** | **89.04 GiB** | **9.7 GiB (`0.026`)** | **97.88%** (`88.4%` T1) | **20.381 tok/s** | **32.854 tok/s** | **43.089 tok/s** | **50.344 tok/s** | 81.9% |
| **32 GB RTX 5090 Cap (`96 GiB` RAM)** | **28.56 GiB** | **135.2 GiB (`0.367`)** | **87.76%** | 8.006 tok/s | **17.938 tok/s** | **23.882 tok/s** | **38.616 tok/s** | **91.7%** |
| **24 GB Consumer Cap (`48 GiB` RAM)** *(RTX 3090/4090)* | **24.10 GiB** *(use `blk.34..92` for `<23.5 GiB`)* | 367.6 GiB (`0.999`) | **62.36%** | 4.203 tok/s | **12.826 tok/s** | **19.840 tok/s** | **31.534 tok/s** | **94.9%** |
| **16 GB Consumer Cap (`20 GiB` RAM)** *(RTX 4070 Ti SUPER + 32 GB PC)* | **15.54 GiB** | 491.9 GiB (`1.337`) | 15.59% | 0.207 tok/s | 1.029 tok/s | 3.420 tok/s | **13.756 tok/s** | **89.3%** |

  *(Honest quality note: zero-shot `--lora GeoField-Kimi-v1-Universal-LoRA.gguf` loaded cleanly onto `256E-Energy` at `+228 MiB` VRAM and passed executable `subtract_intervals` `5/5`, `min_path_cost` Dijkstra `5/5`, `math_increasing_4digit` `126`, and 2-turn `read_file → edit_file` bug-fix with `LEAKED_XTML=0`, while single-run `temp=1.0` arithmetic `49-35+1` slipped on both baseline and v1 LoRA — motivating `GeoField-Kimi-v2` RLVR math training.)*
- **NEW Published Checkpoint — `Kimi-K3.1-Pro-256E-Energy` (`187.74 GB` / `174.85 GiB`, `29.9×` vs BF16, `0.54` eff. bpw):** Carved bit-exact from `336E-v2` using exact 92-layer residual-stream expert energy (`||w_e · y_e||²`) captured by our V2 compact FP16 `.gact` collector (`440 GB → 6.6 GB`, `4m 43s` on 1× RTX 5090). Retains **`97.66%`** weighted expert energy (`min_layer = 91.20%`) and matches `336E-v2` within `0.09σ` on held-out coding+math perplexity (**`PPL = 2.1115 ± 0.205` vs `2.0932 ± 0.203`**) while cutting `51.5 GB` (`-21.5%`). Live now under [`256E-Energy/`](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF/tree/main/256E-Energy)!
- **Ledoit-Wolf Activation-Aware `GSQ-E8` + Precision-Floor Laws (`runtime/gsq_rco_repack_kimi.py`):** Cuts real 2.8T Kimi held-out NMSE by **`-36.3%` to `-49.5%`** (`GSQ-E8RM13` `6.63%` beats static `E8G2` `7.96%` on `blk.45.ffn_gate_shexp`). Our controlled 7-variant 2.8T shootout confirmed three hard precision-floor rules: (1) keep `E8G2` attention, `Q8_0` Gated DSA MLA (`attn_q_a/q_b/kv_a_mqa/indexer`), and `Q4_0` `ffn_routed_*` 100% untouched (double-quantizing `E8G2→E8RM13` adds `+2.54` PPL; 1-bit KDA breaks 4-way `g·q·k·v` at `+5.24` PPL; compressing DSA + `ffn_routed` raises `256E-Energy` PPL to `2.6581` and trips multi-step algebra); (2) compress only `Q4_0` `shexp` to `GSQ-E8G2` (`2.0625 bpw`) if targeting `-4.2 GiB` VRAM; (3) for 16 GB–24 GB consumer GPUs (e.g., RTX 4070 Ti SUPER / RTX 3090), use lossless upper-`shexp` CPU offload (`-ot '\.ffn_.*_exps\.=CPU,blk\.(3[8-9]|[4-8][0-9]|9[0-2])\.ffn_.*_shexp\.=CPU'`; see [README_WINDOWS_16GB.md](README_WINDOWS_16GB.md)).
- **Community CUDA Kernels (`Copyright (c) 2026 StreamingKV LLC (Steve Heller)`, MIT):** Integrated all three MIT-licensed contributions under `runtime/contrib/`:
  1. `e8g2_mmq_kernel_v13/` — Batched CUDA MMQ prefill (ported identically to `E8RM13`), achieving **`72.2–107.6 tok/s`** prefill on 1× RTX 3090 + Optane PMem (with `mm.cu` `ne2 <= 8` up to `20.2×` at 128 tok, and `LLAMA_MOE_IOURING=0` restoring `4×` on Optane `fsdax`).
  2. `e8g2_rotate_once_v13/` — Bit-identical small-batch Rotate-Once (`GGML_CUDA_E8G2_ROTATE_ONCE=0`, ported identically to `E8RM13`), `1.5×–6.0×` faster on `N=1..8`.
  3. `e8g2_fast_v13/` — Bit-identical small-batch fast plain `MUL_MAT` (`1..8` cols, `GGML_CUDA_E8G2_FAST=0`, single-multiply FP16 sign extraction + tuned `NR0=5..7` rows/warp, `1.0×–1.61×` single-call speedup on RTX 3090 Kimi attention shapes, `81/81` cases bit-identical), further extended in `apply_geotier_v14_1_e8rm13_and_id_fast.py` to routed MoE `MUL_MAT_ID` (both plain `NR0=7` and fused `gate+up` `NR0=4`) and `E8RM13` (`GGML_CUDA_E8RM13_FAST=0`, 512 B shared `uint4` XOR-mask table).
  See [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt) and [CONTRIBUTING.md](CONTRIBUTING.md).
- **16-Thread Rank-Split `Matryoshka-E8` & Zero-LUT x86\_64 AVX2/AVX-512BW `E8M_CLIFFS`:** Adds a 16-thread parallel Matryoshka delta batch reader, Rank-Split `LLAMA_MATRYOSHKA_FULL_RANKS=K`, multi-layer `L+1..L+3` prefetch, explicit safety guards on fallback paths (`--moe-cache-cpu-share` and batches `> LLAMA_MOE_CACHE_MAX_BATCH`), automatic `-XXXXX-of-YYYYY.gguf` multi-split naming preservation in `runtime/split_e8g2_matryoshka.py`, and native CUDA + zero-LUT AVX2/AVX-512BW `E8M_CLIFFS` kernels.
- **NEW `GeoTier-HIVE` Verified Repo Index & OpenAI Smart Proxy (`runtime/geotier_hive_context.py` + `runtime/geotier_hive_proxy.py`):** Zero-dependency Python stdlib companion that builds an incremental SHA-256 + git-HEAD stamped AST/symbol index across Python/C/C++/CUDA/Metal/Rust/JS/TS, answers structural symbol/import lookups in `<1 ms` with **0 LLM tokens / 0 NVMe reads** (supporting both non-streaming & SSE OpenAI `/v1/chat/completions`), maintains a dependency-hashed verified command cache, and packs tight line-referenced symbol slices (`@hive:sym1,sym2`, **`92.5%` prompt-token reduction** on `GeoTier-E8G2/runtime/` — `1,422` vs `19,018` full-file tokens) to keep KV-cache VRAM tiny on 16 GB GPUs.
- **Multimodal Vision (`mmproj-Kimi-K3.1-Pro-F16.gguf`, `903 MB`) & Cross-Carve RLVR Adapters (`GeoField-Kimi-v2-Universal-LoRA.gguf`, `112.2 MiB`, NEW! + `v1`, `238.9 MB`):** Both are published alongside `256E-Energy/`, `336E/`, and `560E/` in [`LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF`](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF). Trained via 5-stream RLVR + Vision + Lumi `v16_mix` directly on `256E-Energy`, **`GeoField-Kimi-v2-Universal-LoRA.gguf`** (`552` router-free tensors) hits **`13/16` (`81.25%`) held-out `Polyglot-16`** (**`8/8` Python**, `3/4` Rust, `2/4` JS, `0` distractor reads), lifts **`Endurance-14`** from `7/14 → 9/14` (`+14.3 pp`), and lifts **`Vision-12`** from `6/12 → 7/12` (`+8.3 pp`), transferring zero-shot across `256E`, `336E`, `560E`, `896E`, and 16 GB Windows.
- **Recommended Kimi-K3.1 Sampling Settings (Complete Set):** For coding and multi-turn tool-calling workloads, use Moonshot's recommended Kimi sampling settings **as a complete set**: `thinking` enabled with prior thinking preserved across turns, `temp=1.0`, and `top_p=0.95`.

### Runtime builds

The [v14.1 release](https://github.com/Luminary-Analytics/GeoTier-E8G2/releases/tag/v14.1)
publishes verified prebuilt `llama-server` binaries for macOS arm64 Metal,
Linux x86\_64 CUDA 12.8, and Windows x86\_64 CUDA 12.8 (with `cudart64_12.dll`,
`cublas64_12.dll`, and `cublasLt64_12.dll` bundled), including all three
StreamingKV LLC MIT CUDA kernels (`e8g2_mmq_kernel_v13`, `e8g2_rotate_once_v13`,
`e8g2_fast_v13`), our `E8G2` `MUL_MAT_ID` + `E8RM13` `MUL_MAT` fast extensions,
Matryoshka safety guards, and automatic `-XXXXX-of-YYYYY.gguf` split naming
preservation in `runtime/split_e8g2_matryoshka.py`.
For reproducible evaluation, build from a recorded source commit on `main`
and record the upstream `llama.cpp` revision and patch list. The updated
technical paper ([paper/geotier_e8g2_paper.pdf](paper/geotier_e8g2_paper.pdf))
covers through **`GeoTier v13.5`**.

**Windows v12.13 compatibility.** The published ZIP includes the CUDA runtime
but omits two libraries the server imports, `cublas64_12.dll` and
`cublasLt64_12.dll`. It requires an existing installation of those libraries.
Use the [official NVIDIA CUDA toolkit](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-microsoft-windows/index.html)
for cuBLAS. Avoid third-party DLL downloads. The updated packaging workflow
checks for all three libraries before compiling. Windows machines also need a
compatible NVIDIA driver and Microsoft Visual C++ runtime.

Manual workflow runs build and verify all three platforms without publishing.
For the next release, push a fresh version tag pointing to a reviewed commit on
main. The workflow requires three matching platform archives, checks their
notices and digests, and compares the draft downloads before publication.
Never reuse a failed tag or merge assets from other runs.

### Repository Layout
- `build_llama_cpp_e8g2.sh` & `Dockerfile` — 1-command build of upstream `llama.cpp` with the base `E8G2` / `E8RM-13` and GeoTier patchers (`--cuda`, `--metal`, `--cpu`), plus prebuilt binaries on [GitHub Releases](https://github.com/Luminary-Analytics/GeoTier-E8G2/releases/tag/v12.2) and automated multi-platform CI in `.github/workflows/release-geotier.yml`.
- `runtime/` — Native `GGML_TYPE_E8G2` (`2.0625 bpw`) and **`GGML_TYPE_E8RM13` (`1.6875 bpw`)** (ARM NEON SDOT, AVX2, `v12.2` tiled Metal `simdgroup_matrix` [`3.01×` prefill], zero-sync `ne2<=128` + `TILE_N=8` fused CUDA `sm_120`), `e8g2_pack_cuda.cu` & `e8rm13_pack_cuda.cu`, multi-split bit-exact **`carve_moe_gguf.py`**, XTML agentic trace collector **`collect_kimi_xtml_agentic_trace.py`**, `GeoTier-VRAMCache`, `GeoTier-2TierCache` (`crf_admit` + Zero-Copy `CUDA_Host` + `2 MiB` blocks), `GeoTier-LookaheadPrefetch`, `GeoTier-CacheConsensus`, `GeoTier-TargetMass`, `GeoTier-HotPin v2`, and `GeoTier-IoUring`.
- `upstream_pr/` — Standalone single-file `ggml-org/llama.cpp` PR #1 patch (`geotier_2tier_cache_upstream.patch`) and benchmarks.
- `benchmarks/` — Reproducible benchmark scripts and verified JSON logs (164 HumanEval, 100 GSM8K, bare-metal NVMe sweeps, live 2.8T Kimi Blackwell / 5090 / Mac Studio runs).
- `paper/` — Full **`v13.5`** technical report (`geotier_e8g2_paper.pdf` + LaTeX source & figures; [Zenodo Concept DOI](https://doi.org/10.5281/zenodo.25259531)).

---


# Kimi-K3.1-Pro-E8G2-GGUF (2.8T / 104B Active → 727 GB, Single RTX 5090 Verified)

**[<code>moonshotai/Kimi-K3.1-Pro</code>](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)** (2.78T text / 2.8T multimodal total, **104.4B active parameters per token**, 93 layers, 896 routed experts/layer) compressed with **E8G2** (`GGML_TYPE_E8G2`, 2.0625 bpw universal 4 KB FP16 8D spherical codebook + warp-register RHT-256) into **727.3 GB (678 GiB across 16 split GGUF files ≤ 47.3 GB)** — verified live on **single Blackwell GPUs** off real bare-metal local NVMe SSD, reaching **`9.811 tok/s` peak (`8.253 tok/s` warm, `7.774 tok/s` 6-turn agg)** under a strict **32 GB RTX 5090 VRAM cap** (`31.5 GiB` VRAM + `96 GiB` RAM, **`43.7×`–`55.1×`** vs v5.0 MooseFS AR) and **`14.451 tok/s` balanced / `19.714 tok/s` peak (`19.450 tok/s` warm, `1.056 GiB/tok` NVMe)** on a single **96 GB RTX PRO 6000 Blackwell** via **GeoTier v8.0** (`GeoTier-CacheConsensus` + `GeoTier-HotPin` + Zero-Memcpy Direct-to-RAM / Linux `io_uring`)! *(Open-source code & kernels: **[github.com/Luminary-Analytics/GeoTier-E8G2](https://github.com/Luminary-Analytics/GeoTier-E8G2)**.)* *(Note: our `687 tok/s` fused-CUDA benchmark is from our smaller 7B GPU-resident `OLMoE-1B-7B` demo, and our `173.7 tok/s` CUDA In-Graph `GeoTier-VRAMCache` benchmark is from `Qwen3-30B-A3B`, not Kimi.)*

> **Important Runtime Note (Read First):** `GGML_TYPE_E8G2` (`type = 44`) is a new 2.0625 bpw fixed-width vector quantizer currently being prepared for upstream `ggml-org/llama.cpp`. Until merged upstream (which will bring native support to Ollama, LM Studio, Jan, and KoboldCpp), run these weights using the included **1-command build script (`build_llama_cpp_e8g2.sh`)** or **`Dockerfile`** in this repository — both expose a drop-in OpenAI-compatible `llama-server` API.

---

## Key Highlights

| Metric | Native BF16 | Native MXFP4 | **Kimi-K3.1-Pro-E8G2 (`5090-hq`)** |
| :--- | :---: | :---: | :---: |
| **Total Text Parameters** | 2.780T (2.8T w/ MoonViT) | 2.780T | **2.780T (93 layers, 896 experts/layer)** |
| **Active Parameters / Token** | 104.4B (`k=16`) | 104.4B (`k=16`) | **104.4B (`k=16`) or 80.0B (`k=8` adaptive)** |
| **Disk Footprint** | 5.45 TB | 1.56 TB | **727.3 GB (678 GiB, 16 splits ≤ 47.3 GB)** |
| **Compression Ratio** | 1.00× | 3.49× | **7.49× vs BF16 (2.15× vs MXFP4)** |
| **RTX 5090 VRAM Usage (93L Backbone + 4K KV + KDA + CUDA Graphs)** | — | — | **27.54 – 27.81 GiB / 32.61 GiB (~5 GiB free)** |
| **Active Routed Expert I/O / Token** | ~97.2 GB | ~25.5 GB | **12.53 GB (`k=16`) / 6.26 GB (`k=8`)** |
| **Transcode Time (2.723T Routed Experts)** | — | — | **34 seconds GPU compute** (`0.37 s/layer`, 80B weights/s, 100.0000% FP32 parity) |

---

## Hybrid `5090-hq` Precision Layout (Preserving Gated DSA & KDA)

Kimi-K3.1-Pro's 93-layer backbone combines **69 Kimi Delta Attention (KDA)** linear-attention layers and **24 Gated DeepSeek Sparse Attention (Gated DSA)** full-attention layers, plus cross-layer attention residuals and SiTU gated experts. Naive uniform 2-bit quantization degrades recurrent KDA decay and DSA top-2048 sparse indexing.

Our `5090-hq` layout keeps every routing-, recurrence-, and attention-critical tensor in high precision while keeping the entire 56.9B 93-layer backbone inside **25.33 GB** (leaving ~5 GiB free VRAM on a 32 GB RTX 5090 for KV cache, KDA recurrent state, and CUDA graphs):

- **GPU-Resident 93-Layer Backbone (25.33 GB):**
  - `output.weight` (`lm_head`): `Q8_0` (1.25 GB)
  - All 92 MoE routers (`ffn_gate_inp`), KDA `conv1d`, DSA `indexer_proj`, RMSNorms, biases, and fused cross-layer attention residuals: `F32` (2.4 GB)
  - Gated DSA MLA projections: `Q8_0` / `F16` (1.50 GB)
  - KDA decay/beta recurrence projections: `F16` (0.44 GB)
  - `token_embd`, Layer 0 dense FFN, latent MoE `routed_up`/`routed_down`, and always-active `shared_experts`: `Q4_0` (10.8 GB)
  - Large KDA/DSA projections: `E8G2` (8.85 GB)
- **Offloaded Routed Experts (701.96 GB):**
  - All `92 × 896 × 3` routed expert projections (`2.723T` params): native `GGML_TYPE_E8G2` (2.0625 bpw, single universal 4 KB FP16 codebook)

*(Note: Following `llama.cpp`'s `KimiK31Model`, this text GGUF omits the 0.80 GB MoonViT-V2 `vision_tower` + `mm_projector` shards, which can be exported independently as an `mmproj` GGUF.)*

---

## Verified Live Single-RTX-5090 Evaluations

All four evaluations ran live end-to-end on a **single 32 GB NVIDIA GeForce RTX 5090** (`-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -t 14 --temp 0`) with **27.54–27.81 GiB / 32.61 GiB VRAM** and `EXIT_CODE=0`:

| Live 2.8T Evaluation Task | Active `k` | Active Routed I/O | 5090 VRAM | Prefill (Cloud MooseFS*) | Decode (Cloud MooseFS*) | Verified Live Output |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Factual Geography Q&A | `16/896` | 12.53 GB/tok | 27.54 GiB | 29.20 s/tok | 12.36 s/tok | `" Paris. The capital of Germany is Berlin. The capital of Italy is Rome."` |
| Python `merge_intervals` | `16/896` | 12.53 GB/tok | 27.54 GiB | 27.54 s/tok | 14.62 s/tok | **Clean, optimal `O(n log n)` Python** |
| **Python `merge_intervals` (Adaptive `k=8`)** | **`8/896`** | **6.26 GB/tok** | **27.54 GiB** | **11.06 s/tok (`2.49×`)** | **7.03 s/tok (`2.08×`)** | **Complete, bug-free, immutable-safe Python w/ `return merged`** |
| Multi-Step Algebra (`3x+7=28 → x²-5x+1`) | `16/896` | 12.53 GB/tok | 27.54 GiB | 18.36 s/tok | 12.46 s/tok | `" 3x + 7 = 28, 3x = 21, x = 7. x^2 - 5x + 1 = 7^2 - 5(7) + 1 = "` |

*\*Honest Storage-Bandwidth Accounting (Measured vs. Projected):* The live single-RTX-5090 Kimi runs above executed in a **cloud container** with 117 GB host RAM (~15% expert cache) backed by **MooseFS network storage (~0.85 GB/s)**, where GPU + AVX2 compute accounted for `< 1%` of step latency (`10.5 GB / 0.85 GB/s = 12.35 s/tok` vs `12.36 s/tok` measured). The following local bare-metal numbers are **bandwidth projections** (not yet measured on local desktop hardware):
- **Projected — Local PCIe Gen5 NVMe (10–14 GB/s) + 128 GB RAM:** ~**2.5–4.5 tok/s** with `DSpark-Q4_0 + GeoTier-BatchConsensus` (`4.51 GiB/emitted tok` measured below!)
- **Projected — Workstation with 512–768 GB DDR5 RAM + single RTX 5090:** **DDR5 memory-bandwidth bound** (multi-tok/s full-RAM AVX2/AMX streaming)

---

## NEW in v10.0: World-First Sub-600 GB 2.8T `Kimi-K3.1-Pro-E8RM13` (`599.66 GB`, `1.6875 bpw`) — `20.76 tok/s` Warm Single-Blackwell & `13.39 tok/s` Strict 32 GB RTX 5090 Cap!

> **Weights now live on Hugging Face:** [`LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-GGUF`](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-GGUF) (`599.66 GB` across 16 splits ≤ `38.95 GB`, `-127.7 GB` / `-17.6%` smaller than `E8G2`, **`9.09×` compression vs BF16** / **`2.60×` vs native MXFP4**), packed end-to-end with `runtime/stream_pack_kimi_k31_e8g2.py --profile 5090-hq-e8rm13` + `runtime/e8rm13_pack_cuda.cu` (`100.00%` exact byte parity with C++ `quantize_row_e8rm13_ref`, `MUL_MAT` 13/13 OK, `MUL_MAT_ID` 3/3 OK on Blackwell `sm_120`).

Benchmarked live on **1× NVIDIA RTX PRO 6000 Blackwell** (`96 GB` VRAM, `251 GB` RAM, bare-metal `6.4 GB/s` 1T `O_DIRECT` local NVMe, `benchmarks/bench_blackwell96_kimi_v10.py`, full verified JSON in `benchmarks/results/blackwell96_kimi_v10_e8rm13_results.json`):

| Live 2.8T `Kimi-K3.1-Pro-E8RM13` (`599.66 GB`) Config *(6 coding turns / `368` tokens, bare-metal local NVMe, `DSpark-Q4_0`)* | VRAM Used | Sync NVMe (`GiB/tok`) | T2 RAM Hit | Turn-1 (`dijkstra`) | **6-Turn AGG** | **Warm AGG** | **Peak Edit (`62/62`)** | Draft Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *v8.0 `E8G2` (`727.3 GB`) `CC p=0.45` (`n=8`, prev balanced)* | *89.5 GiB* | *594.3 GiB (`1.615`)* | *39.66%* | — | *9.431 tok/s* | *13.792 tok/s* | *14.451 tok/s* | *92.6%* |
| *v8.0 `E8G2` (`727.3 GB`) Strict 32 GB 5090 Cap (`p=0.45`)* | *31.5 GiB* | *879.8 GiB (`2.391`)* | *46.56%* | — | *7.774 tok/s* | *8.253 tok/s* | *9.811 tok/s* | *88.6%* |
| `v10_rm13_cc45_n8_save` (`CC p=0.45, n_max=8`, cold save) | 89.1 GiB | 410.0 GiB (`1.114`) | 52.63% | 6.264 tok/s | 10.027 tok/s | 9.423 tok/s | 14.850 tok/s | 78.8% (`327/415`) |
| **`v10_rm13_tm60_hpv2_n16` (`TargetMass 0.60 + HotPin v2 + n=16`, Champion!)** | 89.2 GiB | **415.8 GiB (`1.130`)** | 51.45% | **9.090 tok/s** | **15.086 tok/s** *(+60% vs v8.0!)* | **20.763 tok/s** | **20.489 tok/s** | **87.5%** (`336/384`) |
| **`v10_rm13_cc35_hpv2_n16` (`CC p_cold=0.35 + HotPin v2 + n=16`, Ultra-Low-IO)** | 89.3 GiB | **202.9 GiB (`0.551`, `-80%` vs v7.1!)** | **67.19%** | 8.275 tok/s | **14.554 tok/s** | **19.946 tok/s** | **19.927 tok/s** | **87.8%** (`337/384`) |
| **`v10_rm13_5090cap_96g_tm60` (STRICT 32 GB RTX 5090 Cap + `96 GiB` RAM)** | **31.2 GiB** | **774.8 GiB (`2.105`)** | **47.52%** | 5.686 tok/s | **9.370 tok/s** *(+20.5% vs v8.0!)* | **13.206 tok/s** *(+60% vs v8.0!)* | **13.385 tok/s** | **85.2%** (`335/393`) |

- **100% Quality Gate Passed Across All 4 Live Configurations:** Every configuration — including `v10_rm13_cc35_hpv2_n16` (`0.551 GiB/tok` NVMe) and the strict 32 GB RTX 5090 cap — generated clean, optimal `heapq` `dijkstra` on Turn 1 and exact, character-clean Python edits across all 6 turns (eliminating v8.0's cold Turn-1 stub at `p_cold=0.35`).
- **`GeoTier-HotPin v2` Live 2.8T Telemetry:** Pre-warmed **`64.00 GiB` Tier-2 RAM in `2.89 s` (`22.18 GiB/s`) + `9,245` Tier-1 GPU VRAM slots (`59.99 GiB`) in `3.32 s` (`18.08 GiB/s`)**, rescuing **`47.18%`** of active experts directly from GPU VRAM on `v10_rm13_tm60_hpv2_n16` (`82.64%` T1 hit rate). *(Also fixed in `runtime/apply_geotier_vram_hotpin.py`: guarded `borrow_create()` with `g.lru.n_filled == 0 && !g.dev.dev_newer` so tiny `T1` budgets like `1536 MiB` never trip `GGML_ASSERT` when pre-warmed from a `.vram` manifest.)*

---

## NEW in v9.0: Sub-2-Bit `GGML_TYPE_E8RM13` (`1.6875 bpw`, `599.6 GB` 2.8T Kimi!) + `GeoTier-TargetMass` + `GeoTier-HotPin v2`

v9.0 breaks the **sub-2-bit / sub-600 GB** barrier with three compounding upgrades in `runtime/` (compiled & verified end-to-end across CPU NEON/AVX2, Apple Metal `test-backend-ops` 3/3 OK, and CUDA `sm_120`):
1. **`GGML_TYPE_E8RM13` (`1.6875 bpw`, `54 B / 256w`, `runtime/apply_e8rm13_{core_cpu,gpu}.py` + `e8rm13_pack_cuda.cu`):** Replaces 8-bit signs with a 5-bit `[8,5,2]` linear Reed-Muller sign group (`RM(1,3) ∪ (RM(1,3) ⊕ 0x03)`) × `256` signed 8D spherical prototypes in a single universal **`4 KB` FP16 shared-memory codebook**, packed in a zero-padding bit-planar warp layout (`d[2B] + qs[32B] + hs_lo[16B] + hs_hi[4B] = 54 B`). Uses an exact $O(1)$ algebraic sign-mask decoder (32× faster than brute-force 8,192 search) and `__ballot_sync` warp packing.
   - **Shrinks expert tensors `-18.2%` vs `E8G2`** (`Qwen3-30B-A3B`: `7.93 GiB → 6.72 GiB`; **2.8T `Kimi-K3.1-Pro`: `727.3 GB → 599.6 GB`**, `-127.7 GB`!), packing **`+20.8%` more experts into the exact same GPU VRAM & Host RAM** (`1,051` vs `870` slots in `1.00 GiB`).
   - **Full 164 HumanEval + 100 GSM8K (`Qwen3-30B-A3B`, `Smooth-ffn_norm` + 3-step PGD, zero imatrix needed):** **`82.32%` HumanEval (`135/164`, only `14` logic `AssertionError`s — tied with `UD-IQ1_M` and beating `IQ2_XXS`'s `16`) + `92.0%` GSM8K**.
2. **`GeoTier-TargetMass` (`runtime/apply_geotier_target_mass.py`, `LLAMA_MOE_TARGET_MASS=0.60`):** Cache-first greedy set-cover routing that fills probability mass from VRAM → RAM → cold NVMe until `sum(p) >= 0.60`, mathematically guaranteeing `>= 60%` router mass even on cold Turn 1 while setting a **new all-time aggregate real `F_NOCACHE` NVMe record (`46.07 tok/s`)**.
3. **`GeoTier-HotPin v2` (`runtime/apply_geotier_vram_hotpin.py`, `LLAMA_MOE_VRAM_HOTPIN=1`):** Pre-warms Tier-1 GPU VRAM directly from a `~10 KB` `.vram` manifest (`1,051` E8RM-13 slots / `1.00 GiB` in `534 ms`), rescuing **`48.2%`** of expert activations directly from VRAM on Turn 1 and cutting **Turn-1 NVMe `-34.8%` (`29.75 → 19.39 MiB/tok`)**.

| Real `F_NOCACHE` NVMe Shootout *(`Qwen3-30B-A3B`, `T1=1024 MiB` VRAM, `T2=1152 MiB` RAM, `DSpark-Q4_0`, 6 coding turns)* | Model Size | **6-Turn AGG** | **Edit tok/s** | **Sync NVMe (`MiB/tok`)** | T2 Hit | Draft Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v7.1 `E8G2` + `BatchConsensus p=0.60` | 7.93 GiB | 33.79 tok/s | ~59 tok/s | 25.84 | ~44% | — |
| v8.0 `E8G2` + `CacheConsensus p=0.45` | 7.93 GiB | 38.32 tok/s | 77.14 tok/s | 19.88 | — | — |
| v9.0 `E8G2` + `TargetMass 0.60` (control) | 7.93 GiB | 44.89 tok/s | 74.68 tok/s | 18.065 | 52.68% | 772/1209 |
| **v9.0 `E8RM-13` + `BatchConsensus p=0.60`** | **6.72 GiB** | **40.96 tok/s** | 66.60 tok/s | **17.429 (`-32.5%`)** | 46.52% | 766/1203 |
| **v9.0 `E8RM-13` + `CacheConsensus p=0.45`** | **6.72 GiB** | **45.42 tok/s** | **78.12 tok/s** | **14.646 (`-43.3%`)** | **54.85%** | 801/1312 |
| **v9.0 `E8RM-13` + `CacheConsensus p=0.35`** | **6.72 GiB** | **45.22 tok/s** | **85.74 tok/s** | **12.985 (`-49.7%`!)** | 54.63% | 780/1233 |
| **v9.0 `E8RM-13` + `TargetMass 0.60` (New Champion)** | **6.72 GiB** | **46.07 tok/s** | 75.20 tok/s | **14.647 (`-43.3%`)** | 51.04% | 787/1325 |

### v9.0+ / v10.0 Local Pareto & NVMe Tuning Findings (`$0` M3 Ultra Verification)
- **New All-Time Real `F_NOCACHE` NVMe Records (`Qwen3-30B-A3B-Smooth-PGD-E8RM13.gguf`, `6.72 GiB`, `T1=1024 MiB`, `T2=1152 MiB`, `256 MiB` `d=1` prefetch ring, `DSpark n_max=24, p_min=0.55`):**
  - **`TargetMass 0.60` Champion:** **`48.23 tok/s` aggregate** (`74.02` edit, `13.554 MiB/tok` NVMe `-47.5%` vs v7.1)
  - **`CacheConsensus p_cold=0.35` Speed Mode:** **`47.96 tok/s` aggregate / `92.14 tok/s` edit** (`12.481 MiB/tok` NVMe **`-51.7%`** vs v7.1; up to `98.60 tok/s` edit at `p_min=0.40`)
- **Native `GGML_TYPE_E8RM13` End-to-End Parity & Sub-1.69 bpw Cliff Ablation (164 HumanEval + 100 GSM8K):**
  - **Native `6.72 GiB` `E8RM-13` (`1.6875 bpw`, `599.6 GB` Kimi):** **`93.0%` GSM8K**, only **`14` real logic `AssertionError`s** (`2` syntax errors) — exact tie with `9.0 GiB` `UD-IQ1_M` (`14`) and 1 problem off `16.5 GiB` `Q4_K_M` (`13`), running at `160–178 tok/s` on Metal.
  - **`ZipfBits E8RM-13/E8RM-11` (`1.54 bpw` avg, `~536–545 GB` Kimi):** `79.27%` raw HumanEval (`130/164`), `92.0%` GSM8K, `1` syntax error, `24` logic errors (viable `-64 GB` ultra-compact option).
  - **Honest Negative Results:**
    - `ZipfBits E8RM-10` (`1.41 bpw`, `6.27 dB` cold tail) crossed the coding cliff (`67.68%` HE, `26` logic fails despite `93%` GSM8K).
    - **Cold-tail neuron-aligned expert merging (`128 → 96`) collapsed Python syntax (`7.93%` HE, `85` SyntaxErrors) despite `94%` GSM8K** (orthogonal cold experts `cos = 0.041` carry specialized syntax) — proving `E8RM-13` (`1.6875 bpw`) is the true lossless-coding Pareto knee!
    - Multi-layer `d=2/3` prefetch increased `pf_hidden` (`44% → 58%`) but slowed wall-clock (`47.4 → 30–34 tok/s`) from head-of-line SSD queue blocking on speculative over-reads; **`d=1` + `256 MiB` ring** is strictly faster.

---

## NEW in v8.0: `14.45–19.71 tok/s` Single-Blackwell & `9.81 tok/s` Under Strict 32 GB RTX 5090 Cap (`GeoTier-CacheConsensus` + `GeoTier-HotPin` + Zero-Memcpy Direct-to-RAM / `io_uring`)

v8.0 adds three compounding breakthroughs in `runtime/` (**100% open-source** at **[`Luminary-Analytics/GeoTier-E8G2`](https://github.com/Luminary-Analytics/GeoTier-E8G2)**):
1. **`runtime/apply_geotier_cache_consensus.py` (`GeoTier-CacheConsensus` — Tier-Aware Asymmetric MoE Routing):** Prunes aggressively on cold NVMe misses (`p_cold = 0.45`) while freely rescuing tail experts **already resident in Tier-1 GPU VRAM (`p_vram = 0.98`, 0 NVMe + 0 PCIe DMA)** and selectively rescuing **Tier-2 Host RAM (`p_ram = 0.75`, 0 NVMe)**. On full 164 HumanEval + 100 GSM8K (`Qwen3-30B-A3B` over real `F_NOCACHE` NVMe), `CacheConsensus` rescues **`+10.98%` HumanEval (`62.80% → 73.78%`) and `+10.0%` GSM8K (`82.0% → 92.0%`)** at `p_cold=0.35` (`+31.5%` speed, `-36.7%` NVMe), and matches v7.1's `p=0.60` HumanEval identically (`76.83%`) at `p_cold=0.45` (`-23.0%` NVMe, `+22.2%` edit speed).
2. **`runtime/apply_geotier_hotpin.py` (`GeoTier-HotPin`):** Progressive `4 GiB` async chunk initialization (`< 3s` startup overhead) + compact `< 1 MB` persistent Zipf hot-expert manifest that warm-loaded **`32.00 GiB` (`16,384 × 2 MiB` blocks) in `1.96s` at `16.33 GiB/s` zero-memcpy `O_DIRECT`** on 2.8T Kimi (cutting Turn-1 NVMe `2.02×` on Qwen3).
3. **`runtime/apply_geotier_iouring.py` (Zero-Memcpy Direct-to-RAM-Cache + Linux `io_uring` `QD=64`):** Pre-reserves pinned `CUDA_Host` Tier-2 slots *before* issuing `2 MiB` NVMe miss reads so `O_DIRECT` lands directly in `ram_cache` (zero miss-admission `memcpy`, firing `340k–777k` times per run!), plus raw `<linux/io_uring.h>` out-of-order CQE → GPU DMA with clean auto-fallback if container seccomp returns `EPERM`.

| Live 2.8T Kimi v8.0 Config *(1× RTX PRO 6000 Blackwell, `188 GB` RAM, bare-metal `7.0 GB/s` 1T `O_DIRECT` local NVMe RAID-0, 6 coding turns / `368` tokens, `n_max=8`)* | VRAM Used | Boot | Sync NVMe (`GiB/tok`) | T2 Hit | **6-Turn AGG** | **Warm AGG** | **Peak Edit** | Draft Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v71_control_pread` (same-host v7.1 control, `p=0.60/mk=4`) | 89.4 GiB | 35.2s | 1,009.6 GiB (`2.744`) | 26.40% | 5.619 tok/s | 5.503 tok/s | 10.211 tok/s | 84.6% (`323/382`) |
| `v80_iouring_async_save` (Zero-Memcpy Direct-to-RAM, bit-exact) | 89.4 GiB | 30.2s | 1,009.6 GiB (`2.744`) | 26.40% | 6.150 tok/s | 7.734 tok/s | 11.138 tok/s | 84.6% (`323/382`) |
| `v80_hotpin_warm_boot` (+`32 GiB` manifest in `1.96s`, bit-exact) | 89.4 GiB | 31.8s | 1,002.6 GiB (`2.724`) | 27.00% | 6.371 tok/s | 7.897 tok/s | 11.132 tok/s | 84.6% (`323/382`) |
| **`v80_cc_balanced_p45` (`p_cold=0.45, v98/r75`, Recommended Default)** | 89.5 GiB | 35.5s | **594.3 GiB (`1.615`, `-41.1%`)** | 39.66% | **9.431 tok/s** | **13.792 tok/s** | **14.451 tok/s** | **92.6%** (`338/365`) |
| **`v80_cc_speed_p35` (`p_cold=0.35, v98/r75`, Peak Speed Mode)** | 89.5 GiB | 33.1s | **388.6 GiB (`1.056`, `-61.5%`)** | **49.96%** | **12.960 tok/s** | **19.450 tok/s** | **19.714 tok/s** | **93.4%** (`324/347`) |
| **`v80_rtx5090_cap_96g_cc_p45` (Strict 32 GB RTX 5090 + 128 GB PC)** | **31.5 GiB** | **24.6s** | 879.8 GiB (`2.391`) | 46.56% | **7.774 tok/s** | **8.253 tok/s** | **9.811 tok/s** | **88.6%** (`334/377`) |

*(Honest quality note: `v80_cc_balanced_p45` and `v80_rtx5090_cap_96g_cc_p45` generated clean, syntactically valid Python on all 6 turns including full `heapq` `dijkstra`; `v80_cc_speed_p35` emitted a stub comment on cold Turn 1 before hitting `100%`-exact warm code edits at `19.714 tok/s`, so `p_cold=0.45` is our recommended production coding default. On Runpod Docker, seccomp blocked `io_uring_setup` with `EPERM`, cleanly falling back to the 8-thread `pread` pool; bare-metal Linux desktops get `io_uring` `QD=64` on top.)*

---

## v7.1 Archive: `4.947 tok/s` Live Single-Blackwell (`3.211 tok/s` Under 32 GB RTX 5090 Cap!) via Zero-Copy `CUDA_Host` + `2 MiB` `crf_admit` Tier-2 RAM

Validating our **Zero-Copy `CUDA_Host` pinned + adaptive `2 MiB` block** `GeoTier-2TierCache` live on a single **NVIDIA RTX PRO 6000 Blackwell** (`95.6 GiB` VRAM, `175.1 GiB` RAM, **`3.77 GB/s`** 4-thread `O_DIRECT` local NVMe, 6 coding turns / `368` decode tokens, 100% bit-exact `323/382` draft acceptance, `62/62` = `100%` on warm edit) completely eliminated v7.0's `~75s` page-fault/`memcpy` overhead and turned every GB of saved NVMe directly into linear wall-clock speed:

| Live 2.8T Kimi v7.1 Config *(`3.77 GB/s` 4T `O_DIRECT` local NVMe, 6 coding turns, 368 tok, 100% bit-exact `323/382` acc)* | VRAM Used | T1 VRAM Hit | T2 Zero-Copy `2 MiB` RAM Hit (`crf_admit`) | Total NVMe Read (`GiB/tok`) | **6-Turn AGG** | **Warm Steady-State** | **Peak Edit (`62/62`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rtx5090_cap_ram0_baseline` (32 GB cap, `0 GiB` T2) | 32.0 GiB | 5.86% | 0.00% | 2,080.6 GiB (`5.65`) | 1.862 tok/s | 2.230 tok/s | 3.064 tok/s |
| **`rtx5090_cap_t2_96g_zchp_2m` (128 GB RTX 5090 PC)** | 32.2 GiB | 5.86% | **34.93%** (`96 GiB`) | 1,369.6 GiB (`3.72`) | **2.305 tok/s** | **2.665 tok/s** | **3.156 tok/s** |
| **`rtx5090_cap_t2_max_zchp_2m` (192 GB RTX 5090 PC)** | 32.3 GiB | 5.86% | **41.08%** (`136 GiB`) | 1,242.8 GiB (`3.38`) | **2.616 tok/s** | **2.933 tok/s** | **3.211 tok/s** |
| `blackwell96_t1_60g_t2_max_n16` (`60G` T1 + `136G` T2, `n=16`) | 91.7 GiB | **60.14%** | **26.51%** (`136 GiB`) | **1,008.5 GiB (`2.74`)** | 2.719 tok/s | 3.352 tok/s | 4.581 tok/s |
| **`blackwell96_t1_60g_t2_max_n8` (`60G` T1 + `136G` T2, `n=8`)** | 91.6 GiB | **60.14%** | **26.51%** (`136 GiB`) | **1,008.5 GiB (`2.74`)** | **2.766 tok/s** | **3.454 tok/s** | **4.947 tok/s** *(`27.8×` vs MooseFS!)* |

*(Bonus architectural finding: direct weight probing revealed Kimi-K3.1-Pro's `ffn_norm` has `7.69×–17.50×` residual outliers, yet its dense `Q4_0` latent down-projection `ffn_routed_down` has a flat **`1.05×` max/med (`1.03×` p99/med)** row-RMS profile — acting as a built-in learned incoherence projection that already flattens outliers before they hit our 2-bit `E8G2` routed experts!)*

---

## v7.0 Archive: `2.279 tok/s` Live 1× RTX 5090 (`44 GiB` RAM = 64 GB PC) + `crf_admit` (`2.00×` Hit Rate) + `GeoTier-LookaheadPrefetch`

v7.0 ships four major algorithmic & systems upgrades in `runtime/` (**Blackwell CUDA `sm_120a` + Apple Metal verified**):
1. **`runtime/apply_geotier_2tier_cache.py` (Zero-Copy HugePage `GeoTier-2TierCache` with `crf_admit` default):** Upgrades Tier-2 Host-RAM eviction from plain LRU to **$O(1)$ 8-Class Decayed-CRF + Admission Filtering (`LLAMA_MOE_RAM_CACHE_POLICY=crf_admit`)**, plus **Zero-Copy `CUDA_Host` pinned DMA** (fallback: 8-thread pre-faulted `MADV_HUGEPAGE`) and **adaptive block granularity** (`256 KiB` for `<16 GiB`, **`2 MiB`** for `>=16 GiB` / 2.8T MoEs). Doubles Tier-2 RAM hit rate vs LRU at tight RAM budgets: **`2.02×`** on `Qwen3-30B-A3B` at 10% RAM (`19.80% → 39.95%`) AND **`2.00×` LIVE on 2.8T `Kimi-K3.1-Pro`** using only `44 GiB` (`6.05%` of 727 GB: `13.64% → 27.24%`, saving `362 GiB` NVMe I/O!).
2. **`runtime/apply_geotier_prefetch.py` (`GeoTier-LookaheadPrefetch` + Async Dual-Pipeline):** Zero-training cross-layer router lookahead (`L → L+1`, supporting both standard MoEs and Latent-MoE `Kimi-K3.1-Pro` via `probs_in->src[1]` with zero extra GPU syncs, `BatchConsensus`-filtered) + concurrent RAM-DMA / NVMe-miss dual-pipelining. Hides **`71.81%`** of cold NVMe misses at **`86.84%` precision** on `Qwen3-30B-A3B` (`+30.0%` edit speedup `63.06 → 81.99 tok/s` at `0%` RAM) and achieves **`72.3%` live precision** on 93-layer 896-expert 2.8T Kimi.
3. **`runtime/build_smooth_ffn_qwen3.py` (`Smooth-ffn_norm`):** Exact zero-byte AWQ-style outlier equalization lifting coarse block-256 pure `E8G2` by **`+3.66%` HumanEval (`79.88% → 83.54%`) and `97.0%` GSM8K** (within 1 pt of 16.5 GiB `Q4_K_M`) and `7.23 GiB` `Ultra165` to **`84.15%` HumanEval**.

| Live 2.8T RTX 5090 v7.0 Shootout *(Bare-Metal Local NVMe `4.60 GB/s` 4T / `~5.8 GB/s` 8T `O_DIRECT`, `44 GiB` Host RAM = `6.05%` of Kimi = 64 GB PC regime, 4 coding turns, 240 decode tok, 100% bit-exact `216/238` acc, `60/60` on code edits)* | Peak Edit (`code_edit_short`) | Exact v6 2-Prompt AGG | 4-Turn AGG | Tier-2 RAM Hit | RAM Served | Real `O_DIRECT` NVMe Read |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kimi_v7_ram0_nopf` (`0%` RAM, `PF=0`, same host) | 2.153 tok/s | 1.722 tok/s | 1.883 tok/s | 0.00% | 0 GiB | 1,317.6 GiB (`5.49 GiB/tok`) |
| `kimi_v7_ram0_pf` (`0%` RAM + `LookaheadPrefetch`, `72.3%` prec) | 2.039 tok/s | 1.644 tok/s | 1.800 tok/s | 0.00% | 0 GiB | 1,299.6 GiB (`5.41 GiB/tok`) |
| `kimi_v7_t2lru_nopf` (`44 GiB` **LRU**, `PF=0`) | 2.156 tok/s | 1.942 tok/s | 1.916 tok/s | 13.64% | 176.8 GiB | 1,140.9 GiB (`4.75 GiB/tok`) |
| `kimi_v7_t2crf_nopf` (`44 GiB` **`crf_admit`**, `PF=0`) | 1.860 tok/s | 1.608 tok/s | 1.759 tok/s | **27.00%** | **350.9 GiB** | **966.7 GiB (`4.03 GiB/tok`)** |
| **`kimi_v7_full_t2crf_pf` (FULL v7.0: `crf_admit` + `PF` + Dual-Pipeline)** | **2.279 tok/s** *(`12.8×` vs MooseFS!)* | **1.924 tok/s** | 1.893 tok/s | **27.24%** *(2.00× LRU!)* | **351.0 GiB** | **955.6 GiB (`3.98 GiB/tok`, `-362 GiB`!)** |

---

## v6.0 Reference: Live Bare-Metal NVMe (`6.36 GB/s`) 2.8T Kimi + `GeoTier-VRAMCache` + `GeoTier-2TierCache`

v6.0 ships two major storage/caching upgrades in `runtime/` (**Blackwell CUDA `sm_120a` + Apple Metal verified**):
1. **`runtime/apply_geotier_vram_cache.py` (`GeoTier-VRAMCache`):** Unifies `GeoTier-BatchConsensus` (`-1` pruned sentinels) natively with `llama.cpp`'s GPU VRAM CRF cache (`--moe-cache-mib`), multi-threaded `O_DIRECT`/`F_NOCACHE` NVMe ring buffer, and Blackwell CUDA In-Graph zero-split `cache_assign` kernel (`internal-ops.cu`). Solves the **Speculative VRAM-Cache Thrashing Paradox**.
2. **`runtime/apply_geotier_2tier_cache.py` (`GeoTier-2TierCache`):** Adds a lock-free `O(1)`-LRU aligned `256 KiB` Host-RAM slab cache (`LLAMA_MOE_RAM_CACHE_MIB=<N>`) with pinned-DMA coalescing between Tier-1 VRAM and Tier-3 `O_DIRECT`/`F_NOCACHE` NVMe — eliminating `O_DIRECT`'s 0%-host-RAM penalty without triggering Linux `mmap` page-fault locks (**`88.85%` Tier-2 RAM hit rate** and **`18.84×` real NVMe Direct-IO reduction** on `Qwen3-30B-A3B-GeoTier-Sub2-Hybrid`!).

| Live 2.8T RTX 5090 Config *(Local Bare-Metal `6.36 GB/s` 4-thread `O_DIRECT` NVMe SSD, 117 GB RAM, 15 EPYC vCPUs, greedy `temp=0`)* | `code_dijkstra` (48g) | `code_edit_short` (64g) | **AGG Decode** | Prefill (`pp`) | RTX 5090 VRAM | Real `O_DIRECT` NVMe Read | Speedup vs `mmap` AR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *v5.0 MooseFS FUSE (`654 MB/s`) AR baseline (context)* | *0.178 tok/s* | — | *0.178 tok/s* | *0.15 tok/s* | *27,534 MiB* | *(MooseFS)* | *0.67×* |
| Local NVMe `mmap` AR (`p=1.00`, Linux page-fault lock) | 0.264 tok/s | — | 0.264 tok/s | 0.24 tok/s | 27,510 MiB | *(mmap)* | 1.00× |
| Local NVMe `mmap` + `Hybrid ngram+DSpark` + `BatchConsensus` | 0.599 tok/s | 0.382 tok/s (`95.2%` acc) | 0.460 tok/s | 0.50–0.68 tok/s | 29,114 MiB | *(mmap)* | 1.74× |
| Upstream `llama_moe_cache (2048 MiB)` + `O_DIRECT` AR | 0.500 tok/s | 0.478 tok/s | 0.496 tok/s | 0.43–1.96 tok/s | 29,548 MiB | 1,544.6 GiB (`13.79 GiB/tok`) | 1.88× |
| **`GeoTier-VRAMCache (1536 MiB)` + `O_DIRECT` + `BatchConsensus` AR** | **1.302 tok/s** | **1.041 tok/s** | **1.159 tok/s** | **1.93–3.75 tok/s** | 29,036 MiB | **644.0 GiB (`5.75 GiB/tok`, `2.40×` less)** | **4.39×** |
| **`GeoTier-VRAMCache (1536 MiB)` + `O_DIRECT` + `Hybrid ngram+DSpark` + `BatchConsensus`** | **1.065 tok/s** | **1.550 tok/s** (`95.2%` acc, `59/62`) | **1.321 tok/s** | **0.81–3.83 tok/s** | 31,306 MiB | **573.4 GiB (`5.12 GiB/tok`, `2.69×` less)** | **5.00×** *(`8.71×` vs MooseFS!)* |

*(All four bare-metal NVMe runs produced **100% character-for-character identical, valid Python** for both `dijkstra` and `TokenBucket`. On `Qwen3-30B-A3B` on the same RTX 5090, CUDA In-Graph `GeoTier-VRAMCache` hit **`173.71 tok/s` on code edits / `123.69 tok/s` agg** (`4.32×` vs CPU-MoE AR) at 33% VRAM, and our zero-neuron-deletion **`GeoTier-Sub2-Hybrid`** recipe hit **`84.76%` executed HumanEval (`139/164`) / `95.0%` GSM8K** at `7.58 GiB` — `2.11×` faster prefill and `16%` smaller than `UD-IQ1_M`.)*

---

## v5.0 Archive: Live 2.8T `DSpark` Speculative Decoding + Two-Pass `GeoTier-BatchConsensus` (Cloud MooseFS)

This repository now ships **`Kimi-K3.1-Pro-DSpark-Q4_0.gguf` (`1.33 GiB`)** — converted directly from [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) — alongside our native **`src/models/kimi-k31.cpp` `t_layer_inp` DSpark hook** and **Two-Pass Fused `GeoTier-BatchConsensus`** (`runtime/apply_geotier_batch_consensus.py`). Both the 93-layer Kimi backbone **and** the 5-layer DSpark drafter fit inside **29.36 GiB / 32.61 GiB VRAM** on a single RTX 5090 (`~3.25 GiB` still free).

**The MoE Speculative I/O Paradox (Live 2.8T Proof):** On sparse MoEs (`k=16` out of `896` experts/layer), naive un-gated speculative decoding (`--spec-draft-p-min 0.00`) actually *hurts* storage-bound throughput (`0.178 -> 0.097 tok/s`, `0.54×`) because verifying 7 draft tokens triggers a coupon-collector explosion of singleton tail experts (`12.90 -> 16.79 GiB/tok`). Enabling DSpark's learned confidence head (`--spec-draft-p-min 0.55`) together with **Two-Pass Fused `GeoTier-BatchConsensus`** (Pass 1 keeps solo core experts up to `p_solo`; Pass 2 rescues pruned tail experts *already loaded* by another token in the batch for **zero extra bytes**) shatters the paradox:

| Live 2.8T RTX 5090 Config *(Runpod `EUR-IS-2` MooseFS `654 MB/s` direct read, 141 GB cgroup RAM, 28p+32g Python Dijkstra)* | Live Decode `tok/s` | Speedup vs AR | Prefill (28 tok) | RTX 5090 VRAM | Draft Acc | Emit / Step | Unique Exps / Layer / Tok | **Expert GiB / Emitted Tok** | **I/O vs AR** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline AR (`p=1.00`)** | 0.178 | 1.00× | 186.5 s | 27,534 MiB | — | 1.00 | 17.68 | 12.90 GiB | 1.00× |
| **`GeoTier-Nucleus (p=0.85)` AR** | 0.244 | 1.37× | 116.4 s | 27,528 MiB | — | 1.00 | 12.62 | 9.21 GiB | 1.40× |
| **`DSpark-Q4_0 (p_min=0.00)` (un-gated paradox)** | 0.097 | 0.54× | 225.9 s | 29,366 MiB | 31.3% | 2.91 | 23.01 *(worse)* | 16.79 GiB | 0.77× |
| **`DSpark-Q4_0 (p_min=0.55)` (confidence-gated)** | 0.169 | 0.95× | 204.5 s | 29,366 MiB | 81.8% | 2.29 | 13.89 | 10.14 GiB | 1.27× |
| **`DSpark-Q4_0` + `BatchConsensus (0.70 / 0.95)`** | **0.391** | **2.20×** *(4.03× vs naive DSpark)* | 106.8 s | 29,360 MiB | **93.8%** (`15/16`) | 1.88 | **7.10** | **5.18 GiB** | **2.49×** |
| **`DSpark-Q4_0` + `BatchConsensus (0.60 / 0.95)`** | **0.410** | **2.30×** *(4.23× vs naive DSpark)* | **33.0 s** | 29,360 MiB | 69.0% (`20/29`) | **2.67** | **6.18** | **4.51 GiB** | **2.86×** |

*(Greedy `temp=0` outputs from `Baseline AR`, `DSpark p_min=0.00`, and `DSpark p_min=0.55` matched character-for-character, confirming 100% lossless speculative verification at 2.8T scale. On full 164 HumanEval + 100 GSM8K benchmarks on `Qwen3-30B-A3B-PGD-E8G2-AttnQ4K`, `BatchConsensus (0.60/0.95)` cut expert traffic `2.16×` while **beating** baseline AR on HumanEval `76.83%` vs `75.61%` and rescuing `+3.0%` GSM8K over solo Nucleus.)*

---

## Quickstart: Run on a Single RTX 5090 (2 Commands)

### Option A — Build `llama-cpp-e8g2` Locally (CUDA, Metal, or CPU)

```bash
# 1. Build patched llama.cpp with native GGML_TYPE_E8G2 + fused gate+up+GLU CUDA kernel + >8GB mmap fix
chmod +x build_llama_cpp_e8g2.sh
./build_llama_cpp_e8g2.sh --cuda   # use --metal on Apple Silicon, or --cpu on x86_64/ARM64

# 2. Launch a local-only OpenAI-compatible API server on 127.0.0.1:8080 (pass shard 00001; llama.cpp loads all 16 splits automatically)
./llama-cpp-e8g2/build/bin/llama-server \
  -m Kimi-K3.1-Pro-E8G2-00001-of-00016.gguf \
  -ngl 99 \
  -ot '\.ffn_.*_exps\.=CPU' \
  -c 4096 -np 1 \
  -t $(nproc) \
  --host 127.0.0.1 --port 8080
```

> **Quick 30-Second Sanity Check (1.78 GiB — Smaller 7B Demo, Not Kimi):** Want to verify `llama-cpp-e8g2` and our fused `gate+up+GLU` CUDA kernel (**687 tok/s** on the smaller GPU-resident 7B `OLMoE-1B-7B` demo) before downloading 727 GB? Grab **[`LuminaryAnalytics/OLMoE-1B-7B-E8G2-GGUF`](https://huggingface.co/LuminaryAnalytics/OLMoE-1B-7B-E8G2-GGUF)** (1.78 GiB).

### Option B — Fastest Single-5090 Mode (v8.0): `GeoTier-CacheConsensus` + `GeoTier-HotPin` + Zero-Memcpy `GeoTier-2TierCache` + `Hybrid ngram-mod + DSpark`

Download `Kimi-K3.1-Pro-DSpark-Q4_0.gguf` (`1.33 GiB`, included in this repo) and launch with `O_DIRECT` NVMe streaming + Tier-1 VRAM Cache (`1536 MiB` for 32 GB RTX 5090, or `61440 MiB` for 96 GB Blackwell) + Zero-Copy `CUDA_Host` `2 MiB` `crf_admit` Tier-2 RAM (`LLAMA_MOE_RAM_CACHE_MIB`, set to ~75% of free host RAM, e.g. `98304` for 128 GB PC) + `GeoTier-CacheConsensus` (`p_cold=0.45, p_vram=0.98, p_ram=0.75`) + `GeoTier-HotPin` manifest (fits inside **31.5 GiB / 32.6 GiB** RTX 5090 VRAM):

```bash
LLAMA_MOE_CACHE_DIRECT_IO=1 \
LLAMA_MOE_RAM_CACHE_MIB=98304 \
LLAMA_MOE_RAM_CACHE_POLICY=crf_admit \
LLAMA_MOE_RAM_CACHE_BLOCK_KIB=2048 \
LLAMA_MOE_HOTPIN_MANIFEST=./kimi_coding.hotpin \
LLAMA_MOE_NUCLEUS_P=0.45 LLAMA_MOE_P_SHARED=0.95 \
LLAMA_MOE_P_VRAM=0.98 LLAMA_MOE_P_RAM=0.75 LLAMA_MOE_NUCLEUS_MIN_K=1 \
./llama-cpp-e8g2/build/bin/llama-server \
  -m Kimi-K3.1-Pro-E8G2-00001-of-00016.gguf \
  --moe-cache-mib 1536 \
  --spec-type ngram-mod --spec-type draft-dspark \
  --spec-draft-model Kimi-K3.1-Pro-DSpark-Q4_0.gguf \
  --spec-draft-n-max 8 --spec-draft-p-min 0.55 -ngld 99 \
  -ngl 99 -ot '\.ffn_.*_exps\.=CPU' \
  -c 2048 -ctk q8_0 -ctv q8_0 -np 1 -t $(nproc) \
  --host 127.0.0.1 --port 8080
```
*(Set `LLAMA_MOE_RAM_CACHE_MIB` according to your machine's free RAM and `--moe-cache-mib 61440` on 96 GB Blackwell GPUs; omit `--moe-cache-mib` if your model fits 100% in RAM on Apple Silicon Metal. For peak speed on warmed sessions, set `LLAMA_MOE_NUCLEUS_P=0.35`. For strict conservatism, set `LLAMA_MOE_NUCLEUS_P=0.60 LLAMA_MOE_NUCLEUS_MIN_K=4`.)*

### Fitting on 24 GB GPUs (RTX 3090 / 4090) & `-ot` Regex Notes

Two upstream `llama.cpp` `-ot` (`--override-tensor`) behaviors to keep in mind when offloading extra backbone tensors on 24 GB cards (thanks to Steve Heller / StreamingKV for independently verifying Kimi-K3.1-Pro-E8G2 on a single 24 GB RTX 3090 + 2 TB Optane PMem DAX and flagging both):

1. **Combine multiple overrides in one comma-separated `-ot` flag:** Upstream `llama.cpp` deprecates repeated `-ot` flags, and `common_params_to_map()` keeps only the last `-ot` when specified multiple times (in `llama-bench`, separate patterns within a single run with `;` instead of `,`).
2. **Anchor exact tensor names with `^...$`:** `llama-model-loader.cpp` matches `-ot` patterns using `std::regex_search` (substring match). For example, `output.weight=CPU` also matches every `blk.*.attn_output.weight`; use `^output\.weight$=CPU` to match only `lm_head`.

To fit the 93-layer backbone inside **24 GB VRAM** (offloading upper-layer shared experts `blk.38..92` alongside routed experts in a single `-ot` flag):

```bash
-ot '\.ffn_.*_exps\.=CPU,blk\.(3[8-9]|[4-8][0-9]|9[0-2])\.ffn_.*_shexp\.=CPU'
```

### Option C — Turnkey Docker Container (RTX 5090 / RTX 4090 / A100 / H100)

```bash
docker build -t llama-cpp-e8g2 .
docker run --gpus all -p 127.0.0.1:8080:8080 -v /path/to/ggufs:/models llama-cpp-e8g2 \
  -m /models/Kimi-K3.1-Pro-E8G2-00001-of-00016.gguf \
  -ngl 99 -ot '\.ffn_.*_exps\.=CPU' -c 4096 -np 1 -t 16 --host 0.0.0.0 --port 8080
```
*(Binds host port strictly to `127.0.0.1` so the unauthenticated server is not exposed on your network.)*

Any OpenAI-compatible client (Open WebUI, Continue, Cline, Cursor, `openai` Python SDK) can immediately connect to `http://localhost:8080/v1`.

---

## Included Open-Source Artifacts (`runtime/`)

Everything needed to reproduce the weights from `moonshotai/Kimi-K3.1-Pro` or compile `llama-cpp-e8g2` from scratch is included:
- `Kimi-K3.1-Pro-DSpark-Q4_0.gguf`: Ready-to-run `1.33 GiB` 5-layer DSpark speculative drafter quantized from `Inferact/Kimi-K3.1-Pro-DSpark` (`block_size=7`, Markov rank 512, confidence head).
- `runtime/apply_e8g2_core_cpu.py`, `runtime/apply_e8g2_gpu.py`, `runtime/apply_e8g2_gguf_py.py`: Idempotent patchers adding native `GGML_TYPE_E8G2`, `PGD-E8G2`, automatic MoE `Q4_K` attention protection (`n_expert >= 8`), ARM NEON `SDOT`, x86\_64 AVX2, Apple Metal, fused `gate+up+GLU` CUDA (`sm_120`), `gguf-py`, and the Linux `> 8 GiB` `MAP_POPULATE` guard to upstream `llama.cpp`.
- `runtime/apply_geotier_nucleus.py`, `runtime/apply_geotier_batch_consensus.py`, `runtime/apply_geotier_prefetch_telemetry.py`: Native `GeoTier-Nucleus` dynamic top-$p$ routing, Two-Pass Fused `GeoTier-BatchConsensus` cross-token expert coalescing, `src/models/kimi-k31.cpp` `t_layer_inp` DSpark hook, `conversion/qwen.py` `DSparkModel` proxy fix, and unique-expert I/O telemetry (`LLAMA_MOE_NUCLEUS_STATS=1`).
- `runtime/llama_cpp_e8g2.patch`: Full unified git diff of tracked `llama.cpp` files.
- `runtime/ggml-e8g2-cb.h` & `runtime/e8g2_cb.h`: The single universal 4 KB FP16 (+ 2 KB int8) E8G2 codebook.
- `runtime/e8g2_pack_cuda.cu`: 90-line fused CUDA `MXFP4 → E8G2` transcoder (`0.37 s/layer`, 100.0000% exact FP32 parity).
- `runtime/stream_pack_kimi_k31_e8g2.py`: Zero-disk-bloat streaming shard packer (`< 20 GB` scratch per worker).

---

## Paper, Archive & Citation

- **Open-Source GitHub Repo (Code, Kernels & Patchers):** [github.com/Luminary-Analytics/GeoTier-E8G2](https://github.com/Luminary-Analytics/GeoTier-E8G2)
- **Paper (Zenodo Concept DOI):** [10.5281/zenodo.25259531](https://doi.org/10.5281/zenodo.25259531)
- **552B Companion Release:** [`LuminaryAnalytics/DeepSeek-V4.1-Flash-1214-E8G2`](https://huggingface.co/LuminaryAnalytics/DeepSeek-V4.1-Flash-1214-E8G2)
- **Community Call:** If you have a bare-metal PCIe Gen5 NVMe or 512+ GB DDR5 workstation and run full MMLU / GPQA / LiveCodeBench / SWE-bench evaluations or want to collaborate on upstream `ggml-org/llama.cpp` + `Kimi-K3.1-Pro-DSpark` integration, please open a Discussion on this repo or reach out!

```bibtex
@article{bellantoni2026e8g2,
  title   = {E8G2: Universal 4 KB Codebook 2-Bit Compression from 7B to 2.8T Frontier MoEs on a Single RTX 5090},
  author  = {Bellantoni, Richard},
  year    = {2026},
  doi     = {10.5281/zenodo.25259531},
  url     = {https://doi.org/10.5281/zenodo.25259531}
}
```
