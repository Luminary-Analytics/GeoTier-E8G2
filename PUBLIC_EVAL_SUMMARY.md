# GeoField & GeoTier Public Evaluation Summary (`v15-Convex` 100% Polyglot + `v14` 90% AIME + `GeoField × Kimi-336E v1` + `v13` Matryoshka-E8)

**Date:** December 23, 2026  
**Latest Releases:** `GeoTier v13.0 Matryoshka-E8` (`0.0e+00` bit-exact `34 B` RAM CliffsNotes + `32 B` SSD Delta, `3.13×–3.21×` Metal speed, `1.61×` exact self-spec) + `GeoField v1.10.0` (`v15-Convex` `16/16 = 100%` Polyglot-16, `80.81%` GPQA; `v15` `86.25%` 2T LCB-v6) + `GeoField × Kimi-K3.1-Pro-336E v1` (`v1.9.0`, `93.75%` Polyglot-16) + `GeoField v14` (`90.0%` AIME 24&25, `81.68%` Macro Record)  
**Published Repositories:**
- **NEW (`v1.10.0`) `GeoField-v15` & `v15-Convex` Adapters (`16/16 = 100.0%` PERFECT Polyglot-16 in `4.00` avg turns, `80.81%` GPQA-Diamond, `86.25%` 2-Turn LCB-v6 / `Hard 50%`, `90.5 MB` `--lora-scaled` GGUF over `v14`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v15-Adapters
- **NEW (`v1.9.0`) `GeoField-Kimi-v1` `249 MiB` `llama-server --lora` GGUF (`15/16 = 93.75%` Polyglot-16, `+12.50 pp` vs `2.8T`-Origin Baseline, `8/8` Python, `4/4` Rust, `3/4` JS):** https://huggingface.co/LuminaryAnalytics/GeoField-Kimi-K3.1-Pro-336E-GeoField-v1-LoRA
- **v14 GGUF Models (`81.68%` All-Time Tier-1 Macro Record, `90.00%` AIME 24 & 25 Record, `93.75%` Polyglot-16, `243.1 tok/s`, Vision + MTP):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v14-GGUF
- **v14 LoRA Adapters (`190` targets incl. `30` GatedDeltaNet `ssm_out`, `22.6M` params):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v14-Adapters
- **v13 GGUF Models (`80.87%` Tier-1 Macro, `80.00% / 85.00%` LCB-v6):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v13-GGUF
- **v12 GGUF Models (`81.31%` Peak GPQA-Diamond):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v12-GGUF
- **v11 GGUF Models (`81.25%` Peak Single-Shot LiveCodeBench-v6 / `Hard 50.0%`):** https://huggingface.co/LuminaryAnalytics/GeoField-Qwen4-35B-A3B-v11-GGUF
- **GitHub Source, Self-Improvement Flywheel, `llama.cpp` Patch, Frozen-`E8RM13` Engine & Benchmarks (`v1.10.0`):** https://github.com/LA-Rich/GeoField

---

## Executive Positioning

**GeoField v14** is the first **single 24 GB consumer-GPU model (`Q4_K_M`, `3B` active parameters/token, zero harness on Pass@1)** in the GeoField line to hit **`90.00%` on BOTH AIME 2024 and AIME 2025 (`54/60`)**, **`81.68%` Tier-1 Macro Avg (`83.76%` with 2-Turn LCB)**, and **`93.75% (15/16)` on Held-Out Polyglot-16** (Python `7/8`, JS/Node `4/4`, Rust `4/4`, `0` distractors, `87.5%` parallel reads) — while delivering **`243.1 tok/s` (`253.5` peak)** and **`99.0%` GSM8K** across both `Q4_K_M` and `Q2_K`:

| Official Tier-1 Benchmark (`16K` Thinking, `temp=0.0`) | **`GeoField-v15-Convex`** *(`:0.5` over `v14`, 3B)* | **`GeoField-v14 Q4_K_M`** *(Math/Macro Record, 3B)* | `GeoField-v15` *(`:1.0` LCB Peak)* | `GeoField-v13 Q4_K_M` | DeepSeek-R1 `671B` *(Cluster)* | `o3-mini (high)` / `o1` *(Cloud API)* |
|---|---:|---:|---:|---:|---:|---:|
| **AIME 2024 + 2025 Combined (60)** | `51/60 (85.00%)` | **`54/60 (90.00%)`** *(**27/30 BOTH — RECORD!**)* | `45/60 (75.00%)` | `50/60 (83.33%)` | `~74.9%` (`79.8%` / `70.0%`) | `87.3%` (`24` only) |
| **GPQA-Diamond (198 PhD Science)** | **`160/198 (80.81%)`** *(`+2.02 pp`!)* | `156/198 (78.79%)` | `157/198 (79.29%)` | `157/198 (79.29%)` | `71.5%` | `79.7%` (`o3-mini`) / `75.7%` (`o1`) |
| **LiveCodeBench-v6 (80) Pass@1 / 2-Turn** | `73.75% / 81.25%` | `76.25% / 82.50%` | **`77.50% / 86.25%`** *(**Hard `50.0%`!**)* | `80.00% / 85.00%` | `~65.9%` | `~74%` (`o3-mini high`) |
| **Tier-1 Macro Avg (`AIME-60` + `GPQA` + `LCB-P1`)** | `79.85%` | **`81.68%`** *(**ALL-TIME RECORD!**)* | `77.26%` | `80.87%` | `~70.8%` | — |
| **Tier-1 Macro Avg (with 2-Turn LCB)** | `82.35%` | **`83.76%`** *(**ALL-TIME RECORD!**)* | `80.18%` | `82.54%` | — | — |
| **Held-Out Polyglot-16 (Python + JS + Rust)** | **`16/16 (100.0% PERFECT!)`** *(`Py 8/8, JS 4/4, RS 4/4, 4.00 turns in 49.6s`!)* | `15/16 (93.75%)` *(`JS 4/4, RS 4/4, Py 7/8`)* | `14/16 (87.50%)` | `11/16 (68.75%)` | — | — |

---

## Consumer Hardware Speed, Live 1M-Token Context, Real Lumi Agent & GEAR Memory

| Capability | Verified Real-World Result | Hardware Requirement |
|---|---|---|
| **Fast Non-Thinking `v14 Q4_K_M` + Vision + MTP (`32.5 GiB`)** | **`243.1 tok/s`** (`253.5` peak!) · **`3/3 (100%)` Vision @ `226–271 tok/s`** · **`GSM8K 99.0%` RECORD!** · **`HumanEval 93.29%`** · **`HardAlgo 62.50%`** | Single **24 GB GPU** (RTX 4090 / 5090) |
| **RTX 4090 `GeoTier v13` `v14-E8RM13` / `v15-Convex` (`1.69 bpw` + MTP)** | **`280.64 tok/s` peak / `238.49` agg** (`v14`) · **`239.81` pk / `196.66` agg** (`v15-Convex`, `100%` Polyglot-16) · **`3.15×`** faster than CPU-PLE (`75.8 tok/s`) | Single **24 GB GPU** (`13.1 GB` VRAM @ 32K ctx — fits **16 GB GPUs**!) |
| **Real Multi-Turn `Lumi` Agent (`lumi run`, `v15-Convex` on RTX 4090)** | **`3/3 (100%)` `changed_verified` + `pytest PASS`** (`4-bug LRU` `41.6 s`, `TokenBucket` `36.0 s`, `3-file refactor` `19.0 s`; `20` tool calls, `0` errors, `\$0.00`) · **`740–780 tok/s`** 3K prefill · **`180–228 tok/s`** tool/edit decode (`228.1` pk, `88%` MTP acc) | Single **RTX 4090** (`13.1 GB` VRAM used / `11.0 GB` free) |
| **Native `1M`-Token Context (`-c 1048576 -ctk q4_0`, `v15-Convex E8RM13`)** | **Full `1,048,576` native KV (0 tokens dropped)** in **`22.67 / 23.99 GiB` VRAM** · **`4/4 (100%)` exact retrieval up to `377,824` real tokens** (`23.6K`: `847 pp / 140.7 tg`, `94.5K`: `914 pp / 128.4 tg`, `188.9K`: `918 pp / 109.0 tg`, `377.8K`: `908 pp / 97.5 tg`; Stock `Q4_K_M` **OOMs at `128K+`**!) | Single **24 GB GPU** (RTX 4090) |
| **`GeoField v7` 1M-Token `O(1)` KV (`Q4_K_M` + Vision + MTP All-in-One)** | **`1,048,576`-token context** in **`21.69–21.76 GB` flat VRAM** (`227.4 tok/s` @ 1M) · **`74/80 (92.5%)`** non-rep WikiText-2 RULER-MK16 (`16K–256K`) @ **`230.6–257.8 tok/s`** (Stock OOMs at `128K+`) | Single **24 GB GPU** |
| **16 GB GPU `v14 Q2_K` (`Dense-Backbone Q8_0` + MTP, `24.6 GiB`)** | **`184.9 tok/s`** (`186.2` peak) · **`3/3 (100%)` Vision @ `166–266 tok/s`** · **`GSM8K 99.0%` RECORD!** · **`HumanEval 88.41%`** · **`LCB-v6 56.25%`** | Single **16 GB GPU** (RTX 4060 Ti / 4080 / 5080) |
| **GEAR-Hardened Continual Memory (`--geofield-memory`)** | **`64/64 (100.0%)`** 4-round `128`-fact + `16`-reversal in **`10.44 KB`** (`248.4 tok/s`) · **`32/32 (100.0%)`** adversarial retention (`25% → 100%`) · `0` false triggers | Included (`10–40 KB` JSON) |

---

## Master All-Models vs. Stock Comparison (`bpw`, `Disk/VRAM`, `tok/s`, `Quality`)

Across all five MoE families (`6.9B → 2.8T`), comparing our published `GeoField`, `E8G2`, `E8RM13`, and `v13 Matryoshka-E8` releases directly against stock baselines (full technical details in [MATRYOSHKA_E8.md](MATRYOSHKA_E8.md) and [paper/geotier_e8g2_paper.pdf](paper/geotier_e8g2_paper.pdf)):

| Model Family & Variant | Format / `bpw` | Disk / Active VRAM | Live Speed (`tok/s` & Hardware) | Verified Quality Benchmarks | vs. Stock Baseline |
|---|---:|---:|---|---|---|
| `OLMoE-1B-7B` Stock `Q4_K_M` / `IQ2_XXS` | `4.50` / `2.06` | `3.92` / `1.75 GiB` | `158.5` (5090) / `173.2` (M3 NEON) | `10.95` / `16.62` WT2 PPL | Baseline |
| **`OLMoE-1B-7B PGD-E8G2`** | **`2.0625 bpw`** | **`1.78 GiB`** | **`684.6 tok/s`** (5090) / **`272.2`** (M3 Metal) / **`182.1`** (NEON) | **`16.56` PPL**, Code PASS | Beats `IQ2_XXS` PPL + **`4.3×` CUDA speed** |
| **`OLMoE-1B-7B Matryoshka-E8` (`Cliffs`)** | **`1.0625` RAM + `1.00` SSD** | **`1.06 GiB` (`-40.4%`)** | **`292.7 tok/s`** (`2,254` pp, M3 Metal) / **`206.1`** (NEON) | **`0.0e+00` bit-exact** (`Cliffs+Delta`) | **`-40.4%` RAM**, **`+13.1%` pp / `+7.5%` tg** vs `E8G2` |
| `Qwen3-30B-A3B` Stock `Q4_K_M` / `IQ2_XXS` | `4.50` / `2.00` | `16.50` / `7.04 GiB` | `64.8` / `61.4` (5090) | `89.6%` / `83.5%` HE; `98%` / `91%` GSM | `IQ2_XXS` / `IQ1_M` fail Python |
| **`Qwen3-30B Smooth-E8G2` / `Sub2-Hyb`** | **`2.06` / `1.90`** | **`7.92` / `7.58 GiB`** | **`123.7–173.7 tok/s`** (5090) | **`83.5%–84.8%` HE; `95%–97%` GSM** | `+6 pp` GSM vs `IQ2_XXS`, **`2.7×` faster**, bug-free |
| **`Qwen3-30B E8RM13` / `Carve 80E`** | **`1.69` / `1.05 eff.`** | **`6.72` / `4.51 GiB`** | **`97–102 tok/s`** (`1,514` pp, M3) | **`73.8%` HE (`0.00%` drop)**, `92%` GSM | **`3.7×` smaller** than `Q4_K_M`, fits 8–16 GB laptops |
| `Qwen4-35B-A3B` Stock `Q4_K_M` | `≈ 4.50 bpw` | `20.4 GB` VRAM (`32.5 GiB` disk) | `259.6 tok/s` (4090, short ctx) | `90%` GSM, `50%` HardAlgo, `62.5%` LCB-NT | **OOM-crashes at `128K+` / `1M` context** |
| **`GeoField-Qwen4-v14 Q4_K_M` + `v7` 1M** | `4.50` + Q8 spine | `21.76 GB` VRAM (**1M ctx!**) | **`243.1 tok/s`** (`253.5` pk, 4090; **`230.6–257.8`** @ 16K–256K) | **`90.0%` AIME 24&25, `99%` GSM, `81.68%` Macro, `92.5%` RULER-MK16** | **`+9 pp` GSM, `+12.5 pp` HardAlgo, 1M ctx (`OOM → 92.5%`)** |
| **`GeoField-Qwen4-v14 E8G2` / `E8RM13`** | **`2.06` / `1.69`** | **`11.56` / `10.01 GB`** active | **`280.6` pk / `238.5` agg** (4090) · **`147–171`** (M3 Metal) | **`10/10` Math, `8/8` Code, `3/3` Tools, Vision** | **`2.0×` smaller VRAM** (fits 12–16 GB GPUs), **`3.15×`** all-in-VRAM speedup |
| **`GeoField-Qwen4-v15-Convex` (`:0.5`)** | **`1.69` + `90.5 MB` LoRA** | **`13.1 GB`** @ 32K / **`22.67 GiB`** @ **1M native** | **`239.8` pk** (4090) · **`180–228`** real Lumi (`3/3` in `19–42 s`) · **`908 pp / 97.5 tg`** @ `378K` real tok | **`16/16 (100%!)` Polyglot-16, `80.81%` GPQA, `4/4 (100%)` 1M-slot NIAH (`24K–378K`)** | **First 100% Polyglot-16** (3B active) + **native 1M KV on 1× 4090** |
| **`GeoField-Qwen4 Matryoshka-E8`** | **`1.06` RAM + `1.00` Delta** | **`~6.5 GB` VRAM** | `1.77×` Cliffs / `93.4%` spec acc | **`0.0e+00` bit-exact vs `E8G2`** | **`3.1×` smaller VRAM** than `Q4_K_M`, fits **8 GB laptop GPUs** |
| `DeepSeek-V4.1-Flash` Stock `BF16` / `IQ1_M` | `16.0` / `1.75` | `1.5 TB` / `103 GB` Engram | Multi-GPU / WaveCut `3.067` PPL | `3.067` WT2 PPL (WaveCut) | Cluster required (`BF16`) |
| **`DeepSeek-V4.1 E8G2` + SSD Engram** | **`2.00 bpw`** | **`145.6 GB` + `50.7 GB` SSD** | **`26.7 tok/s`** RAM / **`9.9–21.2`** NVMe | **`2.9279` WT2 PPL**, `3/3` Code PASS | **`10.3×` smaller**, beats `3.067` PPL at `0.5×` Engram |
| **`DeepSeek-V4.1 Matryoshka-E8`** | **`1.06` RAM + `1.00` SSD** | **`~78 GB` RAM + `68 GB` SSD** | `3.4×–5.5×` less SSD traffic | **`0.0e+00` bit-exact, 100% experts** | **`19.2×` smaller RAM**, fits 96–128 GB Mac/PC, 0 carved |
| `Kimi-K3.1-Pro` Stock `BF16` / `MXFP4` | `16.0` / `4.25` | `5,450` / `1,560 GB` | `8×` H100 cluster required | Frontier 2.8T baseline | Impossible on 1 workstation |
| **`Kimi Full E8G2` / `E8RM13` (896E)** | **`2.06` / `1.69`** | **`727.3` / `599.7 GB`** | **`14.5–19.7`** (96G) / **`9.8`** (32G) | Clean Python + Algebra (100% 896E) | **`7.5×–9.1×` smaller**, runs on 1 GPU |
| **`Kimi-560E-v2`** (Lossless Knee) | **`1.09 eff. bpw`** | **`383.4 GB`** | **`29.55` pk** (96G) / **`16.89` pk** (32G) | `95.2%` cov, `97.7%` XTML, `7/7` Alg | **`14.6×` smaller** than BF16 |
| **`GeoField-Kimi-v1 336E-v2`** (`+249 MiB`) | **`0.68 eff. bpw`** | **`239.5 GB` (`0` SSD Mac!)** | **`33.0` pk** (96G) · **`19.0` pk** (32G 5090) · **`16.5` agg / `24.1` pk** (M3 Ultra) · **`0.43–0.64`** (24G 4090 + 64G RAM) | **`15/16 (93.75%)` Polyglot-16**, `8/8` Py, `4/4` Rs, `2/2` Lumi tools | **`23.4×` smaller**, **`+12.5 pp`** vs base 336E, **`+57%`** M3 Ultra tuned |
| **`Kimi All-896E Matryoshka-E8`** | **`1.06` RAM + `1.00` SSD** | **`409.6 GB` RAM + `340 GB` SSD** | **`31.3` Cliffs / `15.7` Exact MoE** (M3) | **`0.0e+00` bit-exact, `896/896` rooms!** | **`13.3×` smaller RAM**, **`3.21×` draft / `1.61×` exact** vs `E8G2` |
