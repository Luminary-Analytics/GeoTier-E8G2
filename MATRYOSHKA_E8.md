# Matryoshka-E8 (`GeoTier v13`): CliffsNotes + Speed-Reading for 100%-Exact Zero-Carving Frontier MoEs

**Author:** Richard Bellantoni (Luminary Analytics)  
**Date:** December 23, 2026  
**Paper:** [paper/geotier_e8g2_paper.pdf](paper/geotier_e8g2_paper.pdf) (`v13.0`, 32 pp.)  
**Verified Probes & Native Kernels:** [probe_cliffsnotes_speedread.py](torus_compress/probe_cliffsnotes_speedread.py) · [probe_matryoshka_and_peripheral_v2.py](torus_compress/probe_matryoshka_and_peripheral_v2.py) · [probe_matryoshka_heal_lora.py](torus_compress/probe_matryoshka_heal_lora.py) · [bench_matryoshka_e8_metal.mm](torus_compress/ggml_e8g2/bench_matryoshka_e8_metal.mm) · [split_e8g2_matryoshka.py](torus_compress/ggml_e8g2/split_e8g2_matryoshka.py) · [apply_matryoshka_e8.py](torus_compress/ggml_e8g2/apply_matryoshka_e8.py)

---

## 1. Plain-English Mental Model ("CliffsNotes + Human Speed-Reading")

To run a 2.8-trillion-parameter MoE (`Kimi-K3.1-Pro`, 896 experts/layer) on a single workstation without losing a single decimal place of precision, we face two bottlenecks:
1. **The Memory Wall:** Deleting 560 of 896 rooms (`DomainCarve 336E`) shrinks the library to `239 GB` so it fits in 256 GB RAM, but leaves blind spots whenever a prompt wanders into an uncarved subject. Keeping all 896 rooms on NVMe SSD causes slow SSD traffic on every token.
2. **The Lookahead Wall:** Reading one token and peeking only one layer ahead gives the SSD just `2–4 ms` of warning — far too short to fetch hundreds of megabytes of cold experts.

**Matryoshka-E8 (`GeoTier v13`)** solves both problems simultaneously using two everyday ideas:
- **CliffsNotes in RAM + Detail Deltas on SSD (`0` extra bytes, `0` re-quantization):** Because our universal 4 KB `E8G2` codebook stores strictly **non-negative** magnitudes, every 66-byte `E8G2` block (256 weights) splits **bit-exact** right down the middle:
  - **Plane 0 — RAM CliffsNotes (`block_e8m_cliffs`, `34 B` = `1.0625 bpw`):** 2-byte FP16 unshrunk RMS scale `d` + 32-byte RHT-256 sign bits `sgn[32]`. Fits **every** expert's CliffsNotes in RAM (`~51.5%` of `E8G2` size, zero deleted rooms!).
  - **Plane 1 — SSD Detail Delta (`block_e8m_delta`, `32 B` = `1.0000 bpw`):** 32-byte 8D codebook indices `idx[32]` (`-51.5%` smaller SSD/PCIe read, naturally 32-byte aligned!).
  - **Zero-Copy Register Recombination:** Reading Plane 0 from RAM and Plane 1 from SSD directly inside GPU registers reconstructs the exact monolithic `E8G2` tensor with **`0.0e+00` maximum absolute error** — zero merge `memcpy`, zero extra disk bytes!
- **Human Speed-Reading (Self-Speculative Prefetch + Adaptive Word Chunking):** Instead of waiting on the SSD one token at a time, the RAM-resident CliffsNotes model **speed-reads 7–8 tokens ahead at `3.13×–3.21×` faster Metal GPU speed** (`0%` SSD!). Because it runs the real layer routers while speed-reading, it hands us **`74.2%–87.1%` of the exact cold rooms needed across ALL layers for free** (`100–250 ms` ahead of time), while **Adaptive Word Chunking** dynamically cuts each chunk before unique cold rooms exceed our VRAM desk budget (`-43%` to `-45%` peak VRAM!). One batched Zero-Copy Full-Split verification pass then checks all drafted tokens at **`100.000%` mathematical parity** with the full model.

---

## 2. Canonical Wire Format (Why 2-Plane Wins Over 3-Plane SoA)

Every 256-weight `GGML_TYPE_E8G2` block (`66 B`: `half d` + `uint16_t qs[32]`, where `qs[g] = (sgn[g] << 8) | idx[g]`) splits losslessly with zero re-quantization:

```c
// Plane 0: Resident in RAM / VRAM (34 B / 256 weights = 1.0625 bpw)
typedef struct {
    ggml_half d;       // 2 B: exact unshrunk E8G2 RMS scale (multiplied by cb_rms=1.022994 in CliffsNotes mode)
    uint8_t   sgn[32]; // 32 B: RHT-256 sign bitmasks (1 bit/weight)
} block_e8m_cliffs;

// Plane 1: Tiered on NVMe SSD / Host RAM (32 B / 256 weights = 1.0000 bpw, 32-byte aligned!)
typedef struct {
    uint8_t   idx[32]; // 32 B: universal 4 KB 8D codebook magnitude indices (0..255)
} block_e8m_delta;
```

- **CliffsNotes Fast Decode:** Multiply `d` by the constant codebook RMS `cb_rms = 1.02299402` (`mean(||cb[i]||_2 / sqrt(8))` across the 256 universal 8D entries), apply branchless sign-XOR (`±d_cliffs`), and execute the in-register 8-stage `RHT-256` butterfly. **Zero codebook LUT reads, zero per-weight multiplies** — matches exact 1-bit unshrunk RHT-256 at **`0.999787` cosine similarity**.
- **Exact Full-Book Verify Decode:** Load `d` + `sgn[g]` from `block_e8m_cliffs` and `idx[g]` from `block_e8m_delta` directly into GPU registers, fetch `cb[idx[g]]` from 4 KB threadgroup/shared SRAM, apply `sgn[g]`, scale by `d`, and run `RHT-256`. Verified **`0.0e+00` max error** vs monolithic `E8G2`.
- **Why 2-Plane (`34 B + 32 B`) over 3-Plane SoA (`2 B + 32 B + 32 B`):** Live DRAM-busted M3 Ultra Metal benchmarks proved 2-Plane is within `2.5%` of SoA on 2.8T Kimi CliffsNotes (`3.13×` vs `3.21×`), **`1.92×` faster than SoA on smaller `Qwen4` experts** (`1.77×` vs `0.92×`, avoiding 3-buffer dispatch overhead), **faster than SoA on Kimi Full-Split Verify** (`71.36 ms` vs `74.90 ms`), and needs only **2 tensors per expert instead of 3**.

---

## 3. Verified Quality, Lookahead & Adaptive Chunking Results (`GeoField-Qwen4-35B-A3B-v14`, 40L × 256E)

All probes ran locally (`$0`) on Apple M3 Ultra (`mlx 0.33.0`) on `GeoField-Qwen4-35B-A3B-v14` (`96/256 = 37.5%` Hot / `160` Cold experts) across balanced held-out **Code + Math + Prose (`716` tokens, ref PPL `2.78`)**.

### A. Full 40-Layer CliffsNotes Precision & Escalation Ladder

| Mode (`96/256` Hot + `160` Cold) | Cold RAM bpw | SSD Escalation | KLD ↓ | Exact Top-1 ↑ | PPL ↓ | Code / Math / Prose Top-1 |
|---|---:|---:|---:|---:|---:|---|
| Full Reference (`Q4`) | `4.50` | `100%` | `0.0000` | `100.00%` | `2.78` | `100.0% / 100.0% / 100.0%` |
| Static `Carved-37.5%` (Delete 160 Cold) | `0.00` | `0.0%` | `0.4481` | `83.85%` | `3.76` | `93.3% / 84.0% / 59.6%` |
| `Matryoshka RM(1,3)` Sign (`0.69 bpw`) | `0.69` | `0.0%` | `0.2324` | `85.11%` | `2.96` | `94.7% / 86.2% / 64.0%` |
| **`Matryoshka 1-Bit Unshrunk` (`0%` SSD)** | **`1.06`** | **`0.0%`** | **`0.1206` (`3.7×`↓)** | **`88.90%`** | **`2.79` (`99%`!)** | **`97.7% / 88.3% / 71.9%`** |
| `+ 3.0% Room Esc` (load Delta if router `w >= 0.20`) | `1.06` | `3.0%` slots | `0.0982` | `91.85%` | `2.78` | `99.3% / 91.0% / 78.1%` |
| `+ Margin Gate` ($\Delta_{\text{top1-top2}} < 1.5$) | `1.06` | `26.3%` tok | `0.0389` | **`99.58%`** | `≈ 2.78` | `76/79 (96.2%)` errors caught |
| **`+ Margin Gate` ($\Delta_{\text{top1-top2}} < 2.0$)** | **`1.06`** | **`33.7%` tok** | **`0.0244`** | **`100.00%`!** | **`2.78`** | **`79/79 (100.0%)` errors caught!** |

### B. Speed-Reading Lookahead & Adaptive Word Chunking
- **Free-Form Prose vs. Code Vertical Lookahead (`L → L+k`, zero training):** Answering community questions on prose, **free-form prose is `+7` to `+9 pp` MORE predictable than code** across all lookahead depths (`L+1`: Prose `64.5%` vs Code `56.6%`; `L+2`: `58.9%` vs `50.2%`; `L+4`: `53.0%` vs `44.4%`; `L+8`: `38.9%` vs `33.3%`).
- **Early-Layer Peripheral MLP (`h_3`, 15,360-token balanced trace):** Predicts `31.9%` (`1.0×`), `41.7%` (`1.5×`), and `49.7%` (`2.0×`) of cold rooms across all 36 deep layers (`L4..L39`) at `t = 0`.
- **Breakthrough — CliffsNotes Self-Speculative Prefetch (`0` extra weights, `0` training):**
  - Across **8 live autoregressive executable Code & Math tasks (`668` generated tokens)**, `0%`-SSD CliffsNotes achieves **`93.41%` draft acceptance** (`100%` on `binary_search` and `valid_brackets`, `98%` on `toposort`) and **`6.75` accepted tokens per single batched Full-Book verify pass**.
  - Executing all 40 real layer routers while drafting in RAM predicts **`74.18%` (`1.0×`, `76.34%` precision) and `87.10%` (`1.5×`) of Full-Book's exact cold rooms across ALL 40 layers** (`L0–9: 84.8%`, `L10–19: 75.8%`, `L20–29: 68.9%`, `L30–39: 67.2%`) — opening a **`100–250 ms` prefetch window** for the `-51.5%` smaller `32 B` SSD Deltas!
- **Adaptive Word Chunking (VRAM Desk Budget Cap `B`):**
  - `B = 12` unique cold rooms: averages **`8.3` tok/chunk** (`1.61×` I/O savings vs `1.59×` for Fixed `n=8`) while cutting peak cold rooms from `21.2 → 12.0` (**`-43.4%` peak VRAM**, zero cache thrash!).
  - `B = 24` unique cold rooms: averages **`21.1` tok/chunk** (`2.08×` savings) while cutting peak cold rooms from `43.3 → 23.9` (**`-44.8%` peak VRAM**).
  - Combined with `32 B` Detail Deltas (`-51.5%` per room), total SSD bytes per token drop **`3.4×–5.5×`** at **`100.000%` bit-exact precision**.

---

## 4. Live DRAM-Busted Apple M3 Ultra Metal GPU & ARM64 NEON Kernel Benchmarks

Measured live via [bench_matryoshka_e8_metal.mm](torus_compress/ggml_e8g2/bench_matryoshka_e8_metal.mm) with **`6×` rotating buffers (`272 MB` > M3 Ultra SLC)** on exact 92-layer 2.8T `Kimi-K3.1-Pro` full-16 MoE shapes (`16×3072×3584` Gate/Up, `16×3584×3072` Down) and `Qwen4-35B-A3B` (`8×512×2048`):

| 92-Layer 2.8T Kimi Full-16 MoE Kernel (M3 Ultra) | Bytes / 256w | Gate/Up (`N=1`) | 92L Time / tok | MoE tok/s | Parity vs. `E8G2` |
|---|---:|---:|---:|---:|---|
| Standard Monolithic `E8G2` (`N=1`) | `66 B` (`2.06 bpw`) | `0.425 ms` | `102.51 ms` | `9.75` (`1.00×`) | Reference |
| **Matryoshka 2-Plane CliffsNotes (`N=1`, `0%` SSD)** | **`34 B` (`1.06 bpw`)** | **`0.118 ms` (`3.59×`)** | **`32.76 ms`** | **`30.52` (`3.13×`!)** | CliffsNotes draft |
| **Matryoshka SoA-32B CliffsNotes (`N=1`, `0%` SSD)** | **`2+32 B` (`1.06 bpw`)** | **`0.116 ms` (`3.67×`, `202 GB/s`)** | **`31.95 ms`** | **`31.30` (`3.21×`!)** | CliffsNotes draft |
| **Matryoshka Zero-Copy Full-Split (`N=1`)** | `34+32 B` | **`0.259 ms` (`1.64×`)** | **`71.36 ms`** | **`14.01` (`1.44×`!)** | **`0.0e+00` BIT-EXACT** |
| Matryoshka Zero-Copy Full-Split (`N=8` Verify) | `34+32 B` | `0.742 ms` (`N=8`) | `25.20 ms/tok` amort. | `39.68` verify | **`0.0e+00` BIT-EXACT** |
| **Matryoshka Self-Spec (`7×` Cliffs + `1×` `N=8` @ `6.75` acc)** | **`34 B` RAM / `32 B` SSD** | — | **`63.52 ms`** | **`15.74` (`1.61×`!)** | **`100.000%` BIT-EXACT** |
| ARM64 NEON CPU 1-Thread (1 Kimi expert `3072×3584`) | `34 B` vs `66 B` | `0.77` vs `1.53 ms` | — | **`1.98×` FASTER** | Zero codebook LUT |

---

## 5. Honest Negative Results (What Did NOT Work)

1. **Low-Rank SVD / ASVD CliffsNotes (`r = 16..64`):** Expert matrices are near-full-rank isotropic Gaussians (`86.7%` cross-expert orthogonal variance). Raw SVD scored only `0.0567–0.2272` output cosine (`ASVD` `0.2195–0.3333`) — crushed by `1.06 bpw` 1-Bit RHT (`0.5504`).
2. **Ultra-Compressed `RM(1,4)` (`0.375 bpw`) CliffsNotes:** Output cosine collapsed to `0.1566` — too noisy for reliable routing or drafting.
3. **Dense-Spine `StopGrad` Heal-LoRA over 160 Orthogonal 1-Bit Rooms (`probe_matryoshka_heal_lora.py`):** While Carve-and-Heal works brilliantly on `GeoField-Kimi-v1` (where experts are full `1.69 bpw` `E8RM13`), training a dense-spine LoRA to compensate for 160 *isotropic 1-bit* experts overfit the training slice and degraded unseen held-out prose (`KLD 0.2672 → 0.3960`, Prose Top-1 `65.8% → 49.3%`, Prefetch `74.1% → 66.7%`). **Key lesson:** Never fine-tune away 1-bit isotropic noise — keep CliffsNotes **zero-training** and recover `100.000%` bit-exact precision via zero-copy `32 B` Delta verification!

---

## 6. All-Model Zero-Carving Memory Map & Master Comparison vs. Stock Baselines

### Zero-Carving Footprint Unlock (Matryoshka-E8 vs. Standard `E8G2`)

| Frontier Model | Stock BF16 / MXFP4 | Standard `E8G2` (Monolithic) | **Matryoshka-E8 (RAM Cliffs + SSD Delta)** | Hardware Unlocked (Zero Deleted Rooms!) |
|---|---:|---:|---:|---|
| **`GeoField-Qwen4-35B-A3B-v14` / `v15-Convex`** | `111 GB` BF16 / `20.4 GB` Q4 | `11.56 GB` VRAM (+11.5 GB PLE) | **`~6.5 GB` VRAM + `5.0 GB` RAM** | **8 GB laptop GPUs** (RTX 4060 / 3070) |
| **`DeepSeek-V4.1-Flash` (`552B`, 384/384E)** | `1.5 TB` BF16 | `145.6 GB` + `50.7 GB` SSD Engram | **`~78 GB` RAM + `68 GB` SSD** | **96–128 GB Mac Studio / PC** (100% experts!) |
| **`Kimi-K3.1-Pro` (`2.8T`, ALL 896/896E)** | `5,450 GB` BF16 / `1,560 GB` MXFP4 | `727.3 GB` (or `239 GB` carved 336E) | **`409.6 GB` RAM + `340.3 GB` SSD** | **512 GB Mac Studio** (ALL 896/896 rooms!) or **~500–560E in 256 GB RAM** |

### Master All-Models vs. Stock Comparison (`bpw`, `Disk/VRAM`, `tok/s`, `Quality`)

| Model Family & Variant | Format / `bpw` | Disk / Active VRAM | Live Speed (`tok/s` & Hardware) | Verified Quality Benchmarks | Delta vs. Stock Baseline |
|---|---:|---:|---|---|---|
| `OLMoE-1B-7B` Stock `Q4_K_M` / `IQ2_XXS` | `4.50` / `2.06` | `3.92` / `1.75 GiB` | `158.5` (5090) / `173.2` (M3 NEON) | `10.95` / `16.62` WT2 PPL | Baseline |
| **`OLMoE-1B-7B PGD-E8G2` (ours)** | **`2.0625 bpw`** | **`1.78 GiB`** | **`684.6 tok/s`** (5090) / **`182.1`** (NEON) | **`16.56` PPL**, Code PASS | Beats `IQ2_XXS` PPL + **`4.3×` faster** |
| `Qwen3-30B-A3B` Stock `Q4_K_M` / `IQ2_XXS` | `4.50` / `2.00` | `16.50` / `7.04 GiB` | `64.8` / `61.4` (5090) | `89.6%` / `83.5%` HE; `98%` / `91%` GSM | `IQ2_XXS` / `IQ1_M` fail Python |
| **`Qwen3-30B Smooth-E8G2` / `Sub2-Hyb`** | **`2.06` / `1.90`** | **`7.92` / `7.58 GiB`** | **`123.7–173.7 tok/s`** (5090) | **`83.5%–84.8%` HE; `95%–97%` GSM** | **`+6 pp` GSM** vs `IQ2_XXS`, bug-free |
| **`Qwen3-30B E8RM13` / `Carve 80E`** | **`1.69` / `1.05 eff.`** | **`6.72` / `4.51 GiB`** | **`97–102 tok/s`** (`1,514` pp, M3) | **`73.8%` HE (`0.00%` drop)**, `92%` GSM | Fits 8–16 GB laptops |
| `Qwen4-35B-A3B` Stock `Q4_K_M` | `≈ 4.50 bpw` | `20.4 GB` VRAM | `259.6 tok/s` (24 GB GPU) | `90%` GSM, `50%` HardAlgo, `62.5%` LCB-NT | OOMs at `128K+` context |
| **`GeoField-Qwen4-v14 Q4_K_M`** | `4.50` + Q8 spine | `23.0 GB` VRAM | **`243.1 tok/s`** (`253.5` pk, 4090) | **`90.0%` AIME 24&25, `99%` GSM, `81.7%` Macro** | `+9 pp` GSM, `+12.5 pp` HardAlgo, 1M ctx |
| **`GeoField-Qwen4-v15-Convex` (`:0.5`)** | `+90.5 MB` LoRA | `23.1 GB` VRAM | `49.6 s` / Polyglot (`4.00` avg turns) | **`16/16 (100%!)` Polyglot-16, `80.81%` GPQA** | **First 100% Polyglot-16** (3B active) |
| **`GeoField-Qwen4-v15` (`:1.0`)** | `+90.5 MB` LoRA | `23.1 GB` VRAM | Same base speed | **`86.25%` 2T LCB-v6 (`Hard 50%`!)** | `+3.75 pp` 2T LCB-v6 vs `v14` |
| **`GeoField-Qwen4-v14 E8G2` / `E8RM13`** | **`2.06` / `1.69`** | **`11.56` / `10.01 GB` VRAM** | **`147–171 tok/s`** (M3 Metal + MTP) | **`10/10` Math, `8/8` Code, `3/3` Tools, Vision** | `2×` smaller VRAM (12–16 GB GPUs) |
| **`GeoField-Qwen4 Matryoshka-E8`** | **`1.06` RAM + `1.00` Delta** | **`~6.5 GB` VRAM** | `1.77×` Cliffs / `93.4%` spec acc | **`0.0e+00` bit-exact vs `E8G2`** | Fits **8 GB laptop GPUs**, 100% exact |
| `DeepSeek-V4.1-Flash` Stock `BF16` / `IQ1_M` | `16.0` / `1.75` | `1.5 TB` / `103 GB` Engram | Multi-GPU / WaveCut `3.067` PPL | `3.067` WT2 PPL (WaveCut) | Requires cluster |
| **`DeepSeek-V4.1 E8G2` + SSD Engram** | **`2.00 bpw`** | **`145.6 GB` + `50.7 GB` SSD** | **`26.7 tok/s`** RAM / **`9.9–21.2`** NVMe | **`2.9279` WT2 PPL**, `3/3` Code PASS | Beats `3.067` PPL at `0.5×` Engram |
| **`DeepSeek-V4.1 Matryoshka-E8`** | **`1.06` RAM + `1.00` SSD** | **`~78 GB` RAM + `68 GB` SSD** | `3.4×–5.5×` less SSD traffic | **`0.0e+00` bit-exact, 100% experts** | Fits 96–128 GB Mac/PC, 0 carved |
| `Kimi-K3.1-Pro` Stock `BF16` / `MXFP4` | `16.0` / `4.25` | `5,450` / `1,560 GB` | `8×` H100 cluster required | Frontier 2.8T baseline | Impossible on 1 workstation |
| **`Kimi Full E8G2` / `E8RM13` (896E)** | **`2.06` / `1.69`** | **`727.3` / `599.7 GB`** | **`14.5–19.7`** (96G) / **`9.8`** (32G) | Clean Python + Algebra (100% 896E) | `7.5×–9.1×` smaller, 1 GPU |
| **`Kimi-560E-v2`** (Lossless Knee) | **`1.09 eff. bpw`** | **`383.4 GB`** | **`29.55` pk** (96G) / **`16.89` pk** (32G) | `95.2%` cov, `97.7%` XTML, `7/7` Alg | `14.6×` smaller than BF16 |
| **`GeoField-Kimi-v1 336E-v2`** (`+249 MiB`) | **`0.68 eff. bpw`** | **`239.5 GB` (`0` SSD Mac!)** | **`33.0` pk** (96G) / **`19.0` pk** (32G) / **`8.4–17.0`** (Mac) | **`15/16 (93.75%)` Polyglot-16**, `8/8` Py, `4/4` Rs | `23.4×` smaller, **`+12.5 pp`** vs base 336E |
| **`Kimi All-896E Matryoshka-E8`** | **`1.06` RAM + `1.00` SSD** | **`409.6 GB` RAM + `340 GB` SSD** | **`31.3` Cliffs / `15.7` Exact MoE** (M3) | **`0.0e+00` bit-exact, `896/896` rooms!** | **`3.21×` draft / `1.61×` exact** vs `E8G2` |
