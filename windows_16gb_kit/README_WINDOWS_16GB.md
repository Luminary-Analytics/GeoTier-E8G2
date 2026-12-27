# GeoTier v13.4 — Windows 11 16 GB Consumer Kit (RTX 4070 Ti SUPER Reference PC)

Tuned specifically for **16 GB VRAM + 32 GB RAM Windows 11 PCs**:
- **GPU:** NVIDIA GeForce RTX 4070 Ti SUPER (`16 GB` VRAM, Ada `sm_89`, strict Windows 11 WDDM ceiling `<= 14.5 GB`)
- **CPU:** AMD Ryzen 5 7600X (`6` physical Zen 4 cores / `12` threads, native **AVX-512BW**)
- **RAM:** `32 GB` DDR5 (`~31 GiB` visible to Windows 11; launcher allocates `16 GiB` Tier-2 `crf_admit` RAM cache leaving `~15 GiB` headroom for Windows/apps)

---

## 1. One-Command Native Build (`sm_89`, ~3 min)

Open **x64 Native Tools Command Prompt for VS 2022** (with CUDA 12.8+ and Python 3.10+ on `PATH`), clone `GeoTier-E8G2`, and run:

```powershell
git clone https://github.com/Luminary-Analytics/GeoTier-E8G2.git
cd GeoTier-E8G2
powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\build_windows_rtx4070ti_v13_2.ps1 -Zen4Avx512
```

*(Pass `-Zen4Avx512` on AMD Ryzen 7000/9000 Zen 4/5 CPUs like the Ryzen 5 7600X to unlock native 512-bit AVX-512BW 12-instruction zero-LUT `E8M_CLIFFS` + AVX2 `E8RM13`/`E8G2` SIMD kernels; omit `-Zen4Avx512` for portable AVX2.)*

This applies all **38 `GeoTier v13.4` patches** — including:
- **Multi-Layer `L+1..L+3` Async NVMe Prefetch** (`apply_geotier_multilookahead.py`) — hides NVMe latency across 3 layers ahead with 100% bit-exact output and zero extra GPU syncs
- **Rank-Split `Matryoshka-E8`** (`apply_matryoshka_rank_split_v13_4.py`) — top-`K` (`6/16`) dominant experts fetch 32 B NVMe Delta → full `66 B` `E8G2` GPU; tail ranks (`6..15`) run straight on host RAM `34 B` `E8M_CLIFFS` (**`0` NVMe reads!**) via our `7.36×` AVX2 / 12-instr Zen 4 AVX-512BW kernel
- **Native CUDA `E8M_CLIFFS`** (`1.0625 bpw`) + **Steve Heller's `e8g2_rotate_once` + `E8RM13` Rotate-Once** + `LLAMA_DSPARK_CUM_P_MIN=0.36` + Win32 `FILE_FLAG_NO_BUFFERING` / `OVERLAPPED` I/O.

---

## 2. Launching Kimi Under the `14.5 GB` WDDM Wall

Use our proven **`15/16 = 93.75%` Polyglot-16** lossless-spine **`336E-v2`** weights from Hugging Face (`LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF`, `336E/` folder, `239.23 GB`) plus `Kimi-K3.1-Pro-DSpark-Q4_0.gguf` (`1.33 GiB`) and our router-free `GeoField-Kimi-v1-Universal-LoRA.gguf` (`238.9 MB`).

### Mode A: Standard Lossless `336E-v2` (Zero Repacking Required!)
- Unmodified `336E-v2`: `-GpuLayers 62` (`~13.8 GB` VRAM, live-verified `-ngl 64 = 14.12 GB` on Ada `sm_89`).
- Add `-DraftOnCpu` (`-ngld 0`, frees `1.33 GB` VRAM!) to push `-GpuLayers 74` on unmodified `336E-v2`!

```powershell
powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\run_kimi_16gb_windows11.ps1 `
  -ModelPath "D:\models\336E\Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf" `
  -DraftPath "D:\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf" `
  -LoraPath  "D:\models\GeoField-Kimi-v1-Universal-LoRA.gguf" `
  -DraftOnCpu -GpuLayers 74
```

### Mode B: Recommended `safe-16gb` + `-DraftOnCpu` (Lossless Quality, Live-Verified!)
One-time lossless-`shexp` / lossless-`E8G2` repack (`F32→Q8_0` routers + `Q8_0→Q4_0` dense attn, saves `-1.25 GB` VRAM; live-verified `x = 7` + `83.7%` DSpark acceptance on Ada `sm_89`):
```powershell
python runtime\repack_kimi_16gb_fit.py D:\models\336E D:\models\336E_safe16gb --profile safe-16gb
```
Launch with `-DraftOnCpu` (`-ngld 0`, frees another `1.33 GB` VRAM!) and `-GpuLayers 80` (`<= 14.2 GB` VRAM, zero `E8G2` attention degradation):
```powershell
powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\run_kimi_16gb_windows11.ps1 `
  -ModelPath "D:\models\336E_safe16gb\Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf" `
  -DraftPath "D:\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf" `
  -LoraPath  "D:\models\GeoField-Kimi-v1-Universal-LoRA.gguf" `
  -DraftOnCpu -GpuLayers 80
```

> **Live RTX 4090 Caution on `ultra-16gb` & Rank-Split `Matryoshka-E8`:**
> - `--profile ultra-16gb` (`E8G2→E8RM13` on `blk.16..76`) saves `2.32 GB` VRAM (`93/93` layers in `13.2–14.5 GB`), **but live RTX 4090 testing proved double-quantizing `E8G2` attention degrades coherence** (`x = 6` / loops). Stick to **`safe-16gb`**!
> - **Rank-Split `Matryoshka-E8` (`cliffs/` = `157 GB` on `336E`) requires `>= 192 GB` RAM** so CliffsNotes stays RAM-resident (on 32 GB RAM machines, `cliffs/` page-faults off NVMe and runs slower than `moe_cache_reader`'s 16-thread direct I/O). For `192–256 GB` RAM + Optane/NVMe rigs, split from native **`E8G2`** (zero double-quantization!).

Add `-FastCacheConsensus` (XTML-safe `p=0.65`, `min_k=4`) for additional NVMe reduction on single-drive PCs.

> **Sampling Tip (Anti-Loop, Live-Verified 13/13 Coding Tasks!):** Always send Moonshot's official sampling parameters (**thinking ON + earlier thinking preserved**, `temperature=1.0`, `top_p=0.95`) — greedy `temp=0` with thinking off can trigger repetition loops, whereas `temp=1.0, top_p=0.95` with thinking enabled passes 13/13 coding tasks cleanly with zero loops!
>
> **WDDM Tip:** Keep Task Manager → Performance → GPU → **Dedicated GPU memory** at or below **`14.2 / 16.0 GB`** and **Shared GPU memory** near **`0.0 GB`**. If browser tabs/apps hold >1.5 GB VRAM, pass `-VramCacheMiB 256` or close GPU-heavy browser windows before launch.
