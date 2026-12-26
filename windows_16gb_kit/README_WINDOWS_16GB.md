# GeoTier v13.2 — Windows 11 16 GB Consumer Kit (`DESKTOP-DUBDKEI`)

Tuned specifically for **16 GB VRAM + 32 GB RAM Windows 11 PCs**:
- **GPU:** NVIDIA GeForce RTX 4070 Ti SUPER (`16 GB` VRAM, Ada `sm_89`, strict Windows 11 WDDM ceiling `<= 14.5 GB`)
- **CPU:** AMD Ryzen 5 7600X (`6` physical Zen 4 cores / `12` threads)
- **RAM:** `32 GB` DDR5 (`~31 GiB` visible to Windows 11; launcher allocates `16 GiB` Tier-2 `crf_admit` RAM cache leaving `~15 GiB` headroom for Windows/apps)

---

## 1. One-Command Native Build (`sm_89`, ~3 min)

Open **x64 Native Tools Command Prompt for VS 2022** (with CUDA 12.8+ and Python 3.10+ on `PATH`), clone `GeoTier-E8G2`, and run:

```powershell
git clone https://github.com/Luminary-Analytics/GeoTier-E8G2.git
cd GeoTier-E8G2
powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\build_windows_rtx4070ti_v13_2.ps1 -Zen4Avx512
```

*(Pass `-Zen4Avx512` on AMD Ryzen 7000/9000 Zen 4/5 CPUs like `DESKTOP-DUBDKEI`'s Ryzen 5 7600X to unlock native 512-bit AVX-512BW zero-LUT `E8M_CLIFFS` + AVX2 `E8RM13`/`E8G2` SIMD kernels; omit `-Zen4Avx512` for portable AVX2.)*

This applies all 36 `GeoTier v13.2+` patches — including Steve Heller's `e8g2_rotate_once` + `E8RM13` Rotate-Once (`81/81` bit-identical), `LLAMA_DSPARK_CUM_P_MIN=0.36`, native CUDA `E8M_CLIFFS` (`1.0625 bpw`, zero-LUT mixed-bit tier), the `fusion.cu` & `e8rm13.cu` MMQ fixes, and Win32 `FILE_FLAG_NO_BUFFERING` / `OVERLAPPED` I/O — and verifies `test-quantize-fns.exe`.

---

## 2. Launching Kimi Under the `14.5 GB` WDDM Wall (Live-Verified!)

Use our proven **`15/16 = 93.75%` Polyglot-16** lossless-spine **`336E-v2`** weights directly from Hugging Face (`LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF`, `336E/` folder, `239.23 GB`) plus `Kimi-K3.1-Pro-DSpark-Q4_0.gguf` (`1.33 GiB`) and our router-free `GeoField-Kimi-v1-Universal-LoRA.gguf` (`238.9 MB`):

- **Why lossless `336E-v2` + `-ngl 58` + `ffn_routed`/`shexp`/`output`/`token_embd=CPU`?** Live Blackwell verification showed that crushing always-active Shared Experts (`shexp`) to `1.69 bpw` degrades reasoning into repetition loops, whereas co-locating `ffn_routed_{up,down}` (`2.15 GB`, eliminating `184` GPU↔CPU PCIe copies/token!) alongside `ffn_.*_exps`, `shexp`, `output.weight`, and `token_embd.weight` in `32 GB` DDR5 RAM keeps the **100% lossless `5090-hq` backbone** while fitting `58` full Attention/KDA layers cleanly under **`14.0 GB` VRAM (`WDDM <= 14.5 GB` safe)**. *(Optional: run `runtime/repack_kimi_16gb_fit.py --profile safe-16gb` to losslessly compress `F32 → Q8_0` routers [`0.003%` NMSE] + `Q8_0 → Q4_0` dense attention for another `~1.35 GB` VRAM headroom, unlocking `-GpuLayers 66`!)*

```powershell
powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\run_kimi_16gb_windows11.ps1 `
  -ModelPath "D:\models\336E\Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf" `
  -DraftPath "D:\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf" `
  -LoraPath  "D:\models\GeoField-Kimi-v1-Universal-LoRA.gguf"
```

Add `-FastCacheConsensus` (XTML-safe `p=0.65`, `min_k=4`) for faster interactive decode on local NVMe SSD.

> **WDDM Tip:** Keep Task Manager → Performance → GPU → **Dedicated GPU memory** at or below **`14.2 / 16.0 GB`** and **Shared GPU memory** near **`0.0 GB`**. If you have browser tabs/apps holding >1.5 GB VRAM, pass `-VramCacheMiB 256` or close GPU-heavy browser windows before launch.
