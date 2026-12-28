# Running 2.8T `Kimi-K3.1-Pro` on a 16 GB Windows 11 Desktop (RTX 4070 Ti SUPER + 32 GB RAM)

This guide runs **2.8T `Kimi-K3.1-Pro-256E-Energy`** (`187.74 GB` / `174.85 GiB`, `PPL = 2.1115`) locally on a consumer **16 GB NVIDIA GPU + 32 GB System RAM** Windows 11 PC (e.g., **RTX 4070 Ti SUPER 16 GB + Ryzen 5 7600X + 32 GB DDR5 + NVMe SSD**) using our prebuilt **GeoTier v14.1** Windows CUDA ZIP — **zero compilation required**.

> **Verified Peak VRAM & Speed (Strict 16 GB VRAM + 20 GiB RAM Cap):**
> Measured live in `benchmarks/results/blackwell96_kimi_v14_1_256e_energy_results.json` (`tier4_16gb_cap_tm60`):
> - **Peak VRAM:** **`15.54 GiB` (`15,911 MiB`)** — fits inside 16 GB with `~0.45 GiB` headroom (lossless `-ngl 64` + `-ot '\.ffn_.*_exps\.=CPU,\.ffn_.*_shexp\.=CPU'`, zero precision degradation!).
> - **Decode Speed (NVMe-streamed, `DSpark-Q4_0` + `TargetMass 0.60`):** **`13.756 tok/s` peak** (`3.420 tok/s` warm edit avg, `1.029 tok/s` 6-turn cold+warm avg, `89.3%` draft acceptance).
> - **Honest Hardware Boundary:** Cold Turn-1 queries stream uncached experts from NVMe (`~0.21–1.9 tok/s` depending on NVMe random-read speed), while warm/iterative code edits hit **`13.76 tok/s`**. Using **`GeoTier-HIVE`** (`runtime/geotier_hive_proxy.py`) cuts prompt tokens by `~92%` so your KV cache stays tiny and fast inside 16 GB.

---

## 1. Prerequisites
- **GPU:** 16 GB NVIDIA Ada/Ampere/Blackwell GPU (RTX 4070 Ti SUPER, 4080, 4080 SUPER, 5070 Ti, etc.) with a recent NVIDIA driver (CUDA 12.8+ compatible).
- **RAM & Storage:** 32 GB system RAM (`~20–22 GB` free when launching; close Chrome tabs / heavy apps first) and `>= 210 GB` free on a fast **PCIe Gen4/Gen5 NVMe SSD**.
- **Runtime:** Microsoft Visual C++ Redistributable (x64). **No CUDA Toolkit installation needed** — `GeoTier v14.1` bundles `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` directly in the Windows ZIP.

---

## 2. Download `GeoTier v14.1` + `256E-Energy` + `DSpark-Q4_0`

1. Download **`geotier-v14.1-win32-x86_64-cuda.zip`** from [GitHub Releases (`v14.1`)](https://github.com/Luminary-Analytics/GeoTier-E8G2/releases/tag/v14.1) and extract to `C:\GeoTier\bin\`.
2. Download the **16 shards** of **`256E-Energy`** (`187.74 GB`) from [`LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF`](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF/tree/main/256E-Energy) into `C:\GeoTier\models\256E-Energy\`.
3. Download **`Kimi-K3.1-Pro-DSpark-Q4_0.gguf`** (`1.33 GiB`) from [`LuminaryAnalytics/Kimi-K3.1-Pro-E8G2-GGUF`](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8G2-GGUF) into `C:\GeoTier\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf`.
4. *(Optional)* Download **`GeoField-Kimi-v1-Universal-LoRA.gguf`** (`238.9 MB`) from [`LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF`](https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8RM13-Coder-GGUF) and add `--lora C:\GeoTier\models\GeoField-Kimi-v1-Universal-LoRA.gguf`.

---

## 3. One-Click PowerShell Launch & Verification

Run our included PowerShell helper [`runtime/windows_16gb_256e_test.ps1`](runtime/windows_16gb_256e_test.ps1):

```powershell
.\runtime\windows_16gb_256e_test.ps1 `
  -ServerExe "C:\GeoTier\bin\llama-server.exe" `
  -ModelFirstShard "C:\GeoTier\models\256E-Energy\Kimi-K3.1-Pro-E8RM13-Coder-336E-Carve256E-00001-of-00016.gguf" `
  -DraftModel "C:\GeoTier\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf" `
  -RamCacheMiB 16384
```

*(Tip: On a 32 GB Windows 11 desktop with ~10–14 GB used by Windows + apps, set `-RamCacheMiB 14336` or `16384`; if you close browsers and have `>= 22 GB` free RAM, use `-RamCacheMiB 20480`.)*

---

## 4. Recommended Sampling Settings (Moonshot Complete Set)

For coding and multi-turn tool-calling workloads (e.g., Lumi, OpenAI-compatible IDEs), always pass Moonshot's recommended Kimi settings **as a complete set**:
- **`thinking` enabled** (`--jinja --reasoning-format deepseek`) with prior `reasoning_content` preserved across multi-turn tool calls
- **`temperature = 1.0`**
- **`top_p = 0.95`**

---

## 5. Troubleshooting (16 GB Windows)
- **CUDA OOM at startup:** Lower `-ngl 64` to `-ngl 56` (frees `~1.2 GiB` VRAM) or `--moe-cache-mib 256`, and close GPU-accelerated browser tabs / games.
- **High Windows RAM paging / slow startup:** Reduce `LLAMA_MOE_RAM_CACHE_MIB` from `20480` to `12288` or `14336` so Windows never swaps Tier-2 cache slabs to `pagefile.sys`.
- **24 GB GPU (RTX 3090 / 4090) upgrade:** Switch to `-ngl 99 -ot "\.ffn_.*_exps\.=CPU,blk\.(3[4-9]|[4-8][0-9]|9[0-2])\.ffn_.*_shexp\.=CPU" --moe-cache-mib 1024` (fits under `23.5 GiB` VRAM; measured up to **`31.53 tok/s` peak / `19.84 tok/s` warm**!).
