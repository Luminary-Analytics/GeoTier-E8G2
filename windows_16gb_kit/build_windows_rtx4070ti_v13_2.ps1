<#
.SYNOPSIS
  One-command native Windows 11 CUDA build of GeoTier v13.3 for 16 GB Ada GPUs
  (NVIDIA GeForce RTX 4070 Ti SUPER 16 GB sm_89, AMD Ryzen 5 7600X, 32 GB RAM).

.DESCRIPTION
  1. Clones upstream ggml-org/llama.cpp at pinned commit 98c03e148c97f481373e906b16e7d29e02933613
  2. Applies all 36 GeoTier v13.2+ patches (E8G2 + E8RM13 + E8M_CLIFFS CUDA + Rotate-Once +
     MMQ fixes + Win32 FILE_FLAG_NO_BUFFERING/OVERLAPPED Matryoshka-E8 I/O + LLAMA_DSPARK_CUM_P_MIN)
  3. Compiles llama-server, llama-completion, llama-bench, llama-quantize, test-quantize-fns
     specifically for Ada Lovelace sm_89 (fast ~3 min build!)
  4. Runs test-quantize-fns parity verification.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\build_windows_rtx4070ti_v13_2.ps1
#>
param(
    [string]$CudaArch = "89",
    [int]$Jobs = 12,
    [string]$OutDir = "",
    [switch]$Zen4Avx512   # Enable native AVX-512BW/VL/VNNI for AMD Zen 4 (Ryzen 5 7600X)
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuntimeDir = Join-Path $RepoRoot "runtime"
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "llama-cpp-e8g2-win" }
$PinnedCommit = "98c03e148c97f481373e906b16e7d29e02933613"

Write-Host "=== GeoTier v13.4 Windows 11 Build (RTX 4070 Ti SUPER sm_$CudaArch) ===" -ForegroundColor Cyan

foreach ($tool in @("git", "python", "cmake", "nvcc")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' not found on PATH. Open 'x64 Native Tools Command Prompt for VS 2022' with CUDA 12.8+ installed."
    }
}

if (-not (Test-Path (Join-Path $OutDir ".git"))) {
    Write-Host "[1/4] Cloning upstream llama.cpp @ $PinnedCommit..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    git -C $OutDir init -q
    git -C $OutDir remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C $OutDir fetch --depth 1 origin $PinnedCommit
    git -C $OutDir checkout -q FETCH_HEAD
} else {
    Write-Host "[1/4] Reusing existing checkout at $OutDir (resetting cleanly)..." -ForegroundColor Yellow
    git -C $OutDir reset --hard HEAD -q
    git -C $OutDir clean -fd -q
}

Write-Host "[2/4] Applying GeoTier v13.4 patch stack (38 scripts, incl. Multi-Layer Prefetch + Rank-Split Matryoshka-E8 + E8M_CLIFFS CUDA/AVX-512 + Rotate-Once + DSpark cum_p_min)..." -ForegroundColor Yellow
Copy-Item (Join-Path $RuntimeDir "ggml-e8g2-cb.h") (Join-Path $OutDir "ggml\src\ggml-e8g2-cb.h") -Force
Copy-Item (Join-Path $RuntimeDir "e8g2_cb.h")      (Join-Path $OutDir "ggml\src\ggml-metal\kernels\e8g2_cb.h") -Force
Copy-Item (Join-Path $RuntimeDir "e8g2_cb.h")      (Join-Path $OutDir "ggml\src\ggml-cuda\e8g2_cb.h") -Force

$Patches = @(
    "apply_e8g2_core_cpu.py", "apply_e8g2_gpu.py", "apply_e8g2_gguf_py.py",
    "apply_geotier_nucleus.py", "apply_geotier_batch_consensus.py", "apply_geotier_prefetch_telemetry.py",
    "apply_geotier_vram_cache.py", "apply_geotier_2tier_cache.py", "apply_geotier_prefetch.py",
    "apply_geotier_cache_consensus.py", "apply_geotier_multilookahead.py",
    "apply_geotier_hotpin.py", "apply_geotier_iouring.py",
    "apply_geotier_target_mass.py", "apply_geotier_vram_hotpin.py",
    "apply_e8rm13_core_cpu.py", "apply_e8rm13_gpu.py", "apply_e8rm13_tiled_v12_2.py",
    "apply_geotier_v11_large_batch_rs.py",
    "apply_e8_metal_tiled_v12_4.py", "apply_e8_metal_fast_v12_5.py",
    "apply_e8_metal_v12_6.py", "apply_e8_metal_prerot_v12_7.py",
    "apply_e8_metal_mma_v12_8.py", "apply_e8_metal_mma_id_v12_9.py",
    "apply_e8_metal_hybrid_id_v12_10.py", "apply_e8_metal_sram_cb_v12_11.py",
    "apply_fused_situ_and_zeroshift_v12_12.py", "apply_fused_res_mix_v12_13.py",
    "apply_cuda_situ_resmix_v12_13.py", "apply_matryoshka_e8.py",
    "apply_geotier_v13_1_mmq.py", "apply_geotier_v13_2_prerot.py",
    "apply_geotier_v13_2_dspark_cump.py", "apply_matryoshka_e8_runtime_v13_1.py",
    "apply_geotier_sticky_router.py", "apply_e8m_cliffs_cuda_v13_3.py",
    "apply_matryoshka_rank_split_v13_4.py", "apply_geotier_hessian_dump.py"
)

foreach ($p in $Patches) {
    $full = Join-Path $RuntimeDir $p
    if (Test-Path $full) {
        python $full $OutDir
        if ($LASTEXITCODE -ne 0) { throw "Patch failed: $p" }
    }
}

Write-Host "[3/4] Configuring & building CUDA sm_$CudaArch + x86_64 SIMD binaries (-j $Jobs)..." -ForegroundColor Yellow
$BuildDir = Join-Path $OutDir "build"
$CmakeArgs = @(
    "-S", $OutDir, "-B", $BuildDir,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_TESTS=ON",
    "-DGGML_CUDA=ON",
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch",
    "-DGGML_AVX2=ON",
    "-DGGML_FMA=ON",
    "-DGGML_F16C=ON"
)
if ($Zen4Avx512) {
    Write-Host "  Enabling native Zen 4 AVX-512BW/VL/VNNI SIMD kernels!" -ForegroundColor Green
    $CmakeArgs += @("-DGGML_AVX512=ON", "-DGGML_AVX512_VBMI=ON", "-DGGML_AVX512_VNNI=ON")
}
& cmake @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

cmake --build $BuildDir --config Release `
  --target llama-server llama-completion llama-bench llama-quantize test-quantize-fns `
  -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

Write-Host "[4/4] Running test-quantize-fns parity verification..." -ForegroundColor Yellow
$TestBin = Join-Path $BuildDir "bin\Release\test-quantize-fns.exe"
if (-not (Test-Path $TestBin)) { $TestBin = Join-Path $BuildDir "bin\test-quantize-fns.exe" }
& $TestBin
if ($LASTEXITCODE -ne 0) { throw "test-quantize-fns failed" }

Write-Host "`nSUCCESS! GeoTier v13.4 Windows CUDA binaries ready in: $(Split-Path $TestBin)" -ForegroundColor Green
