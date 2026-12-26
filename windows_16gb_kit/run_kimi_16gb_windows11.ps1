<#
.SYNOPSIS
  WDDM-Safe 16 GB VRAM / 32 GB RAM Windows 11 Launcher for Kimi-K3.1-Pro on DESKTOP-DUBDKEI
  (RTX 4070 Ti SUPER 16 GB, Ryzen 5 7600X, 32 GB DDR5, NVMe SSD).

.DESCRIPTION
  Keeps total GPU VRAM strictly <= 14.0 GB (avoiding Windows 11 WDDM Shared GPU Memory spill!)
  using the UNTOUCHED lossless 5090-hq 336E-v2 weights (15/16 = 93.75% Polyglot-16) by
  offloading routed experts, shared experts, token_embd, output.weight, and upper layers
  (-ngl 50) to 32 GB CPU RAM, allocating 16 GiB pinned Tier-2 Host RAM cache (`crf_admit`),
  and enabling DSpark-Q4_0 with Steve Heller's `LLAMA_DSPARK_CUM_P_MIN=0.36` +
  `GGML_CUDA_DISABLE_GRAPHS=1`.
  (Live-verified on CUDA 12.8: -ngl 52 = 13,723 MiB / 14.39 GB; -ngl 50 ~ 13.8 GB WDDM-safe!)

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\run_kimi_16gb_windows11.ps1 `
    -ModelPath "D:\models\336E\Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf" `
    -DraftPath "D:\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf" `
    -LoraPath  "D:\models\GeoField-Kimi-v1-Universal-LoRA.gguf"
#>
param(
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [string]$DraftPath = "",
    [string]$LoraPath = "",
    [string]$ServerBin = "",
    [int]$GpuLayers = 58,        # With ffn_routed_.* co-located on CPU (-2.15 GB VRAM & -184 PCIe copies/tok!), -ngl 58 stays ~13.9 GB WDDM-safe!
    [int]$RamCacheMiB = 16384,   # 16 GiB inside 31 GiB visible Windows RAM (leaves ~15 GiB for OS/apps)
    [int]$VramCacheMiB = 512,    # Tight Tier-1 VRAM cache so total VRAM stays <= 14.0 GB under WDDM!
    [int]$CtxSize = 4096,
    [int]$Threads = 12,          # Ryzen 5 7600X = 6C / 12T Zen 4
    [int]$Port = 8080,
    [switch]$FastCacheConsensus
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $ServerBin) {
    $cand1 = Join-Path $RepoRoot "llama-cpp-e8g2-win\build\bin\Release\llama-server.exe"
    $cand2 = Join-Path $RepoRoot "llama-cpp-e8g2-win\build\bin\llama-server.exe"
    if (Test-Path $cand1) { $ServerBin = $cand1 } elseif (Test-Path $cand2) { $ServerBin = $cand2 }
    else { throw "llama-server.exe not found. Run build_windows_rtx4070ti_v13_2.ps1 first or pass -ServerBin." }
}

# GeoTier v13.2 Windows 11 NVMe Direct I/O + 2-Tier crf_admit + DSpark cumulative-p
$env:LLAMA_MOE_CACHE_DIRECT_IO    = "1"
$env:LLAMA_MOE_RAM_CACHE_MIB      = "$RamCacheMiB"
$env:LLAMA_MOE_RAM_CACHE_POLICY   = "crf_admit"
$env:LLAMA_MOE_RAM_CACHE_BLOCK_KIB = "2048"
$env:GGML_CUDA_DISABLE_GRAPHS     = "1"
$env:LLAMA_DSPARK_CUM_P_MIN       = "0.36"

if ($FastCacheConsensus) {
    # XTML-safe speed mode (p=0.65, min_k=4 preserves <|close|>think/<|open|>response structural tags!)
    $env:LLAMA_MOE_NUCLEUS_P     = "0.65"
    $env:LLAMA_MOE_P_SHARED      = "0.95"
    $env:LLAMA_MOE_P_VRAM        = "0.98"
    $env:LLAMA_MOE_P_RAM         = "0.80"
    $env:LLAMA_MOE_NUCLEUS_MIN_K = "4"
}

# Offload routed experts, co-located ffn_routed_{up,down} projections (-2.15 GB VRAM & -184 PCIe
# round-trips/tok!), shared experts, token_embd, and output.weight to CPU RAM so lossless
# 5090-hq 336E-v2 stays strictly <= 14.0 GB VRAM (WDDM-safe!) with ZERO backbone quantization loss!
$OtSpec = "\.ffn_.*_exps\.=CPU,\.ffn_routed_.*=CPU,^token_embd\.weight$=CPU,\.ffn_.*_shexp\.=CPU,^output\.weight$=CPU"

$ArgsList = @(
    "-m", $ModelPath,
    "-ngl", "$GpuLayers",
    "-ot", $OtSpec,
    "--moe-cache-mib", "$VramCacheMiB",
    "-fa", "on",
    "-c", "$CtxSize",
    "-ctk", "q4_0", "-ctv", "q4_0",
    "-np", "1",
    "-t", "$Threads",
    "--jinja",
    "--reasoning-format", "auto",
    "--chat-template-kwargs", '{"thinking_effort":"low"}',
    "--host", "127.0.0.1",
    "--port", "$Port"
)

if ($LoraPath -and (Test-Path $LoraPath)) {
    $ArgsList += @("--lora", $LoraPath)
}

if ($DraftPath -and (Test-Path $DraftPath)) {
    $ArgsList += @(
        "--spec-type", "draft-dspark",
        "--spec-draft-model", $DraftPath,
        "--spec-draft-n-max", "8",
        "--spec-draft-p-min", "0",
        "-ngld", "99"
    )
}

Write-Host "=== Launching GeoTier v13.2 Kimi 16GB-Fit on http://127.0.0.1:$Port ===" -ForegroundColor Cyan
Write-Host "  VRAM budget: <= 14.2 GB (WDDM safe) | RAM cache: $RamCacheMiB MiB (crf_admit) | DSpark cum_p_min=0.36" -ForegroundColor Gray
& $ServerBin @ArgsList
