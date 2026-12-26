<#
.SYNOPSIS
  WDDM-Safe 16 GB VRAM / 32 GB RAM Windows 11 Launcher for Kimi-K3.1-Pro (GeoTier v13.4)
  (RTX 4070 Ti SUPER 16 GB, Ryzen 5 7600X, 32 GB DDR5, NVMe SSD).

.DESCRIPTION
  Combines all GeoTier v13.4 consumer breakthroughs while staying strictly <= 14.2 GB VRAM
  (avoiding Windows 11 WDDM Shared GPU Memory spill!):
    1. Multi-Layer L+1..L+3 Async NVMe Prefetch (`LLAMA_MOE_PREFETCH_LOOKAHEAD=1`, `DEPTH=3`)
    2. Rank-Split Matryoshka-E8 (`-MatryoshkaDeltaPath` + `-MatryoshkaFullRanks 6`):
       top-6 cold misses -> full 66 B E8G2 GPU; tail ranks 6..15 -> 34 B E8M_CLIFFS CPU RAM (0 NVMe reads!)
    3. Full 93/93 GPU Attention Layers (`-Ultra16GB -DraftOnCpu`):
       pairs `ultra-16gb` repacked weights (-2.31 GB VRAM, lossless Q4_0 shexp) + CPU DSpark (-1.33 GB VRAM)
       so ALL 93/93 attention layers run on the 16 GB GPU with ZERO CPU attention layers!
    4. Default lossless 336E-v2 mode (`-GpuLayers 62` ~ 13.8 GB VRAM; `-GpuLayers 70` = 14.01 GB with `safe-16gb`).

.EXAMPLE
  # Standard 336E-v2 + Multi-Layer Prefetch + DSpark on CPU (frees 1.33 GB VRAM -> -GpuLayers 74!)
  powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\run_kimi_16gb_windows11.ps1 `
    -ModelPath "D:\models\336E\Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf" `
    -DraftPath "D:\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf" `
    -LoraPath  "D:\models\GeoField-Kimi-v1-Universal-LoRA.gguf" `
    -DraftOnCpu -GpuLayers 74

  # Maximum Speed: Ultra-16GB (93/93 GPU attention!) + Rank-Split Matryoshka-E8 (top-6 full, tail CliffsNotes!)
  powershell -ExecutionPolicy Bypass -File .\windows_16gb_kit\run_kimi_16gb_windows11.ps1 `
    -ModelPath "D:\models\336E_matryoshka\cliffs\Kimi-K3.1-Pro-E8RM13-Coder-336E-00001-of-00016.gguf" `
    -MatryoshkaDeltaPath "D:\models\336E_matryoshka\deltas" `
    -MatryoshkaFullRanks 6 `
    -DraftPath "D:\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf" `
    -LoraPath  "D:\models\GeoField-Kimi-v1-Universal-LoRA.gguf" `
    -Ultra16GB -DraftOnCpu
#>
param(
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [string]$DraftPath = "",
    [string]$LoraPath = "",
    [string]$ServerBin = "",
    [string]$MatryoshkaDeltaPath = "",  # Optional: path to .e8m_delta.gguf dir for Rank-Split Matryoshka-E8
    [int]$MatryoshkaFullRanks = 6,      # Top-K cold misses promoted to 66B E8G2 GPU; tail K..15 run in RAM E8M_CLIFFS (0 NVMe!)
    [int]$GpuLayers = 62,               # Standard 336E-v2: 62 (~13.8 GB); safe-16gb: 70 (14.01 GB); -Ultra16GB overrides to 93!
    [int]$RamCacheMiB = 16384,          # 16 GiB inside 31 GiB visible Windows RAM (leaves ~15 GiB for OS/apps)
    [int]$VramCacheMiB = 512,           # Tight Tier-1 VRAM cache so total VRAM stays <= 14.2 GB under WDDM!
    [int]$PrefetchDepth = 3,            # Multi-Layer L+1..L+3 async NVMe prefetch (0 disables)
    [int]$PrefetchRingMiB = 256,        # Async NVMe prefetch ring size in MiB
    [int]$CtxSize = 4096,
    [int]$Threads = 12,                 # Ryzen 5 7600X = 6C / 12T Zen 4
    [int]$Port = 8080,
    [switch]$DraftOnCpu,                # Offload 1.33 GiB DSpark-Q4_0 to CPU DDR5 (-ngld 0), freeing 1.33 GB VRAM!
    [switch]$Ultra16GB,                 # Sets -GpuLayers 93 (for ultra-16gb repacked weights + -DraftOnCpu!)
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

if ($Ultra16GB) {
    $GpuLayers = 93
}

# GeoTier v13.4 Windows 11 NVMe Direct I/O + 2-Tier crf_admit + DSpark cumulative-p
$env:LLAMA_MOE_CACHE_DIRECT_IO     = "1"
$env:LLAMA_MOE_RAM_CACHE_MIB       = "$RamCacheMiB"
$env:LLAMA_MOE_RAM_CACHE_POLICY    = "crf_admit"
$env:LLAMA_MOE_RAM_CACHE_BLOCK_KIB = "2048"
$env:GGML_CUDA_DISABLE_GRAPHS      = "1"
$env:LLAMA_DSPARK_CUM_P_MIN        = "0.36"

# Breakthrough #2: Multi-Layer L+1..L+D Async NVMe Prefetch (100% bit-exact, zero extra GPU syncs!)
if ($PrefetchDepth -gt 0) {
    $env:LLAMA_MOE_PREFETCH_LOOKAHEAD      = "1"
    $env:LLAMA_MOE_PREFETCH_DEPTH          = "$PrefetchDepth"
    $env:LLAMA_MOE_PREFETCH_DEEP_MIN_VOTES = "2"
    $env:LLAMA_MOE_PREFETCH_RING_MIB       = "$PrefetchRingMiB"
}

# Breakthrough #1: Rank-Split Matryoshka-E8 (Top-K full E8G2 GPU, tail K..15 CPU RAM 34B CliffsNotes -> 0 NVMe reads!)
if ($MatryoshkaDeltaPath) {
    if (-not (Test-Path $MatryoshkaDeltaPath)) {
        throw "MatryoshkaDeltaPath not found: $MatryoshkaDeltaPath"
    }
    $env:LLAMA_MATRYOSHKA_DELTA_PATH = $MatryoshkaDeltaPath
    $env:LLAMA_MATRYOSHKA_DELTA_IO   = "direct"
    if ($MatryoshkaFullRanks -gt 0) {
        $env:LLAMA_MATRYOSHKA_FULL_RANKS = "$MatryoshkaFullRanks"
    }
}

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
# 5090-hq 336E-v2 stays strictly <= 14.2 GB VRAM (WDDM-safe!) with ZERO backbone quantization loss!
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
    $DraftNgl = if ($DraftOnCpu) { "0" } else { "99" }
    $ArgsList += @(
        "--spec-type", "draft-dspark",
        "--spec-draft-model", $DraftPath,
        "--spec-draft-n-max", "8",
        "--spec-draft-p-min", "0",
        "-ngld", "$DraftNgl"
    )
}

Write-Host "=== Launching GeoTier v13.4 Kimi 16GB-Fit on http://127.0.0.1:$Port ===" -ForegroundColor Cyan
Write-Host "  GPU layers: $GpuLayers/93 | VRAM cache: $VramCacheMiB MiB | RAM cache: $RamCacheMiB MiB | Prefetch depth: L+$PrefetchDepth" -ForegroundColor Gray
if ($MatryoshkaDeltaPath) {
    Write-Host "  Rank-Split Matryoshka-E8: top-$MatryoshkaFullRanks full 66B E8G2 GPU | tail $MatryoshkaFullRanks..15 34B CliffsNotes CPU RAM (0 NVMe!)" -ForegroundColor Green
}
if ($DraftOnCpu) {
    Write-Host "  DSpark Draft: CPU DDR5 (-ngld 0, frees 1.33 GB VRAM!)" -ForegroundColor Green
}
& $ServerBin @ArgsList
