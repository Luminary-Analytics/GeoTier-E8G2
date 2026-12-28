<#
.SYNOPSIS
  One-click Windows 11 16 GB GPU (e.g. RTX 4070 Ti SUPER + 32 GB RAM) launcher & smoke test
  for Kimi-K3.1-Pro-256E-Energy (187.74 GB) on GeoTier v14.1.

.EXAMPLE
  .\runtime\windows_16gb_256e_test.ps1 `
    -ServerExe "C:\GeoTier\bin\llama-server.exe" `
    -ModelFirstShard "C:\GeoTier\models\256E-Energy\Kimi-K3.1-Pro-E8RM13-Coder-336E-Carve256E-00001-of-00016.gguf" `
    -DraftModel "C:\GeoTier\models\Kimi-K3.1-Pro-DSpark-Q4_0.gguf"
#>
param(
    [Parameter(Mandatory=$true)] [string]$ServerExe,
    [Parameter(Mandatory=$true)] [string]$ModelFirstShard,
    [string]$DraftModel = "",
    [string]$LoraPath = "",
    [int]$Ngl = 64,
    [int]$VramCacheMiB = 512,
    [int]$RamCacheMiB = 16384,
    [int]$ContextSize = 4096,
    [int]$Threads = 6,
    [int]$Port = 8097,
    [switch]$KeepRunning
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ServerExe)) { throw "llama-server.exe not found: $ServerExe" }
if (-not (Test-Path $ModelFirstShard)) { throw "Model shard 00001 not found: $ModelFirstShard" }

Write-Host "=== GeoTier v14.1 Windows 16 GB Smoke Test ===" -ForegroundColor Cyan
$gpuInfo = & nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader 2>$null
if ($gpuInfo) { Write-Host "GPU: $gpuInfo" }
$osMem = Get-CimInstance Win32_OperatingSystem
$freeRamGiB = [math]::Round($osMem.FreePhysicalMemory / 1MB, 2)
$totRamGiB  = [math]::Round($osMem.TotalVisibleMemorySize / 1MB, 2)
Write-Host "RAM: $freeRamGiB GiB free / $totRamGiB GiB total (Tier-2 cache target: $RamCacheMiB MiB)"

if ($freeRamGiB -lt ([math]::Round($RamCacheMiB / 1024.0, 1) + 2.0)) {
    Write-Warning "Free RAM ($freeRamGiB GiB) is tight for RamCacheMiB=$RamCacheMiB. Consider closing apps or passing -RamCacheMiB $([math]::Max(4096, [int](($freeRamGiB - 3.0) * 1024)))."
}

# GeoTier v14.1 16 GB optimal streaming + TargetMass 0.60 environment
$env:LLAMA_MOE_CACHE_DIRECT_IO      = "1"
$env:LLAMA_MOE_TARGET_MASS          = "0.60"
$env:LLAMA_MOE_NUCLEUS_P            = "0.45"
$env:LLAMA_MOE_P_SHARED             = "0.95"
$env:LLAMA_MOE_P_VRAM               = "0.98"
$env:LLAMA_MOE_P_RAM                = "0.75"
$env:LLAMA_MOE_NUCLEUS_MIN_K        = "1"
$env:LLAMA_MOE_RAM_CACHE_MIB        = "$RamCacheMiB"
$env:LLAMA_MOE_RAM_CACHE_POLICY     = "crf_admit"
$env:LLAMA_MOE_RAM_CACHE_BLOCK_KIB  = "2048"
$env:LLAMA_MOE_RAM_CACHE_PINNED     = "1"
$env:LLAMA_MOE_RAM_CACHE_CHUNK_MIB  = "2048"
$env:LLAMA_MOE_RAM_CACHE_ASYNC_INIT = "1"
$env:LLAMA_MOE_HOTPIN_MANIFEST      = (Join-Path (Split-Path $ModelFirstShard) "kimi_256e_win16g.hotpin")
$env:LLAMA_MOE_VRAM_HOTPIN          = "1"

$argsList = @(
    "-m", $ModelFirstShard,
    "-ngl", "$Ngl",
    "-ot", "\.ffn_.*_exps\.=CPU,\.ffn_.*_shexp\.=CPU",
    "-t", "$Threads",
    "-c", "$ContextSize",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "-np", "1",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--moe-cache-mib", "$VramCacheMiB",
    "--jinja",
    "--reasoning-format", "deepseek"
)
if ($DraftModel -and (Test-Path $DraftModel)) {
    $argsList += @(
        "--spec-type", "ngram-mod",
        "--spec-type", "draft-dspark",
        "--spec-draft-model", $DraftModel,
        "--spec-draft-n-max", "8",
        "--spec-draft-p-min", "0.55",
        "-ngld", "99"
    )
}
if ($LoraPath -and (Test-Path $LoraPath)) {
    $argsList += @("--lora", $LoraPath)
}

$logOut = Join-Path $env:TEMP "geotier_win16g_server.out.log"
$logErr = Join-Path $env:TEMP "geotier_win16g_server.err.log"
Write-Host "Starting llama-server on http://127.0.0.1:$Port (logs: $logErr)..." -ForegroundColor Yellow
$proc = Start-Process -FilePath $ServerExe -ArgumentList $argsList -NoNewWindow -PassThru `
    -RedirectStandardOutput $logOut -RedirectStandardError $logErr

try {
    $deadline = (Get-Date).AddMinutes(8)
    $healthy = $false
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) {
            Write-Host (Get-Content $logErr -Tail 40 | Out-String) -ForegroundColor Red
            throw "llama-server exited early with code $($proc.ExitCode)"
        }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($h.status -eq "ok") { $healthy = $true; break }
        } catch {}
        Start-Sleep -Milliseconds 1000
    }
    if (-not $healthy) { throw "Timed out waiting for llama-server /health" }

    $vram = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>$null
    Write-Host "Server HEALTHY! VRAM usage: $vram" -ForegroundColor Green

    # Run coding edit smoke test (greedy temp=0 for deterministic speed measurement)
    $body = @{
        prompt = "Update this Python class by adding a ``peek(self, key)`` method and return the full updated code:`n`n``````python`nclass RateLimiter:`n    def __init__(self, rate: float, cap: float):`n        self.rate, self.cap, self._b = rate, cap, {}`n    def allow(self, key: str, cost: float = 1.0) -> bool:`n        t = self._b.get(key, self.cap)`n        if t >= cost:`n            self._b[key] = t - cost`n            return True`n        return False`n```````n`nUpdated code:`n``````python`nclass RateLimiter:`n"
        n_predict = 64
        temperature = 0.0
        seed = 42
        cache_prompt = $false
    } | ConvertTo-Json -Depth 4

    Write-Host "Running 64-token coding edit smoke test..." -ForegroundColor Cyan
    $resp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/completion" -ContentType "application/json" -Body $body -TimeoutSec 300
    $tim = $resp.timings
    $vramPeak = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>$null
    Write-Host ("Decode: {0:N2} tok/s ({1} tok) | Draft acc: {2}/{3} | Peak VRAM: {4}" -f $tim.predicted_per_second, $tim.predicted_n, $tim.draft_n_accepted, $tim.draft_n, $vramPeak) -ForegroundColor Green
    Write-Host "--- Output Sample ---"
    Write-Host ($resp.content.Substring(0, [math]::Min(320, $resp.content.Length)))

    if ($KeepRunning) {
        Write-Host "`nServer left running on http://127.0.0.1:$Port (PID $($proc.Id)). Press Ctrl+C to stop." -ForegroundColor Yellow
        Wait-Process -Id $proc.Id
    }
} finally {
    if (-not $KeepRunning -and $proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped llama-server cleanly."
    }
}
