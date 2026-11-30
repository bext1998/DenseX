# Research-workspace wrapper: builds the engine source (auto-detected: <root>\densex or the root itself) into <root>\build.
# usage: pwsh -File DenseX/build.ps1 [-Target llama-server] [-Arch 86] [-Jobs 6] [-Name sm86] [-Concurrent] [-Tests] [-Src <checkout>]
param([string]$Target = 'llama-server', [string]$Arch = '86', [int]$Jobs = 6, [string]$Name = '', [switch]$Concurrent, [switch]$Tests,
      [string]$CudaPath = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0', [string]$Src = '', [switch]$UI, [switch]$LineInfo)
# Builds saturate the CPU and the measured setup runs 18 FFN layers on it: refuse while someone else holds the GPU lock
# (a build started by the lock holder itself inherits DENSEX_GPU_LOCK_TOKEN and is allowed). -Concurrent overrides.
. (Join-Path $PSScriptRoot 'bench/common.ps1')
$h = Read-GpuLock
if (!$Concurrent -and $h -and !($env:DENSEX_GPU_LOCK_TOKEN -and $h.token -eq $env:DENSEX_GPU_LOCK_TOKEN)) {
    Write-Error "GPU_BUSY is held ($(if ($h.legacy) { $h.legacy.Trim() } else { "$($h.owner): $($h.what)" })); do not build during measurements (-Concurrent overrides)"
    exit 1
}
$a = @{ Target = $Target; Arch = $Arch; Jobs = $Jobs; Name = $Name; Concurrent = $Concurrent; Tests = $Tests; CudaPath = $CudaPath
        Src = $(if ($Src) { $Src } else { $DenseXSrc }); BuildRoot = (Join-Path $PSScriptRoot 'build') }
$buildScript = Join-Path $DenseXSrc 'scripts/densex/build.ps1'
if ($UI) {
    $a.UI = $true
    $buildScript = Join-Path $a.Src 'scripts/densex/build.ps1'
}
# Issue #76: pass the compute-sanitizer line-info switch through; the inner script refuses the production name sm86.
if ($LineInfo) { $a.LineInfo = $true }
& $buildScript @a
exit $LASTEXITCODE
