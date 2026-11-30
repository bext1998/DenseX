# Run a GPU script in the background-friendly way: take the GPU lock, run, write a marker, release the lock.
# usage: pwsh -File run_locked.ps1 -Owner <who> -Name <tag> -Script <path.ps1> [-Wait] [-- <script args...>]
#   Output: bench\results\run_locked\<Name>\run.log (stdout+stderr of the script) and ...\MARKER, whose single line is
#   RUN_STARTED while running, then RUN_DONE rc=0 or RUN_FAILED rc=<n> / RUN_FAILED <error>.
#   Wait for the marker (not for the process) to know it finished. -Wait queues behind a busy GPU instead of failing.
#   The wrapped script may itself call Enter-GpuLock (it is re-entrant through DENSEX_GPU_LOCK_TOKEN); scripts that
#   test GPU_BUSY by hand (Test-Path loops in older run_*.ps1) would wait forever, so do not wrap those.
param([Parameter(Mandatory)][string]$Owner, [Parameter(Mandatory)][string]$Name, [Parameter(Mandatory)][string]$Script,
      [switch]$Wait, [Parameter(ValueFromRemainingArguments)][string[]]$ScriptArgs)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$out = Join-Path $DenseXResultsDir "run_locked\$Name"
New-Item -ItemType Directory -Force $out | Out-Null
$marker = Join-Path $out 'MARKER'
'RUN_STARTED' | Set-Content $marker
try {
    Enter-GpuLock -Owner $Owner -What "run_locked $Name ($Script)" -Wait:$Wait
    "$(Get-Date -Format s) owner=$Owner script=$Script args=$($ScriptArgs -join ' ')" | Set-Content (Join-Path $out 'run.log')
    pwsh -NoProfile -File $Script @ScriptArgs *>> (Join-Path $out 'run.log')
    $rc = $LASTEXITCODE
    $(if ($rc -eq 0) { 'RUN_DONE rc=0' } else { "RUN_FAILED rc=$rc" }) | Set-Content $marker
} catch {
    "RUN_FAILED $_" | Set-Content $marker
} finally {
    Exit-GpuLock
}
Get-Content $marker
