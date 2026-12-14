# Hold or release bench\GPU_BUSY by hand (for GPU work not run through a script).
# usage: pwsh -File gpu_lock.ps1 -Status
#        pwsh -File gpu_lock.ps1 -Acquire -Owner <who> -What <desc>   # fails if busy; pid=0, never treated as stale
#        pwsh -File gpu_lock.ps1 -Release -Owner <who>                # only removes a lock with the same owner
# Scripts should use Enter-GpuLock / Exit-GpuLock from common.ps1 (or run_locked.ps1) instead.
param([switch]$Status, [switch]$Acquire, [switch]$Release, [string]$Owner = '', [string]$What = '')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$h = Read-GpuLock
if ($Acquire) {
    if (!$Owner) { throw '-Owner is required' }
    Enter-GpuLock -Owner $Owner -What $What -HolderPid 0
    "GPU_LOCK_ACQUIRED owner=$Owner"
} elseif ($Release) {
    if (!$h) { 'GPU_LOCK_FREE (nothing to release)'; exit 0 }
    if ($h.owner -ne $Owner) { throw "GPU_BUSY belongs to '$(if ($h.legacy) { $h.legacy.Trim() } else { $h.owner })', not '$Owner'; not removed" }
    # 手動釋放也走 Exit-GpuLock：它會在互斥鎖內重讀 token 再刪，避免與接手／新建交錯。
    $script:GpuLockToken = $h.token
    $script:GpuLockMine = $true
    Exit-GpuLock
    if (Test-Path -LiteralPath $script:GpuLockPath) { throw "GPU_LOCK_RELEASE_FAILED: 互斥鎖忙碌或鎖檔仍在，保留 lock 以便重試" }
    "GPU_LOCK_RELEASED owner=$Owner"
} else {
    $procs = (Get-Process -Name $script:GpuProcs -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Name)($($_.Id))" }) -join ', '
    if (!$h) { "GPU_LOCK_FREE; GPU processes: $(if ($procs) { $procs } else { 'none' })" }
    elseif ($h.legacy) { "GPU_LOCK_HELD legacy: $($h.legacy.Trim()); GPU processes: $procs" }
    else { "GPU_LOCK_HELD owner=$($h.owner) pid=$($h.pid) since=$($h.since) stale=$(Test-GpuLockStale $h) what=$($h.what); GPU processes: $procs" }
}
