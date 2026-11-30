param(
    [Parameter(Mandatory)][string]$JobName,
    [Parameter(Mandatory)][int]$HolderPid,
    [Parameter(Mandatory)][string]$LockPath,
    [Parameter(Mandatory)][string]$Token
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\gpu_lock_job.ps1"

# 監看者在 Job 外保留 handle；父程序退出也不會遺失程序樹。
$jobHandle = [DenseX.GpuLockJob]::Attach($JobName, $HolderPid)
$ready = [Threading.EventWaitHandle]::OpenExisting("$JobName-ready")
$ready.Set() | Out-Null
$ready.Dispose()
while ([DenseX.GpuLockJob]::ActiveProcesses($JobName) -gt 0) {
    Start-Sleep -Milliseconds 200
}

# 僅在整棵程序樹已結束後留下完成證據；監看者意外退出不會觸發接手。
try {
    $stream = [IO.File]::Open($LockPath, 'Open', 'ReadWrite', 'None')
} catch [IO.FileNotFoundException] {
    exit 0
}
try {
    $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8, $true, 1024, $true)
    $content = $reader.ReadToEnd()
    $reader.Dispose()
    if (($content -split "`n") -contains "token=$Token") {
        $writer = [IO.StreamWriter]::new($stream, [Text.UTF8Encoding]::new($false), 1024, $true)
        $writer.Write("job_done=$Token`n")
        $writer.Dispose()
    }
} finally {
    $stream.Dispose()
}
