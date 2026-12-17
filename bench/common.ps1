# Shared helpers for DenseX measurement scripts (2026-11-11, SPEC measurement protocol "traceability").
# Dot-source it:  . "$PSScriptRoot\common.ps1"
#
# Write-Provenance <outDir> <exe...>: writes <outDir>\provenance.txt with each exe's SHA256 and the BUILD_INFO.txt line
#   (commit + uncommitted-diff hash) that produced it. Fails if an exe matches no recorded build (rebuilt outside
#   build.ps1, or by an older build.ps1), so results cannot silently come from an unknown binary.
# Start-GpuLog <outDir> / Stop-GpuLog: samples SM clock, temperature, power, utilization and memory every 5 s into
#   <outDir>\gpu_clock.csv, one appended line per sample (nvidia-smi -f buffers and loses short runs when killed).

function Write-Provenance([string]$OutDir, [string[]]$Exe) {
    $p = Join-Path $OutDir 'provenance.txt'
    "$(Get-Date -Format s) host=$env:COMPUTERNAME" | Set-Content $p
    foreach ($e in $Exe) {
        $sha = (Get-FileHash $e).Hash.Substring(0, 16)
        $info = Join-Path (Split-Path (Split-Path $e)) 'BUILD_INFO.txt'
        $rec = if (Test-Path $info) { Get-Content $info | Where-Object { $_ -match "exe_sha256=$sha" } | Select-Object -Last 1 }
        if (!$rec) { throw "no BUILD_INFO record for $e (sha256 $sha); rebuild it with DenseX\build.ps1" }
        "$e exe_sha256=$sha <- $rec" | Add-Content $p
    }
}

function Start-GpuLog([string]$OutDir) {
    $csv = Join-Path $OutDir 'gpu_clock.csv'
    $script:GpuLog = Start-Job -ArgumentList $csv {
        param($csv)
        'timestamp, clocks.sm [MHz], temperature.gpu, power.draw [W], utilization.gpu [%], memory.used [MiB]' | Set-Content $csv
        while ($true) {
            nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv,noheader | Add-Content $csv
            Start-Sleep 5
        }
    }
}

function Stop-GpuLog {
    if ($script:GpuLog) { Stop-Job $script:GpuLog; Remove-Job $script:GpuLog; $script:GpuLog = $null }
}

# GPU_BUSY 以 key=value 記錄 owner、pid、token、since、what、job、job_done。
# Enter-GpuLock 使用 CreateNew 原子建立鎖；-Wait 每 20 秒重試，否則忙碌時拋錯。
# 自動接手須確認 Job 內整棵程序樹已結束；pid=0 的手動鎖不自動接手。
# 子程序繼承 DENSEX_GPU_LOCK_TOKEN，相同 token 的重入由原持有人負責釋鎖。
# Exit-GpuLock 只釋放自己的鎖；子孫仍存活時保留鎖。
# 過期接手：判斷過期與移除之間有時間差，兩個等待者可能同時看到同一個過期鎖，
# 先拿到系統級互斥鎖再重讀鎖檔；token 已變（別人剛接手）就不刪。互斥鎖只在讀取／刪除與
# CreateNew 之間持有，建立本身的原子性仍靠 CreateNew。釋放與接手都要在拿到互斥鎖後才動
# 鎖檔；拿不到就保留所有權狀態，交給下一次呼叫重試。
$script:GpuLockPath = Join-Path $PSScriptRoot 'GPU_BUSY'
$script:GpuLockMutexName = 'Global\DenseX-GpuLock-File'
$script:GpuLockMutexWaitMs = 30000
$script:GpuLockWatchReadyMs = 20000
$script:GpuLockWatchScript = Join-Path $PSScriptRoot 'gpu_lock_watch.ps1'
$script:GpuLockRetrySeconds = 20
$script:GpuProcs = 'llama-server', 'llama-perplexity', 'llama-cli', 'llama-bench', 'test-backend-ops', 'tbo_*', 'ppl_*', 'server_*'
# DenseX: 磁碟容量閘門，保留 60 GiB 可用空間。
# 正式門檻固定 60；測試 dot-source 後可改 $script:GpuDiskReserveGiB 注入比較值。
$script:GpuDiskReserveGiB = 60
$script:GpuLockDir = $PSScriptRoot

if (-not ('DenseXDiskSpace' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
public static class DenseXDiskSpace {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetDiskFreeSpaceExW(string directory, out ulong freeAvailable, out ulong total, out ulong totalFree);
    public static long FreeBytes(string path) {
        ulong freeAvailable, total, totalFree;
        if (!GetDiskFreeSpaceExW(path, out freeAvailable, out total, out totalFree)) {
            throw new Win32Exception(Marshal.GetLastWin32Error());
        }
        return (long)freeAvailable;
    }
}
'@
}

function Get-DiskGatePaths {
    $paths = @($script:GpuLockDir, $DenseXResultsDir)
    if ($env:DENSEX_DISK_GATE_PATHS) {
        $paths += @($env:DENSEX_DISK_GATE_PATHS -split ';' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    }
    return $paths
}

function Resolve-DiskGateProbePath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    $probe = $full
    while (!(Test-Path -LiteralPath $probe)) {
        $parent = Split-Path -Path $probe -Parent
        if (!$parent -or $parent -eq $probe) { break }
        $probe = $parent
    }
    if (!(Test-Path -LiteralPath $probe)) {
        throw "[disk-gate] 無法查詢磁碟空間：$Path"
    }
    $item = Get-Item -LiteralPath $probe -ErrorAction SilentlyContinue
    if ($item -and !$item.PSIsContainer) {
        $parent = Split-Path -Path $probe -Parent
        if (!$parent) { throw "[disk-gate] 無法查詢磁碟空間：$Path" }
        $probe = $parent
    }
    return $probe
}

function Get-DiskGateFreeGiB([string]$Path) {
    $probe = Resolve-DiskGateProbePath $Path
    try {
        $bytes = [DenseXDiskSpace]::FreeBytes($probe)
    } catch {
        throw "[disk-gate] 無法查詢磁碟空間：$Path（$($_.Exception.Message)）"
    }
    return $bytes / 1GB
}

function Assert-DiskReserve {
    $checked = @{}
    foreach ($path in (Get-DiskGatePaths)) {
        $probe = Resolve-DiskGateProbePath $path
        $key = $probe.ToLowerInvariant()
        if ($checked.ContainsKey($key)) { continue }
        $checked[$key] = $true
        $free = Get-DiskGateFreeGiB $path
        if ($free -lt $script:GpuDiskReserveGiB) {
            $freeText = $free.ToString('0.00', [Globalization.CultureInfo]::InvariantCulture)
            throw "[disk-gate] $path 可用 $freeText GiB，需保留 60 GiB；請先清理磁碟空間"
        }
    }
}

function Read-GpuLock {
    if (!(Test-Path $script:GpuLockPath)) { return $null }
    $h = @{}
    foreach ($l in (Get-Content $script:GpuLockPath -ErrorAction SilentlyContinue)) { if ($l -match '^(\w+)=(.*)$') { $h[$Matches[1]] = $Matches[2] } }
    if (!$h.owner) { $h.legacy = (Get-Content $script:GpuLockPath -Raw -ErrorAction SilentlyContinue) }   # old free-text lock from an older script
    return $h
}

function Enter-GpuLockMutex {
    $m = [Threading.Mutex]::new($false, $script:GpuLockMutexName)
    $owned = $false
    try {
        # 前一個持有人被強制結束時會留下被放棄的互斥鎖；仍算取得。
        try { $owned = $m.WaitOne([int]$script:GpuLockMutexWaitMs) } catch [Threading.AbandonedMutexException] { $owned = $true }
    } catch {
        $m.Dispose(); throw
    }
    return [pscustomobject]@{ Mutex = $m; Owned = $owned }
}

function Exit-GpuLockMutex($h) {
    if (!$h) { return }
    if ($h.Owned) { try { $h.Mutex.ReleaseMutex() } catch { } }
    $h.Mutex.Dispose()
}

function Remove-StaleGpuLock($Expected) {
    # 只有「現在讀到的鎖仍與判斷過期時同一個 token」才刪；回傳是否真的刪掉。
    $mh = Enter-GpuLockMutex
    try {
        if (!$mh.Owned) { Write-Warning 'GPU 鎖互斥鎖取得逾時，這次不接手'; return $false }
        try { $now = Read-GpuLock } catch { Write-Warning "讀取 GPU_BUSY 失敗，這次不接手：$($_.Exception.Message)"; return $false }
        if (!$now -or $now.token -ne $Expected.token) { return $false }
        try {
            Remove-Item -LiteralPath $script:GpuLockPath -ErrorAction Stop
        } catch {
            Write-Warning "移除過期 GPU_BUSY 失敗：$($_.Exception.Message)"
            return $false
        }
        return !(Test-Path -LiteralPath $script:GpuLockPath)
    } finally {
        Exit-GpuLockMutex $mh
    }
}

function Test-GpuLockStale($h) {
    if ($h.legacy -or !$h.pid -or $h.pid -eq '0') { return $false }
    # 舊鎖沒有程序樹紀錄，無法排除孤兒程序，須由持有人確認後手動釋放。
    if (!$h.job) { return $false }
    if ($h.job_done -and $h.job_done -eq $h.token) { return $true }
    . "$PSScriptRoot\gpu_lock_job.ps1"
    return [DenseX.GpuLockJob]::ActiveProcesses($h.job) -eq 0
}

function Enter-GpuLock([string]$Owner, [string]$What = '', [switch]$Wait, [int]$HolderPid = $PID) {
    $script:GpuLockMine = $false
    while ($true) {
        $h = Read-GpuLock
        if ($h -and $env:DENSEX_GPU_LOCK_TOKEN -and $h.token -eq $env:DENSEX_GPU_LOCK_TOKEN) { return }   # parent holds it
        Assert-DiskReserve
        if ($h -and (Test-GpuLockStale $h)) {
            Write-Warning "GPU_BUSY held by $($h.owner) (pid $($h.pid)) is stale; taking it over only if it is still the same lock"
            if (!(Remove-StaleGpuLock $h)) {
                $now = Read-GpuLock
                if (!$now -or $now.token -ne $h.token) { continue }   # 別人先接手或鎖已消失：立刻重讀
                # 同一個過期鎖一直刪不掉（權限、檔案被佔用）：不能原地忙等。
                if (!$Wait) { throw "GPU_BUSY is stale but could not be removed ($($h.owner))" }
                Start-Sleep $script:GpuLockRetrySeconds
                continue
            }
            $h = $null
        }
        $busy = $h -or (Get-Process -Name $script:GpuProcs -ErrorAction SilentlyContinue)
        if (!$busy) {
            $token = [guid]::NewGuid().ToString('N').Substring(0, 12)
            $mh = Enter-GpuLockMutex
            try {
                if (!$mh.Owned) { throw 'GPU 鎖的檔案互斥鎖取得逾時' }
                $again = Read-GpuLock
                if ($again) { continue }
                try {
                    $fs = [IO.File]::Open($script:GpuLockPath, 'CreateNew', 'Write', 'None')
                } catch [IO.IOException] {
                    # 只有 CreateNew 的競爭需要重讀鎖；初始化錯誤直接回報。
                    if (Test-Path -LiteralPath $script:GpuLockPath) { continue }
                    throw
                }
                $w = [IO.StreamWriter]::new($fs)
                $job = ''
                $watch = $null
                try {
                    if ($HolderPid -ne 0) {
                        $job = "Global\DenseX-GpuLock-$token"
                        # 先建立 ready 事件再啟動 watcher：watcher 會 OpenExisting，先開程序會因事件還不存在而失敗。
                        $event = [Threading.EventWaitHandle]::new($false, 'ManualReset', "$job-ready")
                        try {
                            $watch = Start-Process (Join-Path $PSHOME 'pwsh.exe') -WindowStyle Hidden -PassThru -ErrorAction Stop -ArgumentList @(
                                '-NoProfile', '-File', "`"$script:GpuLockWatchScript`"",
                                '-JobName', $job, '-HolderPid', $HolderPid,
                                '-LockPath', "`"$script:GpuLockPath`"", '-Token', $token
                            )
                            $sw = [Diagnostics.Stopwatch]::StartNew()
                            while (!$event.WaitOne(100)) {
                                if ($watch.HasExited) { throw 'GPU 程序樹監看者啟動失敗' }
                                if ($sw.ElapsedMilliseconds -ge $script:GpuLockWatchReadyMs) { throw 'GPU 程序樹監看者啟動逾時' }
                            }
                        } finally {
                            $event.Dispose()
                            if ($watch) { $watch.Dispose() }
                        }
                    }
                    $w.Write("owner=$Owner`npid=$HolderPid`ntoken=$token`nsince=$(Get-Date -Format o)`nwhat=$What`njob=$job`n")
                } catch {
                    # 啟動失敗時還握著互斥鎖：把這個尚未寫入所有權的空鎖清掉，不能留下無法接手的水管。
                    if ($watch -and !$watch.HasExited) { try { Stop-Process -Id $watch.Id -Force } catch { } }
                    $w.Close()
                    Remove-Item -LiteralPath $script:GpuLockPath -ErrorAction SilentlyContinue
                    throw
                } finally {
                    $w.Close()
                }
            } finally {
                Exit-GpuLockMutex $mh
            }
            $env:DENSEX_GPU_LOCK_TOKEN = $token; $script:GpuLockToken = $token; $script:GpuLockMine = $true
            return
        }
        if (!$Wait) {
            $who = if ($h) { if ($h.legacy) { "legacy lock: $($h.legacy.Trim())" } else { "$($h.owner) since $($h.since): $($h.what)" } } else { 'a GPU process is running' }
            throw "GPU busy ($who)"
        }
        Start-Sleep $script:GpuLockRetrySeconds
    }
}

function Exit-GpuLock {
    if (!$script:GpuLockMine) { return }
    # 讀取與刪除之間可能有別的等待者接手，所以在同一個互斥鎖裡重讀再刪。
    # 拿不到互斥鎖就不動鎖檔：保留 token 與「我的鎖」狀態，讓呼叫端之後能重試。
    $mh = Enter-GpuLockMutex
    $released = $false
    try {
        if (!$mh.Owned) {
            Write-Warning 'GPU 鎖互斥鎖取得逾時；保留 GPU_BUSY 與所有權狀態，稍後可重試釋放'
            return
        }
        $h = Read-GpuLock
        if (!$h) {
            $released = $true                     # 鎖檔已不存在，沒有東西可釋放
        } elseif ($h.token -ne $script:GpuLockToken) {
            Write-Warning "GPU_BUSY now belongs to $($h.owner), not removing it"
            $released = $true                     # 所有權已不是我的
        } else {
            . "$PSScriptRoot\gpu_lock_job.ps1"
            if ($h.job -and [DenseX.GpuLockJob]::ActiveProcesses($h.job) -ne 1) {
                Write-Warning 'GPU 子程序仍在執行，保留 GPU_BUSY，待整棵程序樹結束後接手'
            } else {
                try {
                    Remove-Item -LiteralPath $script:GpuLockPath -ErrorAction Stop
                } catch {
                    Write-Warning "移除 GPU_BUSY 失敗，保留所有權狀態以便重試：$($_.Exception.Message)"
                    return
                }
                $released = !(Test-Path -LiteralPath $script:GpuLockPath)
                if (!$released) { Write-Warning 'GPU_BUSY 仍存在，保留所有權狀態以便重試' }
            }
        }
    } finally {
        Exit-GpuLockMutex $mh
    }
    if (!$released) { return }
    $script:GpuLockMine = $false
    if ($env:DENSEX_GPU_LOCK_TOKEN -eq $script:GpuLockToken) { Remove-Item Env:DENSEX_GPU_LOCK_TOKEN -ErrorAction SilentlyContinue }
}

# ---- Default GGUF for the regression harness and the measurement tools (2026-11-15, issue #72) ----
# Original Qwen3.8-27B ISTA GSQ-RCO IQ3_XXS with MTP (HF revision d562806dbafae37109975e970aae91b43e73b440,
# 10,442,827,840 bytes); replaces Swift-1.5, whose GGUF the user is deleting. Derived from this file's location so the
# tree can be moved to another root. Python tools keep their own constant next to their other ROOT-derived paths.
# 2026-12-01 (move prep): the engine tree will leave the research workspace, so the two roots are overridable:
#   DENSEX_RESEARCH_ROOT - directory holding HPLQ/, LlamaCppKVMem_Swift27B/, Ninfer... and DenseX/ (default: parent of DenseX)
#   DENSEX_MODELS_DIR    - models directory (default: <DenseX>/models; models stay on the G: SSD after the move)
$DenseXRoot = Split-Path $PSScriptRoot
# 2026-12-01 (stage 2): structure auto-detection. Old layout keeps the engine in <root>\densex; the planned D:
# layout is the repository itself (<root>\CMakeLists.txt) with bench\ next to it.
$DenseXSrc = if (Test-Path -LiteralPath (Join-Path $DenseXRoot 'densex\CMakeLists.txt') -PathType Leaf) { Join-Path $DenseXRoot 'densex' } else { $DenseXRoot }
# Results may live outside the bench tree after the move (G: densex_results); default keeps the current bench\results.
$DenseXResultsDir = if ($env:DENSEX_RESULTS_DIR) { [IO.Path]::GetFullPath($env:DENSEX_RESULTS_DIR) } else { Join-Path $PSScriptRoot 'results' }
$DenseXResearchRoot = if ($env:DENSEX_RESEARCH_ROOT) { [IO.Path]::GetFullPath($env:DENSEX_RESEARCH_ROOT) } else { Split-Path $DenseXRoot }
$DenseXModelsDir = if ($env:DENSEX_MODELS_DIR) { [IO.Path]::GetFullPath($env:DENSEX_MODELS_DIR) } else { Join-Path $DenseXRoot 'models' }
$DenseXModel = Join-Path $DenseXModelsDir 'ISTA-Qwen3.8-27B-GSQ-RCO\Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf'
# #73 (2026-11-16): the formal drafter is a separate DFlash2 draft model - single constant for every bench script,
# z-lab/Qwen3.8-27B-DFlash2-GGUF rev 2d9571f8, Q4_K_M (1,143,006,816 B, SHA256 1a25c568...db131ebd)
$DenseXDflash2 = Join-Path $DenseXModelsDir 'DFlash2-Qwen3.8-27B\Qwen3.8-27B-DFlash2-Q4_K_M.gguf'
