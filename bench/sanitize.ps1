# CUDA Compute Sanitizer wrapper for test-backend-ops (issue #76). Not part of regress.ps1: run it by hand when a change
# touches ggml-cuda kernels. It takes the GPU lock, runs one test-backend-ops selection under the chosen sanitizer tool,
# writes <out>\<tool>.log plus summary.txt, and ends with SANITIZE_PASS or SANITIZE_FAIL.
# usage: pwsh -File DenseX\bench\sanitize.ps1 -Tool memcheck -Op SET_ROWS -Pattern 'ne=\[1,8,1,3\]'
#        -Tool memcheck|racecheck|initcheck|synccheck   sanitizer tool
#        -Op <list>       test-backend-ops -o value (default: the regress fast-tier op list)
#        -Pattern <regex> test-backend-ops -p value (default: the regress fast-tier filter, n=8400000 excluded)
#        -Name <build>    build directory under DenseX\build (default sm86; use a debug build name for -lineinfo)
#        -TimeoutSec <n>  kill the run after n seconds (0 = no limit); a timeout is a SANITIZE_FAIL
#        -Full            use every case except n=8400000 as the Pattern
#        -SanArgs <s>     extra compute-sanitizer flags placed before the exe (e.g. '--print-limit 0 --leak-check full')
#        -ParseLog <f>    no GPU run: re-parse an existing sanitizer log with the same code and print the numbers
param(
    [ValidateSet('memcheck', 'racecheck', 'initcheck', 'synccheck')][string]$Tool,
    [string]$Op = 'MUL_MAT,FLASH_ATTN_EXT,GATED_DELTA_NET,GATED_DELTA_NET_DEFERRED,SET_ROWS,GET_ROWS,CPY,SSM_CONV,RMS_NORM',
    [string]$Pattern = '',
    [string]$Name = 'sm86',
    [int]$TimeoutSec = 0,
    [switch]$Full,
    [string]$SanArgs = '',
    [string]$ParseLog = ''
)
$b    = $PSScriptRoot
$dx   = Split-Path $b
$san  = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\compute-sanitizer\compute-sanitizer.exe'

# Reads one sanitizer log. Two traps (#76):
#  - more errors than --print-limit adds a second line "ERROR SUMMARY: 124 errors were not printed"; that number is NOT
#    the total (the total was being reported as 124 instead of 224), so lines containing "were not printed" are skipped.
#  - racecheck prints "RACECHECK SUMMARY: N hazards displayed (M errors, W warnings)" and no ERROR SUMMARY at all.
function Read-SanLog([string]$LogPath, [string]$ErrPath = '') {
    $txt = if (Test-Path $LogPath) { (Get-Content $LogPath -ErrorAction SilentlyContinue) -join "`n" } else { '' }
    $err = if ($ErrPath -and (Test-Path $ErrPath)) { (Get-Content $ErrPath -ErrorAction SilentlyContinue) -join "`n" } else { '' }
    $all = $txt + "`n" + $err
    $lines = $all -split "`n"
    $esum = @($lines | Where-Object { $_ -match 'ERROR SUMMARY:' -and $_ -notmatch 'were not printed' })
    $rsum = @($lines | Where-Object { $_ -match 'RACECHECK SUMMARY:' -and $_ -notmatch 'were not printed' })
    $errs = -1
    if ($esum.Count) { $errs = [int]([regex]::Match($esum[-1], 'ERROR SUMMARY:\s*(\d+)\s*errors?').Groups[1].Value) }
    elseif ($rsum.Count) { $errs = [int]([regex]::Match($rsum[-1], 'RACECHECK SUMMARY:\s*\d+\s*hazards? displayed \((\d+) errors').Groups[1].Value) }
    $kinds = @([regex]::Matches($all, '=========\s+(Invalid|Misaligned|OutOfBounds|Uninitialized|Race|Barrier|ThreadDivergence|Potential)\w*') |
               ForEach-Object { $_.Groups[1].Value } | Group-Object | ForEach-Object { "$($_.Name)=$($_.Count)" })
    $kernels = @([regex]::Matches($all, '=========\s+at (.*?)(\+0x|\()') | ForEach-Object { $_.Groups[1].Value.Trim() } |
                 Sort-Object -Unique | Select-Object -First 10)
    $tline = [regex]::Match($all, '(\d+)/(\d+) tests passed')
    $first = ($lines | Select-String -Pattern '========= (Invalid|Misaligned|OutOfBounds|Uninitialized|Race|Barrier|ThreadDivergence)' | Select-Object -First 1)
    return [pscustomobject]@{
        errors        = $errs
        summaryLine   = $(if ($esum.Count) { $esum[-1].Trim() } elseif ($rsum.Count) { $rsum[-1].Trim() } else { '' })
        notPrinted    = @($lines | Where-Object { $_ -match 'were not printed' }).Count
        kinds         = $kinds
        kernels       = $kernels
        tests         = $(if ($tline.Success) { $tline.Value } else { 'no test summary' })
        casesOk       = ($tline.Success -and ($tline.Groups[1].Value -eq $tline.Groups[2].Value) -and ([int]$tline.Groups[2].Value -gt 0))
        first         = $(if ($first) { $first.Line.Trim() } else { '' })
    }
}

if ($ParseLog) {
    $r = Read-SanLog $ParseLog
    "log: $ParseLog"
    "summary line: $($r.summaryLine)"
    "sanitizer errors (total): $($r.errors)"
    "'were not printed' notice lines: $($r.notPrinted)"
    "printed blocks by kind: $($r.kinds -join ', ')"
    "kernels: $($r.kernels -join ' | ')"
    "test-backend-ops: $($r.tests)"
    if ($r.first) { "first error: $($r.first)" }
    if ($r.errors -eq 0 -and $r.casesOk) { 'PARSE_RESULT_PASS' } else { 'PARSE_RESULT_FAIL' }
    exit $(if ($r.errors -eq 0 -and $r.casesOk) { 0 } else { 1 })
}
if (!$Tool) { throw '-Tool is required unless -ParseLog is used' }

. "$PSScriptRoot\common.ps1"
$exe  = "$dx\build\$Name\bin\test-backend-ops.exe"
$tag  = Get-Date -Format 'MMdd-HHmmss'
$out  = Join-Path $b "results\sanitize\$tag-$Tool"
New-Item -ItemType Directory -Force $out | Out-Null
$sum  = Join-Path $out 'summary.txt'
function S($m) { "$(Get-Date -Format HH:mm:ss) $m" | Tee-Object -Append -FilePath $sum }

# Regress fast tier (#70/regress.ps1:64-70), copied verbatim so this script never diverges from the safety net.
$fastFilter = '^(?!.*n=8400000)(type=[^,]+,(head_count|ne=|ne_a=)|head_count_k=|hsk=256,.*sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,.*type_K=(f16|q4_0|q8_0),type_V=(f16|q4_0|q8_0)|type_a=(f32|f16|bf16|q4_0|q8_0|q2_K|q4_K|q6_K|iq1_s|iq1_m|iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|iq4_xs),|type_src=(f32|f16),type_dst=(f32|f16|bf16|q4_0|q8_0),type_idx=|type_src=(f32|f16|bf16|q4_0|q8_0|i32),type_dst=(f32|f16|bf16|q4_0|q8_0|i32),ne_src=|type=(f32|bf16|q4_0|q8_0|q2_K|q4_K|q6_K|iq1_s|iq1_m|iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|iq4_xs|i32),n=)'
$fullFilter = '^(?!.*n=8400000).*'
if (!$Pattern) { $Pattern = if ($Full) { $fullFilter } else { $fastFilter } }

# Only this run's own processes may be stopped (Codex review R6, #76): the first version killed every process whose
# name is test-backend-ops, which would also take out another agent's run.
function Get-ChildPid([int]$RootPid) {
    $all = @(Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId -ErrorAction SilentlyContinue)
    $kids = @{}
    foreach ($q in $all) {
        if (!$kids.ContainsKey([int]$q.ParentProcessId)) { $kids[[int]$q.ParentProcessId] = @() }
        $kids[[int]$q.ParentProcessId] += [int]$q.ProcessId
    }
    $seen = New-Object System.Collections.Generic.List[int]
    $queue = New-Object System.Collections.Generic.Queue[int]
    $queue.Enqueue($RootPid)
    while ($queue.Count) {
        $cur = $queue.Dequeue()
        if (!$kids.ContainsKey($cur)) { continue }
        foreach ($c in $kids[$cur]) { if (!$seen.Contains($c)) { $seen.Add($c); $queue.Enqueue($c) } }
    }
    return $seen
}
function Stop-OurTree([int]$RootPid, [string]$Why) {
    $tree = @(Get-ChildPid $RootPid)
    if ($tree.Count) { S "stopping $($tree.Count) child process(es) of pid $RootPid ($Why): $($tree -join ', ')" }
    else { S "stopping pid $RootPid ($Why); it has no child processes" }
    foreach ($id in ($tree | Sort-Object -Descending)) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
    Stop-Process -Id $RootPid -Force -ErrorAction SilentlyContinue
    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $deadline) {
        $alive = @(@($tree) + $RootPid | Where-Object { $null -ne (Get-Process -Id $_ -ErrorAction SilentlyContinue) })
        if (!$alive.Count) { S 'process tree gone (waited <=60 s)'; return }
        Start-Sleep -Milliseconds 250
    }
    S "WARNING: still alive after 60 s: $($alive -join ', ')"
}

$ok = $false
$res = $null; $rcSan = $null; $timedOut = $false; $p = $null
$log = Join-Path $out "$Tool.log"
try {
    if (!(Test-Path $exe)) { throw "missing $exe (build it with DenseX\build.ps1 -Target test-backend-ops -Tests -Name $Name)" }
    if (!(Test-Path $san)) { throw "missing $san" }
    Enter-GpuLock -Owner "sanitize.ps1 $Tool" -What "compute-sanitizer $Tool on $Op" -Wait
    Write-Provenance $out $exe
    S "tool=$Tool op=$Op exe=$exe"
    S "sanitizer=$((& $san --version 2>&1 | Select-String 'Version').Line) sha16=$((Get-FileHash $exe).Hash.Substring(0,16))"
    $a = @('--tool', $Tool, '--target-processes', 'all', '--error-exitcode', '1')
    if ($SanArgs) { $a += $SanArgs.Split(' ') }
    $a += @($exe, 'test', '-b', 'CUDA0', '-o', $Op, '-p', $Pattern)
    S "cmd: $san $($a -join ' ')"
    $t0 = Get-Date
    # Start-Process so a hung run can be killed; output goes to the log file directly.
    $p = Start-Process -PassThru -NoNewWindow -FilePath $san -ArgumentList ($a | ForEach-Object { '"' + ($_ -replace '"', '""') + '"' }) `
                       -RedirectStandardOutput $log -RedirectStandardError "$out\$Tool.err.log"
    if ($TimeoutSec -gt 0) {
        if (!$p.WaitForExit($TimeoutSec * 1000)) {
            $timedOut = $true
            Stop-OurTree $p.Id "timeout after $TimeoutSec s"
        }
    } else { $p.WaitForExit() }
    $rcSan = $p.ExitCode
    $secs = [int]((Get-Date) - $t0).TotalSeconds

    $res = Read-SanLog $log "$out\$Tool.err.log"
    S ("ran {0:0}s rc_sanitizer={1} timed_out={2}" -f $secs, $rcSan, $timedOut)
    S "test-backend-ops: $($res.tests)"
    S "sanitizer errors: $(if ($res.errors -ge 0) { $res.errors } else { 'none reported' })  [total from: $(if ($res.summaryLine) { $res.summaryLine } else { 'no summary line' })]"
    if ($res.notPrinted) { S "note: log also had 'were not printed' notice(s) ($($res.notPrinted)) - ignored by design" }
    if ($res.kinds.Count) { S "printed blocks: $($res.kinds -join ', ')" }
    if ($res.kernels.Count) { S "kernel(s): $($res.kernels -join ' | ')" }
    if ($res.first) { S "first error: $($res.first)" }
    if ($res.errors -lt 0) { S 'no sanitizer summary line found: cannot verify (treated as FAIL)' }
    $ok = ($res.errors -eq 0) -and $res.casesOk -and !$timedOut -and ($rcSan -eq 0)
} catch {
    S "ERROR $_"
    if (!$res) { S 'test-backend-ops: no run' }
} finally {
    # a failure path elsewhere must not leave the sanitizer or the test running while the lock is released
    if ($p -and !$p.HasExited) { try { Stop-OurTree $p.Id 'cleanup' } catch { S "cleanup error: $_" } }
    Exit-GpuLock
    S "log: $log"
    S $(if ($ok) { 'SANITIZE_PASS' } else { 'SANITIZE_FAIL' })
}
if ($ok) { exit 0 } else { exit 1 }
