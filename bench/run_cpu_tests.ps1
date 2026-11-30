# Run the CPU test suite that until now nothing executed (issue #76 P0-1/P0-2): configure a CPU-only build like
# run_ctxtest.ps1, build the test targets, then ctest the suite. Not part of regress.ps1 or CI - wiring it up is
# Claude's call (see MIMO_76_CPU_TESTS_REPORT.md).
#
# Fixed per Codex review R1-R4 (docs/tasks/CODEX_76_SCRIPT_REVIEW_REPORT.md), see MIMO_76_CPU_TESTS_FIX_REPORT.md:
#   R1 junit <skipped>/notrun/disabled is never PASS; in -List mode any SKIP makes the whole run FAIL
#   R2 -List validates first: missing/empty list file -> FAIL before configure (never falls back to the full set),
#      unknown or -E-excluded names -> FAIL, names are [regex]::Escape()d, ctest gets --no-tests=error, and after
#      the run the expected (-List) set is reconciled against the junit completed set (missing/extra -> FAIL)
#   R3 -List builds ONLY the targets those tests need and any build failure is FAIL; the full set keeps
#      ninja -k 0 for inventory but lists every failed target and can no longer end PASS (CPU_TESTS_INCOMPLETE)
#   R4 exit codes: 0 = CPU_TESTS_PASS, 2 = CPU_TESTS_FAIL or CPU_TESTS_INCOMPLETE, 1 = the script itself broke
#      (summary ends CPU_TESTS_ERROR and an ERROR: line says why)
#
# usage: pwsh -File DenseX\bench\run_cpu_tests.ps1 [-Src <checkout>] [-Name sm86] [-Jobs 6] [-List <file>]
#   -Src/-Name   same convention as run_ctxtest.ps1: build dir build\cpu-tests[-<Name>], results in
#                bench\results\cpu_tests[-<Name>]\<timestamp>\
#   -List <file> run only the tests named in <file> (one per line, # comments); relative paths resolve against DenseX\
#                (never against the current directory)
#
# Excluded from ctest (-E, reasons): network / model download / GPU / python
#   test-download-model        fixture downloads tinyllamas/stories15M from HF (needs network)
#   test-llama-context-model   FIXTURES_REQUIRED test-download-model (same download)
#   test-thread-safety         same fixture, and its ARGS hardcode -ngl 99 (GPU)
#   test-gguf-model-data       fetches remote model metadata over HTTPS (LABEL model)
#   test-quant-type-selection  same (gguf-model-data + LABEL model)
#   test-jinja-py              LABEL python, needs a python interpreter
#   test-tokenizers-ggml-vocabs downloads HF vocab packs; also only registered when NOT WIN32
#   test-grammar-llguidance    not configured (LLAMA_LLGUIDANCE=OFF in this configure)
#   test-metal-graph-optimize  Apple only, not configured on Windows
#   test-llama-context/test-generate-models are NOT excluded (dummy model is generated locally, no network).
# Naming them in -List is an error (R2), not a silent skip.
#
# Output: configure.log / build.log / ctest.log / junit.xml / cdt_<name>.log (per failed test) / ctest_list.txt /
#         summary.txt - one line per test PASS|FAIL|SKIP + seconds, FAIL lines carry the first error line,
#         BUILD_FAIL lines list targets that would not build, last line is one of
#         CPU_TESTS_PASS | CPU_TESTS_FAIL | CPU_TESTS_INCOMPLETE (full set with build failures) | CPU_TESTS_ERROR.
param([string]$Src = '', [string]$Name = 'sm86', [int]$Jobs = 6, [string]$List = '')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"

$b   = $PSScriptRoot
$dx  = Split-Path $b
$src = if ($Src) { $Src } else { $DenseXSrc }
$sfx = if ($Name -ne 'sm86') { "-$Name" } else { '' }
$build = Join-Path $dx "build\cpu-tests$sfx"
$stamp = Get-Date -Format 'MMdd-HHmmss'
$out = Join-Path $DenseXResultsDir "cpu_tests$sfx\$stamp"
# two runs starting in the same second must not share a results dir (found while verifying R1-R4: back-to-back
# runs both wrote into ...\1116-101909). Keep the stamp, add a counter for collisions.
$dup = 0
while (Test-Path $out) { $dup++; $out = Join-Path $DenseXResultsDir "cpu_tests$sfx\$stamp-$dup" }
New-Item -ItemType Directory -Force $out | Out-Null
$sum = Join-Path $out 'summary.txt'
function S($m) { "$(Get-Date -Format HH:mm:ss) $m" | Tee-Object -Append -FilePath $sum }
# R4: marker + exit code pairs. 2 is reserved for "ran but not green", 1 for "script broke".
function FailResult([string]$why, [int]$code) { S $why; S 'CPU_TESTS_FAIL'; exit $code }

$listMode = [bool]$List
S "cpu tests $stamp src=$src build=$build jobs=$Jobs list=$(if ($listMode) { $List } else { '(full set)' })"

# ---- R2 stage 0: list file sanity BEFORE lock/configure, so a bad list can never fall back to the full set
if ($listMode) {
    if (-not [IO.Path]::IsPathRooted($List)) { $List = Join-Path $dx $List }   # DenseX-relative, never CWD
    if (!(Test-Path $List)) { FailResult "FAIL list file not found: $List" 2 }
    $want = @(Get-Content $List | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith('#') })
    if ($want.Count -eq 0) { FailResult 'FAIL list is empty (0 test names after comments) - refusing to run the full set' 2 }
    S "list: $($want.Count) tests from $((Get-Item $List).FullName)"
} else { $want = @() }

$exclude = 'test-download-model|test-llama-context-model|test-thread-safety|test-gguf-model-data|test-quant-type-selection|test-jinja-py|test-tokenizers-ggml-vocabs|test-grammar-llguidance|test-metal-graph-optimize'

# R3: test name -> build target (only needed in -List mode; the full set builds everything anyway)
function Get-BuildTargets([string[]]$names) {
    $seen = @{}
    foreach ($n in $names) {
        $t = if     ($n -like 'test-tokenizer-0-*')  { 'test-tokenizer-0' }
             elseif ($n -like 'test-tokenizer-1-*')  { 'test-tokenizer-1-spm' }
             elseif ($n -eq 'test-generate-models')  { 'test-llama-archs' }
             elseif ($n -eq 'test-jinja-py')         { 'test-jinja' }
             else { $n }
        $seen[$t] = $true
    }
    return @($seen.Keys)
}

# R3 evidence helper: first real compiler/linker error after each "FAILED: [code=N] <target>" line of build.log
function Get-BuildFailures([string]$logPath) {
    $lines = @(Get-Content $logPath -ErrorAction SilentlyContinue)
    $fails = @()
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^FAILED: \[code=\d+\] (\S+)') {
            $raw = $Matches[1]
            # ninja names compile steps tests/CMakeFiles/test-chat.dir/test-chat.cpp.obj - keep the target part
            $tgt = if ($raw -match 'CMakeFiles[\\/]([^\\/]+)\.dir') { $Matches[1] } else { $raw }
            $err = ''
            for ($j = $i + 1; $j -lt [Math]::Min($i + 8, $lines.Count); $j++) {
                if ($lines[$j] -match '(?i)fatal error|error LNK|unresolved external|cannot find|No such file') { $err = $lines[$j].Trim(); break }
            }
            $fails += [pscustomobject]@{ target = $tgt; err = $err }
        }
    }
    return $fails
}

$rc = 1
$t0 = Get-Date
try {
    # takes the lock first: a build saturates the CPU and would perturb someone else's measurement
    Enter-GpuLock -Owner 'run_cpu_tests.ps1' -What "cpu tests $stamp ($Name)" -Wait

    # VS environment (same as run_ctxtest.ps1)
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs = & $vswhere -version '[17.0,18.0)' -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$env:VSCMD_VER) {
        & (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
    }
    $ctest = (Get-Command ctest -ErrorAction SilentlyContinue).Source
    if (!$ctest) { $ctest = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe' }
    if (!(Test-Path $ctest)) { throw "ctest not found (tried PATH and $vs)" }

    # header deps guard: a console code page change makes Ninja drop header deps (see cl-deps-guard.ps1)
    . (Join-Path $src 'scripts\densex\cl-deps-guard.ps1'); Assert-ClDepsPrefix $build

    # CPU-only configure, run_ctxtest.ps1 flags + FETCHCONTENT_FULLY_DISCONNECTED=ON (no network)
    cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe `
        -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_COMMON=ON `
        -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF `
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_LLGUIDANCE=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON `
        *> (Join-Path $out 'configure.log')
    if ($LASTEXITCODE) { S "ERROR configure rc=$LASTEXITCODE (see configure.log)"; S 'CPU_TESTS_ERROR'; exit 1 }
    S "configure OK ($(Get-Date -Format HH:mm:ss))"

    # registered tests (ctest -N lists them without running)
    $listing = & $ctest --test-dir $build -N 2>&1 | Out-String
    $listing | Set-Content (Join-Path $out 'ctest_list.txt')
    $registered = @([regex]::Matches($listing, 'Test\s+#\d+:\s+(\S+)') | ForEach-Object { $_.Groups[1].Value })
    if (!$registered) { S 'ERROR no tests registered (see ctest_list.txt)'; S 'CPU_TESTS_ERROR'; exit 1 }
    S "registered tests: $($registered.Count)"

    # ---- R2 stage 1: every listed name must exist and must not be on the -E exclusion list
    $bad = @()
    if ($listMode) {
        foreach ($n in $want) {
            if ($n -notmatch '^test-[A-Za-z0-9_+.-]+$') { $bad += "$n (not a test-shaped name)"; continue }
            if ($n -notin $registered)                   { $bad += "$n (not registered in this configure)" }
            elseif ($n -match "^($exclude)$")            { $bad += "$n (on the -E exclusion list: network/model/GPU/python/platform)" }
        }
        if ($bad.Count) {
            foreach ($m in $bad) { S "FAIL list entry rejected: $m" }
            FailResult "FAIL $($bad.Count) of $($want.Count) list entries are unusable - not building or running anything" 2
        }
        S 'list validation OK (all names registered and runnable)'
    }

    # ---- R3 build
    $buildFailures = @()
    if ($listMode) {
        # only the targets these tests need; per target so the failure is attributable; any failure => FAIL
        $targets = Get-BuildTargets $want
        S "build targets for list: $($targets -join ', ')"
        $buildLog = Join-Path $out 'build.log'
        $first = $true
        foreach ($t in $targets) {
            if ($first) { cmake --build $build --parallel $Jobs --target $t *> $buildLog; $first = $false }
            else        { cmake --build $build --parallel $Jobs --target $t *>> $buildLog }
            if ($LASTEXITCODE) {
                $detail = "cmake --build rc=$LASTEXITCODE"
                $errline = @(Get-Content $buildLog | Where-Object { $_ -match '(?i)fatal error|error LNK|unresolved external|cannot find|No such file|unknown target' } | Select-Object -Last 1)
                if ($errline) { $detail += ' | ' + $errline[0].Trim() }
                $buildFailures += [pscustomobject]@{ target = $t; err = $detail }
            }
        }
        if ($buildFailures.Count) {
            foreach ($f in $buildFailures) { S "BUILD_FAIL $($f.target)  $($f.err)" }
            FailResult "FAIL $($buildFailures.Count) build target(s) failed in -List mode" 2
        }
        S "build OK for $($targets.Count) target(s) ($(Get-Date -Format HH:mm:ss))"
    } else {
        # full set: keep going past link failures so one missing target does not abort the inventory (ninja -k 0)
        cmake --build $build --parallel $Jobs -- -k 0 *> (Join-Path $out 'build.log')
        $buildRc = $LASTEXITCODE
        $buildFailures = @(Get-BuildFailures (Join-Path $out 'build.log'))
        foreach ($f in $buildFailures) { S "BUILD_FAIL $($f.target)$(if ($f.err) { ' | ' + $f.err })" }
        S "build rc=$buildRc failed_targets=$($buildFailures.Count) ($(Get-Date -Format HH:mm:ss))"
    }

    # ---- ctest: --no-tests=error so a filter that matches nothing can never look green (R2)
    $junitFile = Join-Path $out 'junit.xml'
    $ct = @('--test-dir', $build, '--output-on-failure', '--timeout', '300', '-j', "$Jobs",
            '-E', $exclude, '--no-tests=error', '--output-junit', $junitFile)
    if ($listMode) {
        # R2: every name escaped individually so regex metacharacters cannot select extra tests
        $pattern = '^(' + (($want | ForEach-Object { [regex]::Escape($_) }) -join '|') + ')$'
        $ct += @('-R', $pattern)
        S "ctest filter: $pattern"
    }
    & $ctest @ct *> (Join-Path $out 'ctest.log')
    $ctestRc = $LASTEXITCODE
    S "ctest rc=$ctestRc ($(Get-Date -Format HH:mm:ss))"

    # ---- parse: junit.xml for status+seconds (R1: skipped/error are not PASS)
    $cases = @()
    if (Test-Path $junitFile) {
        [xml]$x = Get-Content $junitFile
        foreach ($tc in $x.SelectNodes('//testcase')) {
            # ctest: failure -> <failure>, NOT_RUN/disabled -> <skipped status=...>, also honour <error>
            $sk = $tc.SelectSingleNode('skipped')
            $fl = $tc.SelectSingleNode('failure')
            $er = $tc.SelectSingleNode('error')
            $cases += [pscustomobject]@{ name = $tc.name; time = [double]$tc.time
                                         failed = ($null -ne $fl -or $null -ne $er)
                                         skipped = ($null -ne $sk)
                                         skipmsg = $(if ($sk) { $sk.GetAttribute('message') } else { '' }) }
        }
    }
    if (!$cases) {
        foreach ($m in [regex]::Matches((Get-Content (Join-Path $out 'ctest.log') -Raw), '(?m)^\s*\d+/\d+\s+Test\s+#\d+:\s+(\S+)\s+.*?(Passed|Failed|Timeout|\*\*\*Not Run)\s+([\d.]+)')) {
            $cases += [pscustomobject]@{ name = $m.Groups[1].Value; time = [double]$m.Groups[3].Value
                                         failed = ($m.Groups[2].Value -ne 'Passed'); skipped = ($false); skipmsg = '' }
        }
    }
    $inList = @{}
    if ($listMode) { $want | ForEach-Object { $inList[$_] = $true } }

    $pass = 0; $fail = 0; $skip = 0
    S ('{0,-7} {1,-38} {2,8}  {3}' -f 'RESULT', 'TEST', 'SECONDS', 'NOTE')
    foreach ($c in $cases) {
        $n = $c.name
        if ($listMode -and !$inList[$n]) { continue }
        if ($c.skipped) {
            # R1: a SKIP inside -List means the allowlist was not actually verified -> FAIL
            $why = if ($c.skipmsg -match 'Unable to find executable') {
                $lnk = @(Get-Content (Join-Path $out 'build.log') | Where-Object { $_ -match '(?i)fatal error|cannot find|unresolved external|error LNK|no such file' } | Select-Object -First 1)
                'skipped/not-run: executable missing' + $(if ($lnk) { '; build.log: ' + $lnk.Trim() } else { '' })
            } elseif ($c.skipmsg) { "skipped/not-run: $($c.skipmsg)" } else { 'skipped/not-run (see ctest.log)' }
            if ($listMode) { $fail++; S ('{0,-7} {1,-38} {2,8}  {3}' -f 'FAIL', $n, '-', $why); continue }
            $skip++; S ('{0,-7} {1,-38} {2,8}  {3}' -f 'SKIP', $n, '-', $why); continue
        }
        if (!$c.failed) { $pass++; S ('{0,-7} {1,-38} {2,8}' -f 'PASS', $n, $c.time); continue }
        # failed: one single-test rerun gives a clean first error line without -j interleaving
        #         (skipped for timeouts - the first run already burned 300 s - and in -List mode we stop at the
        #          classification below anyway; "executable missing" there is a FAIL, not a downgrade)
        $elog = Join-Path $out ("cdt_{0}.log" -f ($n -replace '[^A-Za-z0-9_.-]', '_'))
        $first = ''
        if ($c.time -lt 300) {
            & $ctest --test-dir $build -R ('^' + [regex]::Escape($n) + '$') --output-on-failure --timeout 300 -j 1 *> $elog
            $elogRaw = Get-Content $elog -Raw
            if ($elogRaw -match 'Unable to find executable') {
                $why = 'executable missing'
                $lnk = @(Get-Content (Join-Path $out 'build.log') | Where-Object { $_ -match '(?i)cannot find|unresolved external|error LNK|no such file' } | Select-Object -First 1)
                if ($lnk) { $why += '; build.log: ' + $lnk.Trim() }
                if ($listMode) { $fail++; S ('{0,-7} {1,-38} {2,8}  {3}' -f 'FAIL', $n, '-', $why); continue }
                $skip++; S ('{0,-7} {1,-38} {2,8}  {3}' -f 'SKIP', $n, '-', $why); continue
            }
            $lines = @(Get-Content $elog | Where-Object {
                $_ -notmatch 'Test\s+#\d+:' -and $_ -notmatch '^\s*\d+/\d+\s+Test' -and $_ -notmatch '^\s*Start\s+\d+:' -and
                $_ -notmatch '(?i)tests failed|the following tests|total test time|label time summary|errors while running|test project|unable to find' -and
                $_ -match '(?i)error|assert|failed|cannot|not found|exception|no such|unresolved|fatal'
            })
            if ($lines) { $first = $lines[0].Trim() }
        }
        if (!$first) { $first = '(timeout - see ctest.log)' }
        $fail++; S ('{0,-7} {1,-38} {2,8}  {3}' -f 'FAIL', $n, $c.time, $first)
    }

    if ($listMode) {
        # ---- R2 stage 2: expected (-List) set must equal the set ctest actually completed
        if (!(Test-Path $junitFile)) { S 'FAIL junit.xml was not written - cannot verify the list ran'; $fail++ }
        $done = @{}; foreach ($c in $cases) { $done[$c.name] = $true }
        foreach ($n in $want) { if (!$done[$n]) { S "FAIL expected test missing from the run: $n"; $fail++ } }
        foreach ($n in $done.Keys) { if (!$inList[$n]) { S "FAIL unexpected test in the run: $n"; $fail++ } }
        if ($ctestRc -ne 0 -and $fail -eq 0) { S "FAIL ctest rc=$ctestRc with no recorded failures (see ctest.log)"; $fail++ }
        $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
        S "totals: pass=$pass fail=$fail skip=$skip  expected=$($want.Count) completed=$($cases.Count)  wall=${secs}s  jobs=$Jobs"
        S $(if ($fail -eq 0 -and $buildFailures.Count -eq 0) { 'CPU_TESTS_PASS' } else { 'CPU_TESTS_FAIL' })
        $rc = if ($fail -eq 0 -and $buildFailures.Count -eq 0) { 0 } else { 2 }
    } else {
        # full set: registered-but-not-run entries stay inventory SKIPs (excluded by -E / not configured)
        $ran = @{}; $cases | ForEach-Object { $ran[$_.name] = $true }
        foreach ($n in $registered) {
            if ($ran[$n]) { continue }
            $why = if ($n -in @('test-download-model', 'test-llama-context-model', 'test-thread-safety', 'test-gguf-model-data', 'test-quant-type-selection')) { 'network/model-download/GPU (excluded, see header)' }
                   elseif ($n -eq 'test-jinja-py') { 'python (excluded, see header)' }
                   elseif ($n -in @('test-tokenizers-ggml-vocabs', 'test-grammar-llguidance', 'test-metal-graph-optimize')) { 'not configured on this platform/flags (excluded, see header)' }
                   else { 'excluded or not reached (see ctest.log)' }
            $skip++; S ('{0,-7} {1,-38} {2,8}  {3}' -f 'SKIP', $n, '-', $why)
        }
        if ($ctestRc -ne 0 -and $fail -eq 0 -and $buildFailures.Count -eq 0) { S "FAIL ctest rc=$ctestRc with no recorded failures (see ctest.log)"; $fail++ }
        $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
        S "totals: pass=$pass fail=$fail skip=$skip  build_failures=$($buildFailures.Count)  wall=${secs}s  jobs=$Jobs  build=$build"
        # R3: an inventory run with broken targets must never end PASS
        if ($fail -gt 0)          { S 'CPU_TESTS_FAIL';         $rc = 2 }
        elseif ($buildFailures.Count) { S 'CPU_TESTS_INCOMPLETE'; $rc = 2 }
        else                      { S 'CPU_TESTS_PASS';         $rc = 0 }
    }
} catch {
    S "ERROR: $_"
    S 'CPU_TESTS_ERROR'
    $rc = 1
} finally {
    Exit-GpuLock
}
exit $rc