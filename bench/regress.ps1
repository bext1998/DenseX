# DenseX regression safety net (RF2 B1, Claude 2026-11-11): run before committing a refactor or cleanup.
# Layers, stops at the first failure: build -> CPU context-state tests + CPU ctest allowlist -> GPU op tests -> prefill logits -> short
# server output at the formal 120K config -> tool calling (toolcall_check.py, every case must pass).
#   Formal config since 2026-11-16 (#73, owner decision): ctx 131072, K4V4, DFlash2 m=7, N=22 (22 FFN layers on CPU,
#   -ot spread), separate draft model via -md, draft KV q8_0, NO draft-vocab env (the engine refuses DENSEX_DRAFT_VOCAB*
#   together with a separate draft model, #73 更正 2) and no --spec-draft-kv-window (MTP-only, #73 更正 3).
#   -Draft mtp   the previous formal config for regression coverage of the MTP code path: ctx 131072, N=16, MTP-12,
#                draft window 32768, draft vocab 49152; golden answers are stored under the mtp_* keys so the DFlash2
#                golden (d4000 / d120000) is never overwritten.
#   -SetGolden  record the current engine as the reference (do this only on a commit already accepted as correct)
#   -Long       also compare a 120K-depth answer (about 8 min)
#   -Compat     額外跑 #83 的三個相容性測試格（C1 無草稿、C2 q8_0 主 KV、C3 IQ2_XS 檔位）；各自比對自己的 golden
#               （compat_nd_d4000 / compat_q8kv_d4000），不與 d4000 比。-SetCompatGolden 只記錄這三個鍵
#               （工作樹乾淨檢查＋寫入前備份 golden.txt），不會動 d4000/mtp_*/golden_base.kld。
#   -Full       run all 7,337 GPU op cases (about 4.6 min) instead of the model-relevant fast tier (about 2.4 min, #70);
#               use it when a change touches ggml-cuda kernels
#   -Src <checkout> -Name <build name>  test another checkout (e.g. a git worktree) built into build\<Name> instead of
#               DenseX\llama.cpp -> build\sm86 (2026-11-13, so a worktree refactor can be checked while sm86 is in use)
# Golden refs: results\regress\golden.txt (run ids) and golden_base.kld. Output results\regress\<time>\summary.txt,
# last line REGRESS_PASS / REGRESS_FAIL.
param([switch]$SetGolden, [switch]$Long, [switch]$Full, [switch]$Compat, [switch]$SetCompatGolden,
      [ValidateSet('dflash2', 'mtp')][string]$Draft = 'dflash2',   # DFlash2 (formal) or the legacy MTP-12 path
      [string]$Src = '', [string]$Name = 'sm86', [string]$PythonExe = '', [string]$TextFile = '',
      [string]$Arch = '86', [string]$CudaPath = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0')
. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\golden_io.ps1"
$b     = $PSScriptRoot
$dx    = Split-Path $b
$bin   = "$dx\build\$Name\bin"
$py    = if ($PythonExe) { $PythonExe } else { Join-Path $DenseXResearchRoot 'NinferAndKVmenQwen3_8_27B\.venv-convert\Scripts\python.exe' }
$model = $DenseXModel   # common.ps1 (2026-11-15, #72): original Qwen3.8-27B ISTA IQ3_XXS-mtp, not Swift-1.5
$text  = if ($TextFile) { $TextFile } else { Join-Path $DenseXResearchRoot 'NinferAndKVmenQwen3_8_27B\src\kvmem\backends\ninfer\eval\corpora\perplexity-1m\data\ninfer\00.txt' }
$gdir  = Join-Path $DenseXResultsDir 'regress'
$tag   = Get-Date -Format 'MMdd-HHmmss'
$out   = "$gdir\$tag"
# golden guard (#83 item 4, 2026-11-19): -SetGolden overwrites the only reference every later layer compares against,
# so refuse to record from an uncommitted tree - such a golden cannot be reproduced from any commit. This runs before
# the first write (the $out directory below), before any build and before the GPU lock, and copies the current refs to
# results\regress\backup\<yyyyMMdd-HHmmss>\ first, so a bad overwrite is still recoverable (bench/ is not in git).
$groot = if ($Src) { $Src } else { $DenseXSrc }
if ($SetCompatGolden -and -not $Compat) { throw '-SetCompatGolden requires -Compat' }
if ($SetCompatGolden -and $SetGolden) { throw '-SetCompatGolden cannot be combined with -SetGolden' }
if ($SetGolden -and $Compat) { throw '-SetGolden cannot be combined with -Compat' }
if ($Compat -and $Draft -ne 'dflash2') { throw '-Compat only covers the formal DFlash2 config' }
if ($SetGolden) {
    $dirty = @(& git -C $groot status --porcelain 2>$null)
    $gitrc = $LASTEXITCODE
    if ($gitrc -ne 0) { throw "golden guard: git status failed in $groot (rc=$gitrc) - refusing to write golden" }
    if ($dirty.Count) {
        $head = ($dirty | Select-Object -First 10) -join "`n    "
        throw "golden guard: 工作樹不乾淨，拒絕寫 golden (${groot}: $($dirty.Count) 個未提交變更):`n    $head`n  commit or stash them first; a golden recorded from a dirty tree is not reproducible"
    }
}
if ($SetCompatGolden) {
    $dirty = @(& git -C $groot status --porcelain 2>$null)
    $gitrc = $LASTEXITCODE
    if ($gitrc -ne 0) { throw "compat golden guard: git status failed in $groot (rc=$gitrc) - refusing to write golden" }
    if ($dirty.Count) {
        $head = ($dirty | Select-Object -First 10) -join "`n    "
        throw "compat golden guard: 工作樹不乾淨，拒絕寫 golden (${groot}: $($dirty.Count) 個未提交變更):`n    $head`n  commit or stash them first"
    }
}
New-Item -ItemType Directory -Force -Path $out -ErrorAction Stop | Out-Null
$sum = "$out\summary.txt"
function S($m) { "$(Get-Date -Format HH:mm:ss) $m" | Tee-Object -Append -FilePath $sum }
function Fail($m) { throw $m }
function Validate-Run($refId, $candId) {
    $text = & $py -I "$b\text_similarity.py" --depth 4000 --validate $refId $candId 2>&1
    $rc = $LASTEXITCODE
    if ($text) { $text | Add-Content -LiteralPath $sum -Encoding utf8 }
    return [pscustomobject]@{ rc = $rc; text = ($text -join "`n") }
}
$ok = $false
$gbak = $null
$gbakCompat = $null
$kbTmp = $null
if ($SetGolden) { S "0 golden guard OK: ${groot} clean (backup is taken after layer 6, just before replace)" }
if ($SetCompatGolden) { S "0 compat golden guard OK: ${groot} clean (backup is taken after layer 7, just before replace)" }
$ops = 'MUL_MAT,FLASH_ATTN_EXT,GATED_DELTA_NET,GATED_DELTA_NET_DEFERRED,SET_ROWS,GET_ROWS,CPY,SSM_CONV,RMS_NORM'
try {
    # the whole run holds the GPU lock: builds and the CPU tests would perturb someone else's measurement, and
    # DenseXuild.ps1 refuses to build while another owner holds it (builds below inherit this lock's token)
    Enter-GpuLock -Owner "regress.ps1 $Name" -What "regress $tag" -Wait
    # 1. 建置後面各層要用的目標（開啟 tests，讓 test-backend-ops 是最新的）。
    #    每個建置同時核對子程序的離開碼與 BUILD_FINISHED：沒有抵達結尾就寫 marker，或寫了之後才失敗，兩者都要擋。
    foreach ($t in 'llama-server', 'llama-perplexity', 'test-backend-ops', 'llama-quantize') {
        pwsh -NoProfile -File "$dx\build.ps1" -Target $t -Tests -Name $Name -Arch $Arch -CudaPath $CudaPath $(if ($Src) { @('-Src', $Src) }) *> "$out\build_$t.log"
        $buildRc = $LASTEXITCODE
        if ($buildRc -ne 0) { Fail "build $t failed (rc=$buildRc, see $out\build_$t.log)" }
        if (!(Select-String -Path "$out\build_$t.log" -Pattern 'BUILD_FINISHED' -Quiet)) { Fail "build $t wrote no BUILD_FINISHED marker (rc=$buildRc)" }
    }
    Write-Provenance $out "$bin\llama-server.exe", "$bin\llama-perplexity.exe", "$bin\test-backend-ops.exe", "$bin\llama-quantize.exe"
    S "1 build OK ($((Get-Content "$out\provenance.txt")[1] -replace '.*<- ', ''))"

    # 2. CPU llama_context 狀態測試（Qwen35 dummy 模型，deferred 預設與關閉各一次）。
    #    run_ctxtest.ps1 只有在模型產生與兩次測試都 rc=0 時才 exit 0，並把本次 run 的逐步離開碼
    #    以 run=<runId> 追加到 ctxtest/rc.txt；runId 以 CTXTEST_RUN_ID=<id> 印在它自己的 stdout。
    #    這裡只讀「這次呼叫的 log」裡的那個 runId 段落，不用共用的指標檔，所以並行同名時不會借用別人證據。
    $ctx = Join-Path $DenseXResultsDir "ctxtest$(if ($Name -ne 'sm86') { "-$Name" })"
    pwsh -NoProfile -File "$b\run_ctxtest.ps1" -Name $Name $(if ($Src) { @('-Src', $Src) }) *> "$out\ctxtest.log"
    $ctxRc = $LASTEXITCODE
    if ($ctxRc -ne 0) { Fail "ctxtest script failed (rc=$ctxRc, see $out\ctxtest.log)" }
    $idLine = Select-String -Path "$out\ctxtest.log" -Pattern '^CTXTEST_RUN_ID=(\S+)$' | Select-Object -Last 1
    if (!$idLine) { Fail "ctxtest printed no CTXTEST_RUN_ID (see $out\ctxtest.log)" }
    $ctxRun = $idLine.Matches[0].Groups[1].Value
    $ctxLines = @(Get-Content "$ctx\rc.txt" | Where-Object { $_ -match "^run=$([regex]::Escape($ctxRun))\s" })
    if (!($ctxLines -match ' CTXTEST_FINISHED$')) { Fail "ctxtest run $ctxRun did not reach CTXTEST_FINISHED" }
    if (!($ctxLines -match ' gen rc=0( |$)')) { Fail "ctxtest run $ctxRun model generation rc is not 0" }
    foreach ($v in 'default', 'off') {
        if (!(Select-String -Path "$ctx\$v.log" -Pattern 'models: 1 passed, 0 failed' -Quiet)) { Fail "ctxtest $v failed" }
        if (!($ctxLines -match " $v rc=0( |$)")) { Fail "ctxtest run $ctxRun $v exit code is not 0" }
    }
    S '2 CPU context-state tests OK (default, deferred off)'

    # 2b. CPU ctest 允許清單（#76）：在純 CPU 建置可通過的 upstream 與 DenseX 單元測試（sampling、grammar、
    #     gguf、chat、draft-kv-window、kv-storage-contract、mtp-seq-nmax、gdn-deferred、late-system…）。
    #     清單就是 tests\densex-ci-tests.txt：CI 與這裡讀同一份，所以本機與 CI 的範圍不會再分岔；案例數由清單
    #     決定，這裡不寫死。暖的 build\cpu-tests 約 20 秒，第一次要建置約 2 分鐘。run_cpu_tests.ps1 遇到建置
    #     錯誤、未知清單項目、被 skip 的測試或數量不符都會失敗；只有 CPU_TESTS_PASS 才 exit 0。
    pwsh -NoProfile -File "$b\run_cpu_tests.ps1" -List (Join-Path $dx 'tests\densex-ci-tests.txt') -Name $Name $(if ($Src) { @('-Src', $Src) }) *> "$out\cpu_tests.log"
    if ($LASTEXITCODE -ne 0) { Fail "cpu tests failed rc=$LASTEXITCODE (see $out\cpu_tests.log)" }
    S "2b CPU ctest allowlist OK ($(((Select-String -Path "$out\cpu_tests.log" -Pattern 'totals:' | Select-Object -Last 1).Line -replace '.*totals: ', '')))"

    # GPU layers
    Start-GpuLog $out

    # 3. GPU op tests (CUDA0 vs CPU). The MUL_MAT n=8400000 case crashes in the VMM pool (cuMemSetAccess "device not
    #    ready", pre-existing since the 11-10 binary, queue BUG-VMM1), so it is excluded until that is fixed.
    #    Fast tier (#70, default): only what this model uses - FA hsk=256 with f16/q4_0/q8_0 K/V, MUL_MAT with the 11
    #    quant types in the GGUF plus f32/f16/bf16/q4_0/q8_0, and every GDN, SSM_CONV and RMS_NORM case.
    $opsFilter = if ($Full) { '^(?!.*n=8400000).*' } else {
        '^(?!.*n=8400000)(type=[^,]+,(head_count|ne=|ne_a=)|head_count_k=|hsk=256,.*sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,.*type_K=(f16|q4_0|q8_0),type_V=(f16|q4_0|q8_0)|type_a=(f32|f16|bf16|q4_0|q8_0|q2_K|q4_K|q6_K|iq1_s|iq1_m|iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|iq4_xs),|type_src=(f32|f16),type_dst=(f32|f16|bf16|q4_0|q8_0),type_idx=|type_src=(f32|f16|bf16|q4_0|q8_0|i32),type_dst=(f32|f16|bf16|q4_0|q8_0|i32),ne_src=|type=(f32|bf16|q4_0|q8_0|q2_K|q4_K|q6_K|iq1_s|iq1_m|iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|iq4_xs|i32),n=)'
    }
    & "$bin\test-backend-ops.exe" test -b CUDA0 -o $ops -p $opsFilter *> "$out\ops.log"
    $line = (Select-String -Path "$out\ops.log" -Pattern '(\d+)/(\d+) tests passed' | Select-Object -Last 1)
    if ($LASTEXITCODE -or !$line -or $line.Matches[0].Groups[1].Value -ne $line.Matches[0].Groups[2].Value -or [int]$line.Matches[0].Groups[2].Value -eq 0) { Fail "op tests: $($line.Line) rc=$LASTEXITCODE" }
    S "3 GPU op tests OK ($(if ($Full) { 'full' } else { 'fast tier' })): $($line.Line.Trim())"

    # 4. prefill logits vs golden (ctx 2048 x 8, whole model on GPU, K4V4). Base logits are stored as uint16, so a rerun
    #    of the same engine gives Mean KLD 0 and Maximum KLD up to ~6e-5 (results\act1); gate: same top 100%, max <= 1e-4
    $kb = "$gdir\golden_base.kld"
    $pp = @('-m', $model, '-f', $text, '-c', '2048', '--chunks', '8', '-b', '512', '-ub', '512', '-ngl', '99', '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0')
    if ($SetGolden) {
        $kbTmp = "$gdir\golden_base.kld.tmp.$([guid]::NewGuid().ToString('N'))"
        & "$bin\llama-perplexity.exe" @pp --kl-divergence-base $kbTmp *> "$out\ppl_base.log"
        $pprc = $LASTEXITCODE
        $finalLine = Select-String -Path "$out\ppl_base.log" -Pattern 'Final estimate'
        $kbSize = if (Test-Path -LiteralPath $kbTmp -PathType Leaf) { (Get-Item -LiteralPath $kbTmp).Length } else { -1 }
        if ($pprc -or $kbSize -le 0 -or !$finalLine) {
            if (Test-Path -LiteralPath $kbTmp -PathType Leaf) { Remove-Item -LiteralPath $kbTmp -Force -ErrorAction SilentlyContinue }
            Fail "golden logits staging failed (exit=$pprc, size=$kbSize, Final estimate=$([bool]$finalLine))"
        }
        S "4 golden logits staged: $($finalLine.Line)"
    } else {
        & "$bin\llama-perplexity.exe" @pp --kl-divergence-base $kb --kl-divergence *> "$out\ppl_kld.log"
        $max  = [double]((Select-String -Path "$out\ppl_kld.log" -Pattern 'Maximum KLD:\s+([\d.]+)').Matches[0].Groups[1].Value)
        $same = [double]((Select-String -Path "$out\ppl_kld.log" -Pattern 'Same top p:\s+([\d.]+)').Matches[0].Groups[1].Value)
        if ($LASTEXITCODE -or $same -lt 100 -or $max -gt 1e-4) { Fail "logits differ: max KLD $max, same top $same%" }
        S "4 prefill logits OK: max KLD $max, same top $same%"
    }

    # 5. short (4K) and optional 120K answers at the formal config vs golden (exact text)
    #    Draft variants: dflash2 (formal) = DFlash2 m=7, N=22, -md, no draft-vocab env, no draft window;
    #    mtp = the previous formal config = MTP-12, N=16, draft vocab 49152 + draft window 32768.
    #    Golden keys are per variant (d<d> vs mtp_d<d>) so recording one never overwrites the other.
    if ($Draft -eq 'mtp') {
        $env:DENSEX_DRAFT_VOCAB_ORDER = Join-Path $DenseXModelsDir 'draft_vocab_freq.tsv'
        $env:DENSEX_DRAFT_VOCAB = '49152'
        $e1args = @('--n', '16', '--m', '12', '--extra', '--spec-draft-kv-window 32768')
        $gpre = 'mtp_d'
    } else {
        # separate draft model: the engine refuses DENSEX_DRAFT_VOCAB_ORDER with it (#73 更正 2), so make sure it is off
        Remove-Item Env:DENSEX_DRAFT_VOCAB_ORDER, Env:DENSEX_DRAFT_VOCAB -ErrorAction SilentlyContinue
        $e1args = @('--n', '22', '--m', '7', '--spec-type', 'draft-dflash', '--draft-model', $DenseXDflash2)
        $gpre = 'd'
    }
    $depths = @(4000) + $(if ($Long) { @(120000) } else { @() })
    $gold = [ordered]@{}
    if (Test-Path "$gdir\golden.txt") { Get-Content "$gdir\golden.txt" | ForEach-Object { $k, $v = $_ -split '='; $gold[$k] = $v } }
    foreach ($d in $depths) {
        $id = "rg$tag-d$d"
        $sampleArgs = @('--depths', $d, '--kv', 'q4_0', '--kv-v', 'q4_0', '--native-kv', '1',
                        '--exe', "$bin\llama-server.exe", '--cuda-path', $CudaPath, '--prefill-watch')
        & $py -I "$b\e1_long.py" --run-id $id @e1args @sampleArgs *> "$out\e1_d$d.log"
        if ($LASTEXITCODE) { Fail "server run depth $d failed" }
        $res = (Get-Content (Join-Path $DenseXResultsDir "$id\summary.md") | Select-String '^\| \d').Line
        $rowKey = "$($e1args[1]),$d"
        $rowsPath = Join-Path $DenseXResultsDir "$id\rows.json"
        $prefill = $null
        try {
            $rows = Get-Content -LiteralPath $rowsPath -Raw -ErrorAction Stop | ConvertFrom-Json -AsHashtable
            $prefill = $rows[$rowKey].prefill_tps
        } catch {
            S "PREFILL_WATCH d$d read failed: $_"
        }
        if ($null -ne $prefill -and $prefill -lt 200) {
            S ('PREFILL_SLOW d{0} {1:F2}' -f $d, $prefill)
            if ($d -eq 4000) {
                # DenseX：補跑只供診斷；原 run id 與原結果仍送入速度及答案閘門。
                $retryId = "$id-prefill-retry"
                S "PREFILL_FIRST $id $res"
                try {
                    & $py -I "$b\e1_long.py" --run-id $retryId @e1args @sampleArgs *> "$out\e1_d$d-prefill-retry.log"
                    $retryRc = $LASTEXITCODE
                    if ($retryRc) { S "PREFILL_RETRY $retryId rc=$retryRc" }
                    else {
                        $retryRes = (Get-Content -LiteralPath (Join-Path $DenseXResultsDir "$retryId\summary.md") -ErrorAction Stop | Select-String '^\| \d').Line
                        S "PREFILL_RETRY $retryId $retryRes"
                    }
                } catch {
                    S "PREFILL_RETRY $retryId diagnostic failed: $_"
                }
            }
        }
        # speed floor = about 80% of the measured baseline for the active drafter; not a benchmark: it catches a run
        # that spilled into shared GPU memory (2026-11-12: other desktop apps held ~400 MiB more VRAM, 4K fell to
        # 3.4 tok/s and every run still passed), or a refactor that made decode an order of magnitude slower.
        #   dflash2 baseline #73: 4K 32.8 / 120K 27.7 tok/s -> 26 / 22  (results/r73b-df2m7n224k-r1, r73b-df2m7n22)
        #   mtp baseline (unchanged, 2026-11-11): 4K 31.9 / 120K 27.6 -> 25 / 22; measured ISTA MTP-12 = 26.8 / 23.6
        $tg = [double](($res -split '\|')[4].Trim())
        $floor = if ($Draft -eq 'mtp') { if ($d -ge 100000) { 22 } else { 25 } } else { if ($d -ge 100000) { 22 } else { 26 } }
        if ($tg -lt $floor) { Fail "depth $d decode $tg tok/s is below $floor - check other processes holding VRAM (shared GPU memory spill) before blaming the code: $res" }
        $gk = "$gpre$d"
        if ($SetGolden) {
            $gold[$gk] = $id
            S "5 golden answer $gk staged: $res"
        } else {
            if (!$gold[$gk]) { Fail "no golden answer for key $gk (run with -SetGolden first)" }
            & $py -I "$b\same_output.py" --depth $d $gold[$gk] $id *>> $sum
            if ($LASTEXITCODE) { Fail "answer at depth $d differs from golden ($gk)" }
            S "5 answer $gk identical to golden: $res"
        }
    }
    # 6. 工具調用（OpenAI API，約 1.5 分鐘）：toolcall_check.py 的每個案例都要過。取樣或 server 改動可能弄壞
    #    工具調用、一般回答卻一字不差（Strata 的 --route-prior 就是這樣，之後改成預設關閉）；#67/#68 也修過兩個案例。
    #    toolcall_check 預設用 DFlash2 草稿（正式設定）；-Draft mtp 釘住舊的 MTP-12。
    #    jsonl 是 append 的，不能拿它判成敗；runner 任一案例失敗就非 0，並把本次執行清單寫進 densex.run.json。
    #    期望的案例集合寫死在下面（不是從 runner 的 cases_for() 來）：否則清單被換掉時 expected 與 run 會一起變。
    $tcRequired = @('t1', 't2', 't3', 't4', 't5-none', 't5-required', 't5-named', 't5-single',
                    't5-err-unknown', 't5-err-noname', 't6', 't7', 't8-t1-think', 't8-t4-think')
    $tcargs = @('--mode', 'run', '--engine', 'densex', '--exe', "$bin\llama-server.exe", '--out', "$out\toolcall")
    if ($Draft -eq 'mtp') { $tcargs += @('--draft', 'mtp12') }
    & $py -I "$b\toolcall_check.py" @tcargs *> "$out\toolcall.log"
    $tcrc = $LASTEXITCODE
    if ($tcrc -ne 0) { Fail "tool calling: runner exit $tcrc, at least one case failed (see $out\toolcall.log)" }
    $tcRunPath = "$out\toolcall\densex.run.json"
    if (!(Test-Path -LiteralPath $tcRunPath -PathType Leaf)) { Fail "tool calling: no run manifest ($tcRunPath)" }
    $tcRun = Get-Content -LiteralPath $tcRunPath -Raw | ConvertFrom-Json
    if ($tcRun.partial) { Fail 'tool calling: this run used --only; the regression needs every case' }
    $tcExpected = @($tcRun.expected | ForEach-Object { [string]$_ })
    $tcDone = @($tcRun.run | ForEach-Object { [string]$_ })
    $tcDistinct = @($tcDone | Sort-Object -Unique)
    if ($tcRequired.Count -ne 14 -or @($tcRequired | Sort-Object -Unique).Count -ne 14) { Fail 'tool calling: the pinned case list is not 14 distinct ids' }
    if ($tcExpected.Count -ne 14 -or @($tcExpected | Sort-Object -Unique).Count -ne 14) { Fail "tool calling: manifest expected list has $($tcExpected.Count) rows, want 14 distinct" }
    if ($tcDone.Count -ne 14 -or $tcDistinct.Count -ne 14) { Fail "tool calling: ran $($tcDone.Count) rows / $($tcDistinct.Count) distinct cases, want exactly 14 distinct" }
    $tcMissing = @($tcRequired | Where-Object { $_ -notin $tcDistinct })
    $tcExtra = @($tcDistinct | Where-Object { $_ -notin $tcRequired })
    if ($tcMissing.Count -or $tcExtra.Count) {
        Fail "tool calling: case set differs from the pinned list (missing: $($tcMissing -join ', '); unexpected: $($tcExtra -join ', '))"
    }
    $tcDrift = @($tcExpected | Where-Object { $_ -notin $tcRequired })
    if ($tcDrift.Count) { Fail "tool calling: runner expected list drifted from the pinned list: $($tcDrift -join ', ')" }
    if (!$tcRun.all_passed -or @($tcRun.failed).Count) { Fail "tool calling: failed cases: $(@($tcRun.failed) -join ', ') (see $out\toolcall\summary.md)" }
    S "6 tool calling OK: 14/14 distinct cases"
    if ($SetGolden) {
        $gbak = "$gdir\backup\$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        $gbak = Commit-GoldenRecord -Dir $gdir -KldTmp $kbTmp -Map $gold -BackupDir $gbak
        $kbTmp = $null
        S "6b golden recorded (backup $gbak)"
    }

    # 7. 相容性補格（#83 第 2 項，-Compat 預設關閉）：多加三個 4K 端到端 run。
    #    C1：無投機解碼、K4V4、ctx 131072；golden 鍵 compat_nd_d4000。
    #    C2：DFlash2、主 KV q8_0；golden 鍵 compat_q8kv_d4000。
    #    C3：第二個量化檔位 ISTA GSQ-RCO IQ2_XS-mtp、DFlash2、K4V4；golden 鍵 compat_iq2xs_d4000（2026-11-23 加）。
    #    每格與自己的 compat golden 逐字比對，不與正式 d4000 比；與 d4000 的相似度只報告。
    #    compat golden 不存在時 Fail，並提示先跑 -Compat -SetCompatGolden。
    #    速度下限沿用實測（4K，N=22）：C1 5.8 tok/s -> 4.6；
    #    C2 q8_0 主 KV 在 ctx 131072 會 spill 到 shared（峰值約 4.5 GiB），實測 5.6～7.3 -> 4.4；
    #    C3 見 $c3floor 註解。下限只抓大幅退步，不是把現有 spill 當成合格線。
    if ($Compat) {
        $compatErrors = [System.Collections.Generic.List[string]]::new()
        function Invoke-CompatCell([string]$cell, [string]$label, [string]$key, [double]$floor, [string[]]$runArgs) {
            $id = "rg$tag-d4000-$($cell.ToLower())"
            & $py -I "$b\e1_long.py" --run-id $id --n 22 --depths 4000 --native-kv 1 --exe "$bin\llama-server.exe" --cuda-path $CudaPath @runArgs *> "$out\e1_$($cell.ToLower()).log"
            if ($LASTEXITCODE) { $compatErrors.Add("$cell server run failed"); return }
            $res = (Get-Content (Join-Path $DenseXResultsDir "$id\summary.md") | Select-String '^\| \d').Line
            $tg = [double](($res -split '\|')[4].Trim())
            if ($tg -lt $floor) { $compatErrors.Add("$cell decode $tg tok/s is below ${floor}: $res") }
            if ($gold['d4000']) {
                $v = Validate-Run $gold['d4000'] $id
                if ($v.text -match 'candidate_valid=false') { $compatErrors.Add("$cell candidate invalid (d4000 similarity check)") }
                if ($v.text -match 'reference_valid=false') {
                    S "WARN: $cell d4000 reference (golden) invalid; similarity skipped (not a failure)"
                } elseif ($v.rc -eq 0) {
                    & $py -I "$b\text_similarity.py" --depth 4000 $gold['d4000'] $id *>> $sum
                    $rc = $LASTEXITCODE
                    if ($rc -eq 1) { $compatErrors.Add("$cell candidate invalid (d4000 similarity, exit 1)") }
                    elseif ($rc -eq 3) { S "WARN: $cell d4000 reference (golden) invalid; similarity skipped (not a failure)" }
                    elseif ($rc -ne 0) { $compatErrors.Add("$cell similarity tool error (exit $rc)") }
                } elseif ($v.rc -ne 1) {
                    $compatErrors.Add("$cell d4000 validation error (exit $($v.rc))")
                }
            } elseif ($SetCompatGolden) {
                $compatErrors.Add("$cell cannot be validated: golden d4000 missing")
            }
            if ($SetCompatGolden) {
                $gold[$key] = $id
                S "7 compat $cell ${label}: $res (recording $key)"
                return
            }
            if (!$gold[$key]) {
                $compatErrors.Add("$cell has no compat golden; run -Compat -SetCompatGolden first")
            } else {
                $v = Validate-Run $gold[$key] $id
                if ($v.text -match 'candidate_valid=false') { $compatErrors.Add("$cell candidate invalid (compat golden check)") }
                if ($v.text -match 'reference_valid=false') {
                    $compatErrors.Add("$cell reference (golden) invalid: $key=$($gold[$key])")
                } elseif ($v.rc -eq 0) {
                    & $py -I "$b\same_output.py" --depth 4000 $gold[$key] $id *>> $sum
                    if ($LASTEXITCODE) { $compatErrors.Add("$cell answer differs from $key") }
                } elseif ($v.rc -ne 1) {
                    $compatErrors.Add("$cell compat golden validation error (exit $($v.rc))")
                }
            }
            S "7 compat $cell ${label}: $res"
        }
        Invoke-CompatCell 'C1' 'no-draft' 'compat_nd_d4000' 4.6 @('--m', '0', '--kv', 'q4_0', '--kv-v', 'q4_0')
        Invoke-CompatCell 'C2' 'q8_0 K/V' 'compat_q8kv_d4000' 4.4 @('--m', '7', '--spec-type', 'draft-dflash', '--draft-model', $DenseXDflash2, '--kv', 'q8_0', '--kv-v', 'q8_0')
        # C3 下限：約實測的 80%（同第 5 層慣例）。2026-11-23 c28be8198 sm86，4K，N=22：33.9 tok/s -> 27。
        $c3floor = 27
        $c3model = Join-Path (Split-Path $DenseXModel) 'Qwen3.8-27B-GSQ-RCO-IQ2_XS-mtp.gguf'
        if (!(Test-Path -LiteralPath $c3model -PathType Leaf)) {
            $compatErrors.Add("C3 model missing: $c3model")
        } else {
            Invoke-CompatCell 'C3' 'IQ2_XS' 'compat_iq2xs_d4000' $c3floor @('--model', $c3model, '--m', '7', '--spec-type', 'draft-dflash', '--draft-model', $DenseXDflash2, '--kv', 'q4_0', '--kv-v', 'q4_0')
        }
        if ($SetCompatGolden) {
            if ($compatErrors.Count) { Fail ("compat: " + ($compatErrors -join '; ')) }
            $gbakCompat = "$gdir\backup\$(Get-Date -Format 'yyyyMMdd-HHmmss')"
            $gbakCompat = Commit-GoldenRecord -Dir $gdir -Map $gold -BackupDir $gbakCompat
            S "7 compat golden recorded: compat_nd_d4000=$($gold['compat_nd_d4000']) compat_q8kv_d4000=$($gold['compat_q8kv_d4000']) compat_iq2xs_d4000=$($gold['compat_iq2xs_d4000']) (backup $gbakCompat)"
        } elseif ($compatErrors.Count) {
            Fail ("compat: " + ($compatErrors -join '; '))
        }
    }

    $ok = $true
} catch {
    S "FAIL: $_"
} finally {
    Remove-Item Env:DENSEX_DRAFT_VOCAB_ORDER, Env:DENSEX_DRAFT_VOCAB -ErrorAction SilentlyContinue
    if ($kbTmp -and (Test-Path -LiteralPath $kbTmp -PathType Leaf)) {
        Remove-Item -LiteralPath $kbTmp -Force -ErrorAction SilentlyContinue
    }
    Stop-GpuLog
    Exit-GpuLock
    S $(if ($ok) { 'REGRESS_PASS' } else { 'REGRESS_FAIL' })
}
if (!$ok) { exit 1 }
