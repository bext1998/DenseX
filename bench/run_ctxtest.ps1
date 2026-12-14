# CPU-only llama_context state tests（save/load/copy/rollback/replay…）在產生的 Qwen35 dummy 模型上跑兩次：
# 預設（qwen35 自 2026-11-10 起 deferred 開啟）與 DENSEX_GDN_DEFERRED=0（自 wt-draftwin/tests/run-draft-window-cpu.ps1 改寫）。
# 不用 GPU。輸出：<results>\ctxtest\{default,off}.log，逐步離開碼以 `run=<runId> …` 追加進 rc.txt（保留歷次紀錄），
# 最後一行是 `run=<runId> CTXTEST_FINISHED`；任何一步失敗則追加 CTXTEST_FAILED 並以非 0 離開。
# `last_run.txt` 只有本次 runId，呼叫端據此挑 rc.txt 裡屬於本次的段落。
param([int]$Jobs = 2, [string]$Src = '', [string]$Name = 'sm86')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
# -Src/-Name：另一個 checkout，建置到 build\cpu-ctx-<Name>，結果在 results\ctxtest-<Name>
$sfx   = if ($Name -ne 'sm86') { "-$Name" } else { '' }
$dx    = Split-Path $PSScriptRoot
$src   = if ($Src) { $Src } else { $DenseXSrc }
$build = Join-Path $dx "build\cpu-ctx$sfx"
$out   = Join-Path $DenseXResultsDir "ctxtest$sfx"
New-Item -ItemType Directory -Force $out | Out-Null
$started = Get-Date
$runId = "$($started.ToString('MMdd-HHmmss'))-$([guid]::NewGuid().ToString('N').Substring(0, 6))"
$rcLog = Join-Path $out 'rc.txt'
Set-Content -LiteralPath (Join-Path $out 'last_run.txt') -Value $runId
function Log-Rc([string]$Line) { "run=$runId $Line" | Add-Content -LiteralPath $rcLog -Encoding utf8 }
Log-Rc "start=$($started.ToString('o'))"
$fail = 0

# 原生程式若根本沒啟動（檔案不存在、沒有執行權限），PowerShell 只會讓 $? 變 false，
# $LASTEXITCODE 仍是上一次的值；兩個都要看，否則啟動失敗會被記成 rc=0。
function Invoke-Logged([string]$Exe, [string[]]$ArgList, [string]$LogPath) {
    if (!(Test-Path -LiteralPath $Exe -PathType Leaf)) {
        return [pscustomobject]@{ rc = -1; note = "missing exe: $Exe" }
    }
    $LASTEXITCODE = 0
    & $Exe @ArgList *> $LogPath
    $ran = $?
    $rc = $LASTEXITCODE
    if (!$ran -and $rc -eq 0) { $rc = -1; $note = 'process did not start' } else { $note = '' }
    return [pscustomobject]@{ rc = $rc; note = $note }
}
function Invoke-Cmake([string[]]$ArgList, [string]$LogPath) {
    if (!(Get-Command cmake -ErrorAction SilentlyContinue)) { return [pscustomobject]@{ rc = -1; note = 'cmake not found' } }
    $LASTEXITCODE = 0
    & cmake @ArgList *> $LogPath
    $ran = $?
    $rc = $LASTEXITCODE
    if (!$ran -and $rc -eq 0) { $rc = -1; $note = 'cmake did not start' } else { $note = '' }
    return [pscustomobject]@{ rc = $rc; note = $note }
}

if (!$env:VSCMD_VER) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs = & $vswhere -version '[17.0,18.0)' -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
}
. (Join-Path $src 'scripts\densex\cl-deps-guard.ps1'); Assert-ClDepsPrefix $build
$r = Invoke-Cmake @('-S', $src, '-B', $build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_C_COMPILER=cl.exe', '-DCMAKE_CXX_COMPILER=cl.exe',
    '-DGGML_CUDA=OFF', '-DBUILD_SHARED_LIBS=OFF', '-DLLAMA_BUILD_TESTS=ON', '-DLLAMA_BUILD_COMMON=ON',
    '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF',
    '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_LLGUIDANCE=OFF', '-DFETCHCONTENT_FULLY_DISCONNECTED=ON') (Join-Path $out 'configure.log')
if ($r.rc -ne 0) { Log-Rc "configure rc=$($r.rc) $($r.note)"; throw "configure failed: rc=$($r.rc) $($r.note)" }
$r = Invoke-Cmake @('--build', $build, '--parallel', $Jobs, '--target', 'test-llama-archs', 'test-llama-context') (Join-Path $out 'build.log')
if ($r.rc -ne 0) { Log-Rc "build rc=$($r.rc) $($r.note)"; throw "build failed: rc=$($r.rc) $($r.note)" }

$models = Join-Path $build 'qwen-models'
New-Item -ItemType Directory -Force -Path $models | Out-Null
$r = Invoke-Logged (Join-Path $build 'bin/test-llama-archs.exe') @('-a', 'qwen35', '-o', $models) (Join-Path $out 'gen.log')
Log-Rc "gen rc=$($r.rc) $($r.note)"
if ($r.rc -ne 0) { $fail++ }
# 本次執行必須真的產生模型：只看目錄裡有沒有舊的 gguf 不算。
$fresh = @(Get-ChildItem -LiteralPath $models -Filter '*.gguf' | Where-Object { $_.LastWriteTime -ge $started })
if (!$fresh.Count) { Log-Rc 'gen produced no model this run'; $fail++ }

$ErrorActionPreference = 'Continue'
Remove-Item Env:DENSEX_GDN_DEFERRED -ErrorAction SilentlyContinue
$r = Invoke-Logged (Join-Path $build 'bin/test-llama-context.exe') @('--models', $models, '--test', '.*', '-ngl', '0', '--fit', 'off') (Join-Path $out 'default.log')
Log-Rc "default rc=$($r.rc) $($r.note)"
if ($r.rc -ne 0) { $fail++ }
$env:DENSEX_GDN_DEFERRED = '0'
$r = Invoke-Logged (Join-Path $build 'bin/test-llama-context.exe') @('--models', $models, '--test', '.*', '-ngl', '0', '--fit', 'off') (Join-Path $out 'off.log')
Log-Rc "off rc=$($r.rc) $($r.note)"
if ($r.rc -ne 0) { $fail++ }
Remove-Item Env:DENSEX_GDN_DEFERRED
if ($fail) {
    Log-Rc "CTXTEST_FAILED ($fail failing step(s))"
    exit 1
}
Log-Rc 'CTXTEST_FINISHED'
