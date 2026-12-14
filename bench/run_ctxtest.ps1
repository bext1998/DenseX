# CPU-only llama_context state tests (save/load/copy/rollback/replay...) on the generated Qwen35 dummy model, default
# (deferred on for qwen35 since 2026-11-10) and with DENSEX_GDN_DEFERRED=0 (Claude 2026-11-10; adapted from wt-draftwin/tests/run-draft-window-cpu.ps1).
# No GPU. Output: DenseX\bench\results\ctxtest\{default,off}.log and per-step exit codes in rc.txt.
# rc.txt last line is CTXTEST_FINISHED, or CTXTEST_FAILED and exit 1 when the model generation or either test run
# exits non-zero, so a caller has to read the exit code instead of trusting the log text.
param([int]$Jobs = 2, [string]$Src = '', [string]$Name = 'sm86')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
# -Src/-Name (2026-11-13): another checkout, built into build\cpu-ctx-<Name>, results in results\ctxtest-<Name>
$sfx   = if ($Name -ne 'sm86') { "-$Name" } else { '' }
$dx    = Split-Path $PSScriptRoot
$src   = if ($Src) { $Src } else { $DenseXSrc }
$build = Join-Path $dx "build\cpu-ctx$sfx"
$out   = Join-Path $DenseXResultsDir "ctxtest$sfx"
New-Item -ItemType Directory -Force $out | Out-Null
$started = Get-Date
Set-Content -LiteralPath "$out\rc.txt" -Value "start=$($started.ToString('o'))"
$fail = 0
if (!$env:VSCMD_VER) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs = & $vswhere -version '[17.0,18.0)' -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
}
. (Join-Path $src 'scripts\densex\cl-deps-guard.ps1'); Assert-ClDepsPrefix $build
cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe `
    -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_COMMON=ON `
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF `
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_LLGUIDANCE=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON *> "$out\configure.log"
if ($LASTEXITCODE -ne 0) { throw "configure failed: $LASTEXITCODE" }
cmake --build $build --parallel $Jobs --target test-llama-archs test-llama-context *> "$out\build.log"
if ($LASTEXITCODE -ne 0) { throw "build failed: $LASTEXITCODE" }
$models = Join-Path $build 'qwen-models'
New-Item -ItemType Directory -Force -Path $models | Out-Null
& (Join-Path $build 'bin/test-llama-archs.exe') -a qwen35 -o $models *> "$out\gen.log"
$genRc = $LASTEXITCODE
"gen rc=$genRc" | Add-Content "$out\rc.txt"
if ($genRc -ne 0) { $fail++ }
# 本次執行必須真的產生模型：只看目錄裡有沒有舊的 gguf 不算。
$fresh = @(Get-ChildItem -LiteralPath $models -Filter '*.gguf' | Where-Object { $_.LastWriteTime -ge $started })
if (!$fresh.Count) { "gen produced no model this run" | Add-Content "$out\rc.txt"; $fail++ }
$ErrorActionPreference = 'Continue'
Remove-Item Env:DENSEX_GDN_DEFERRED -ErrorAction SilentlyContinue
& (Join-Path $build 'bin/test-llama-context.exe') --models $models --test '.*' -ngl 0 --fit off *> "$out\default.log"
$defaultRc = $LASTEXITCODE
"default rc=$defaultRc" | Add-Content "$out\rc.txt"
if ($defaultRc -ne 0) { $fail++ }
$env:DENSEX_GDN_DEFERRED = '0'
& (Join-Path $build 'bin/test-llama-context.exe') --models $models --test '.*' -ngl 0 --fit off *> "$out\off.log"
$offRc = $LASTEXITCODE
"off rc=$offRc" | Add-Content "$out\rc.txt"
if ($offRc -ne 0) { $fail++ }
Remove-Item Env:DENSEX_GDN_DEFERRED
if ($fail) {
    "CTXTEST_FAILED ($fail failing step(s))" | Add-Content "$out\rc.txt"
    exit 1
}
'CTXTEST_FINISHED' | Add-Content "$out\rc.txt"
