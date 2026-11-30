# CPU-only llama_context state tests (save/load/copy/rollback/replay...) on the generated Qwen35 dummy model, default
# (deferred on for qwen35 since 2026-11-10) and with DENSEX_GDN_DEFERRED=0 (Claude 2026-11-10; adapted from wt-draftwin/tests/run-draft-window-cpu.ps1).
# No GPU. Output: DenseX\bench\results\ctxtest\{default,off}.log ; last line CTXTEST_FINISHED.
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
if (!(Get-ChildItem -LiteralPath $models -Filter '*.gguf')) { throw 'No Qwen model was generated' }
$ErrorActionPreference = 'Continue'
Remove-Item Env:DENSEX_GDN_DEFERRED -ErrorAction SilentlyContinue
& (Join-Path $build 'bin/test-llama-context.exe') --models $models --test '.*' -ngl 0 --fit off *> "$out\default.log"
"default rc=$LASTEXITCODE" | Add-Content "$out\rc.txt"
$env:DENSEX_GDN_DEFERRED = '0'
& (Join-Path $build 'bin/test-llama-context.exe') --models $models --test '.*' -ngl 0 --fit off *> "$out\off.log"
"off rc=$LASTEXITCODE" | Add-Content "$out\rc.txt"
Remove-Item Env:DENSEX_GDN_DEFERRED
'CTXTEST_FINISHED' | Add-Content "$out\rc.txt"
