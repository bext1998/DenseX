$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot/../.."
$vs = & "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -version '[17.0,18.0)' -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
& "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
$out = "bench/results/ffn97"
New-Item -ItemType Directory -Force $out | Out-Null
cl /nologo /utf-8 /std:c++17 /MD /EHsc /O2 /arch:AVX2 /openmp /Iggml/include /Iggml/src bench/ffn97/ffn97.cpp "/Fo$out/ffn97.obj" "/Fe$out/ffn97.exe" /link /LIBPATH:build/cpu-tests-ffn97/ggml/src ggml-cpu.lib ggml-base.lib ggml.lib advapi32.lib
exit $LASTEXITCODE
