# Install the versioned hooks from .githooks into .git/hooks.
# Copies files only; core.hooksPath and the rest of the git config stay unchanged,
# so an existing hook of the same name is overwritten only after a backup.
param([string]$Repo = (Split-Path $PSScriptRoot -Parent))
$ErrorActionPreference = 'Stop'
$gitDir = (& git -C $Repo rev-parse --git-common-dir).Trim()
if (!$gitDir) { throw "not a git work tree: $Repo" }
if (![IO.Path]::IsPathRooted($gitDir)) { $gitDir = Join-Path $Repo $gitDir }
$hooks = Join-Path $gitDir 'hooks'
New-Item -ItemType Directory -Force -Path $hooks | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($src in Get-ChildItem -LiteralPath (Join-Path $Repo '.githooks') -File) {
    $dst = Join-Path $hooks $src.Name
    if ((Test-Path -LiteralPath $dst) -and (Get-Content -LiteralPath $dst -Raw) -ne (Get-Content -LiteralPath $src.FullName -Raw)) {
        Copy-Item -LiteralPath $dst -Destination "$dst.bak-$stamp"
        Write-Host "backed up existing $($src.Name) to $($src.Name).bak-$stamp"
    }
    Copy-Item -LiteralPath $src.FullName -Destination $dst -Force
    Write-Host "installed $($src.Name) -> $dst"
}
Write-Host 'hooks installed (core.hooksPath unchanged)'
