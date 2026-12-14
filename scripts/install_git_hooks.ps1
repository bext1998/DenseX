# 把版控的 .githooks 安裝到 git 的 hooks 目錄。
# 安裝位置用 `git rev-parse --git-path hooks` 解析，所以設了 core.hooksPath 的 clone 會裝到該位置。
# 若同名的既有 hook 不是本專案的版本，會保留成 <name>.local（pre-push 會先叫用它），不靜默丟掉。
param([string]$Repo = (Split-Path $PSScriptRoot -Parent))
$ErrorActionPreference = 'Stop'
$hooksRel = (& git -C $Repo rev-parse --git-path hooks).Trim()
if (!$hooksRel) { throw "not a git work tree: $Repo" }
$hooks = if ([IO.Path]::IsPathRooted($hooksRel)) { $hooksRel } else { Join-Path $Repo $hooksRel }
New-Item -ItemType Directory -Force -Path $hooks | Out-Null
$custom = (& git -C $Repo config --get core.hooksPath) 2>$null
if ($LASTEXITCODE -eq 0 -and $custom) { Write-Host "core.hooksPath=$custom（已依此解析安裝位置）" }

foreach ($src in Get-ChildItem -LiteralPath (Join-Path $Repo '.githooks') -File) {
    $dst = Join-Path $hooks $src.Name
    if (Test-Path -LiteralPath $dst) {
        $old = Get-Content -LiteralPath $dst -Raw
        $new = Get-Content -LiteralPath $src.FullName -Raw
        if ($old -eq $new) {
            Write-Host "already installed: $($src.Name)"
            continue
        }
        if ($old -notmatch 'check_commit_messages\.py') {
            # 別人的 hook：保留成 <name>.local，pre-push 會先叫用它，不會被蓋掉。
            $local = "$dst.local"
            if (Test-Path -LiteralPath $local) {
                # 兩個都不是本專案的 hook：再覆蓋會讓其中一個保護消失，交回人處理。
                throw "both $($src.Name) and $($src.Name).local exist and $($src.Name) is not this project's hook; resolve manually (refusing to overwrite)"
            }
            Move-Item -LiteralPath $dst -Destination $local
            Write-Host "kept existing hook as $($src.Name).local (chained before the new hook)"
        }
    }
    Copy-Item -LiteralPath $src.FullName -Destination $dst -Force
    Write-Host "installed $($src.Name) -> $dst"
}
Write-Host "hooks installed in $hooks"
