# golden.txt 的備份與原子寫入（D5-fix2）。
# 目的：備份或寫入失敗時一定要拋錯，不能讓 regress 繼續到 REGRESS_PASS。
# 呼叫端負責傳入實際路徑；測試會把路徑指到 .tmp 下的假目錄。

function Read-GoldenMap {
    param([Parameter(Mandatory)][string]$Path)

    $map = [ordered]@{}
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { return $map }
    foreach ($line in @(Get-Content -LiteralPath $Path -ErrorAction Stop)) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $eq = $line.IndexOf('=')
        if ($eq -lt 1) { throw "golden file has a malformed line: $line" }
        $key = $line.Substring(0, $eq).Trim()
        $value = $line.Substring($eq + 1).Trim()
        if (!$key) { throw "golden file has an empty key: $line" }
        $map[$key] = $value
    }
    return $map
}

function Backup-GoldenFile {
    param(
        [Parameter(Mandatory)][string]$Source,
        [Parameter(Mandatory)][string]$BackupDir,
        [Parameter(Mandatory)][string]$Name
    )

    if (!(Test-Path -LiteralPath $Source -PathType Leaf)) { return }
    New-Item -ItemType Directory -Force -Path $BackupDir -ErrorAction Stop | Out-Null
    $dest = Join-Path $BackupDir $Name
    Copy-Item -LiteralPath $Source -Destination $dest -Force -ErrorAction Stop
    if (!(Test-Path -LiteralPath $dest -PathType Leaf)) { throw "backup did not create $dest" }
    $srcHash = (Get-FileHash -LiteralPath $Source -Algorithm SHA256 -ErrorAction Stop).Hash
    $bakHash = (Get-FileHash -LiteralPath $dest -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($srcHash -ne $bakHash) {
        throw "backup SHA256 mismatch: $Source ($srcHash) != $dest ($bakHash)"
    }
}

function Replace-GoldenFile {
    param(
        [Parameter(Mandatory)][string]$Source,
        [Parameter(Mandatory)][string]$Destination
    )

    if (!(Test-Path -LiteralPath $Source -PathType Leaf)) { throw "replacement source missing: $Source" }
    $srcHash = (Get-FileHash -LiteralPath $Source -Algorithm SHA256 -ErrorAction Stop).Hash
    if (Test-Path -LiteralPath $Destination -PathType Leaf) {
        # File.Replace 是單一檔案系統操作，不會先刪目的檔；PS 5.1 與 7 都有這個 .NET API。
        [System.IO.File]::Replace($Source, $Destination, [NullString]::Value)
    } else {
        [System.IO.File]::Move($Source, $Destination)
    }
    if (!(Test-Path -LiteralPath $Destination -PathType Leaf)) { throw "replacement did not create $Destination" }
    $dstHash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($srcHash -ne $dstHash) { throw "replacement SHA256 mismatch: $Source ($srcHash) != $Destination ($dstHash)" }
}

function Commit-GoldenRecord {
    param(
        [Parameter(Mandatory)][string]$Dir,
        [string]$KldTmp = '',
        [Parameter(Mandatory)][System.Collections.IDictionary]$Map,
        [Parameter(Mandatory)][string]$BackupDir
    )

    $kld = Join-Path $Dir 'golden_base.kld'
    if ($KldTmp) {
        if (!(Test-Path -LiteralPath $KldTmp -PathType Leaf)) { throw "KLD staging file missing: $KldTmp" }
        if ((Get-Item -LiteralPath $KldTmp -ErrorAction Stop).Length -le 0) { throw "KLD staging file is empty: $KldTmp" }
    }
    New-Item -ItemType Directory -Force -Path $BackupDir -ErrorAction Stop | Out-Null
    Backup-GoldenFile -Source (Join-Path $Dir 'golden.txt') -BackupDir $BackupDir -Name 'golden.txt'
    if ($KldTmp) {
        Backup-GoldenFile -Source $kld -BackupDir $BackupDir -Name 'golden_base.kld'
    }

    $kldReplaced = $false
    try {
        if ($KldTmp) {
            Replace-GoldenFile -Source $KldTmp -Destination $kld
            $kldReplaced = $true
        }
        Write-GoldenAtomic -Path (Join-Path $Dir 'golden.txt') -Map $Map
    } catch {
        # golden.txt 寫失敗時，把已替換的 KLD 從備份還原，避免半套基準。
        if ($kldReplaced) {
            $bakKld = Join-Path $BackupDir 'golden_base.kld'
            if (Test-Path -LiteralPath $bakKld -PathType Leaf) {
                $restore = Join-Path $Dir ("golden_base.kld.restore." + [guid]::NewGuid().ToString('N'))
                Copy-Item -LiteralPath $bakKld -Destination $restore -ErrorAction Stop
                Replace-GoldenFile -Source $restore -Destination $kld
            }
        }
        throw
    }
    return $BackupDir
}

function Write-GoldenAtomic {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][System.Collections.IDictionary]$Map
    )

    if ($Map.Count -eq 0) { throw "refusing to write an empty golden file: $Path" }
    if (Test-Path -LiteralPath $Path -PathType Container) { throw "golden path is a directory: $Path" }
    $dir = Split-Path -Parent $Path
    if (!(Test-Path -LiteralPath $dir -PathType Container)) { throw "golden directory does not exist: $dir" }

    $expected = @($Map.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" })
    $tmp = Join-Path $dir ("golden.txt.tmp." + [guid]::NewGuid().ToString('N'))
    try {
        Set-Content -LiteralPath $tmp -Value $expected -Encoding utf8 -ErrorAction Stop
        $readback = Read-GoldenMap -Path $tmp
        if ($readback.Count -ne $Map.Count) {
            throw "golden readback key count mismatch: expected $($Map.Count), got $($readback.Count)"
        }
        foreach ($key in $Map.Keys) {
            if (!$readback.Contains($key) -or $readback[$key] -ne $Map[$key]) {
                throw "golden readback mismatch for key '$key'"
            }
        }
        Replace-GoldenFile -Source $tmp -Destination $Path
        $final = Read-GoldenMap -Path $Path
        if ($final.Count -ne $Map.Count) { throw "golden final key count mismatch after replace" }
        foreach ($key in $Map.Keys) {
            if (!$final.Contains($key) -or $final[$key] -ne $Map[$key]) {
                throw "golden final content mismatch for key '$key' after replace"
            }
        }
    } finally {
        if (Test-Path -LiteralPath $tmp -PathType Leaf) {
            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
        }
    }
}
