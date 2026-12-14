# 原生程式呼叫的共用 helper。PowerShell 的 $LASTEXITCODE 是全域自動變數：在函式裡直接讀
# 會先看到同名的區域變數，所以在函式裡設定它會遮蔽原生命令寫回的全域值（實測：正常退出 7
# 卻在函式裡讀到 0）。這裡不設定 $LASTEXITCODE，改成先放哨兵值到全域、呼叫後讀全域，
# 才能同時分辨「跑完退出 N」與「根本沒啟動」（沒啟動時值仍是哨兵）。

$script:NativeRunSentinel = -9001

function Invoke-NativeChecked([string]$Exe, [string[]]$ArgList, [string]$LogPath) {
    if (!(Test-Path -LiteralPath $Exe -PathType Leaf)) {
        return [pscustomobject]@{ rc = -1; note = "missing exe: $Exe" }
    }
    $global:LASTEXITCODE = $script:NativeRunSentinel
    try {
        & $Exe @ArgList *> $LogPath
    } catch {
        # 檔案存在但不能執行（格式錯誤、權限）：一樣視為沒有啟動。
        return [pscustomobject]@{ rc = -1; note = "process did not start: $($_.Exception.Message)" }
    }
    $rc = $global:LASTEXITCODE
    if ($rc -eq $script:NativeRunSentinel) {
        return [pscustomobject]@{ rc = -1; note = 'process did not start' }
    }
    return [pscustomobject]@{ rc = $rc; note = '' }
}

function Invoke-CommandChecked([string]$Name, [string[]]$ArgList, [string]$LogPath) {
    if (!(Get-Command $Name -ErrorAction SilentlyContinue)) {
        return [pscustomobject]@{ rc = -1; note = "$Name not found" }
    }
    $global:LASTEXITCODE = $script:NativeRunSentinel
    try {
        & $Name @ArgList *> $LogPath
    } catch {
        return [pscustomobject]@{ rc = -1; note = "$Name did not start: $($_.Exception.Message)" }
    }
    $rc = $global:LASTEXITCODE
    if ($rc -eq $script:NativeRunSentinel) {
        return [pscustomobject]@{ rc = -1; note = "$Name did not start" }
    }
    return [pscustomobject]@{ rc = $rc; note = '' }
}
