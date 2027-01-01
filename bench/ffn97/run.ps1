param(
    [Parameter(Mandatory)][string]$Model,
    [string]$Name = 'run',
    [switch]$Smoke,
    [switch]$Recheck128
)
$ErrorActionPreference = 'Stop'
if ($Name -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid output name' }
$root = Join-Path $PSScriptRoot '../results/ffn97'
$exe = Join-Path $root 'ffn97.exe'
$prefix = Join-Path $root $Name
if (Test-Path "$prefix-*") { throw 'Choose a new output name' }
$expected = '63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262'
if ((Get-FileHash -LiteralPath $Model).Hash -ne $expected) { throw 'Wrong ISTA GGUF' }
if ($Smoke -and $Recheck128) { throw 'Select only one mode' }
$flags = @()
if ($Recheck128) { $flags += '--recheck128' }
if ($Smoke) { $flags += '--smoke' }
& $exe $Model $prefix @flags
if ($LASTEXITCODE) { throw "FFN benchmark failed: $LASTEXITCODE" }
if (!$Smoke) {
    python -B "$PSScriptRoot/report.py" $prefix @flags
    if ($LASTEXITCODE) { throw "Incomplete results: $LASTEXITCODE" }
}
