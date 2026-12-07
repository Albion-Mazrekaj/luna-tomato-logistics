# Overnight improvement loop for the Luna Tomato advanced track.
#
# Usage (from the repo folder, in PowerShell):
#     powershell -ExecutionPolicy Bypass -File .\run_overnight.ps1
#     powershell -ExecutionPolicy Bypass -File .\run_overnight.ps1 -Rounds 3 -Workers 11
#
# Each round uses a new seed and runs three passes:
#   1. --only-unmatched : new Moon-orbit options for Earth orbits with no transfer yet
#   2. GTO retries      : re-optimise GTO transfers above -GtoRetryAbove m/s (GEO has plateaued)
#   3. LEO retries      : re-optimise LEO transfers above -LeoRetryAbove m/s
# Every pass keeps only improvements: trajectories are cached, and submission_advanced.json
# is rewritten only when the new total beats the old one. Stop any time with Ctrl+C;
# nothing finished is lost. Output is also appended to data\processed\overnight.log.

param(
    [string]$Python = "python",   # pass -Python <path> if python is not on PATH
    [int]$Workers = 11,
    [int]$Rounds = 10,
    [int]$PerEarthUnmatched = 3,
    [double]$GtoRetryAbove = 1150,
    [double]$LeoRetryAbove = 4000,
    [int]$FirstSeed = 101
)

Set-Location -Path $PSScriptRoot
$env:PYTHONUNBUFFERED = "1"   # show progress lines immediately
$log = Join-Path $PSScriptRoot "data\processed\overnight.log"

function Run-Pass([string]$Title, [string[]]$PassArgs) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $header = "`n===== $stamp  $Title  ====="
    Write-Host $header -ForegroundColor Cyan
    Add-Content -Path $log -Value $header
    & $Python main_advanced.py @PassArgs 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        Add-Content -Path $log -Value $line
    }
}

for ($r = 0; $r -lt $Rounds; $r++) {
    $seed = $FirstSeed + $r
    Write-Host "`n########## Round $($r + 1) of $Rounds  (seed $seed) ##########" -ForegroundColor Yellow

    Run-Pass "Round $($r + 1): fill unmatched Earth orbits" @(
        "--only-unmatched", "--per-earth", "$PerEarthUnmatched",
        "--seed", "$seed", "--workers", "$Workers")

    Run-Pass "Round $($r + 1): re-optimise weak GTO transfers" @(
        "--earth-ids", "230,280-299", "--per-earth", "0", "--retry-above", "$GtoRetryAbove", "--gen", "200",
        "--seed", "$seed", "--workers", "$Workers")

    Run-Pass "Round $($r + 1): re-optimise weak LEO transfers" @(
        "--earth-ids", "0-229,231-259,300-399", "--per-earth", "0", "--retry-above", "$LeoRetryAbove",
        "--seed", "$seed", "--workers", "$Workers")
}

Write-Host "`nAll rounds finished. Best submission: data\processed\submission_advanced.json" -ForegroundColor Green
