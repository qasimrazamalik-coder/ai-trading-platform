<#
.SYNOPSIS
    Backtests the bot at small balances, runs paper trading on Alpaca, and saves both.

.DESCRIPTION
    1. Backtest (offline, no keys needed): the diversified core and the breakout loop from
       your config, at each -Cash balance (default $50 and $100), over data\ohlc. Every run is
       saved under reports\backtests\<time>\ and appended to reports\backtests\history.csv.
    2. Paper trading (needs .\scripts\setup_alpaca.ps1 first): one step of the paper loop on
       your Alpaca paper account, or the continuous loop with -Paper loop.
    3. Saves the paper report to reports\paper\<date>.md; the trades themselves stay in the
       state file, which the weekly report and the dashboard read.

    For a daily paper step without this window open, use .\scripts\setup_schedule.ps1.

    Paper trading only. Nothing here touches the live-trading interlock.

.EXAMPLE
    .\scripts\run_backtest_and_paper.ps1
.EXAMPLE
    .\scripts\run_backtest_and_paper.ps1 -Cash 50,100,500 -Paper none
.EXAMPLE
    .\scripts\run_backtest_and_paper.ps1 -Paper loop
.EXAMPLE
    .\scripts\run_backtest_and_paper.ps1 -SkipBacktest
#>
[CmdletBinding()]
param(
    [string]$Config = "paper_core.json",
    [string[]]$Cash = @("50", "100"),
    # once: one paper step; loop: keep running (Ctrl+C to stop); none: backtest only.
    [ValidateSet("once", "loop", "none")]
    [string]$Paper = "once",
    # Skip the backtests and go straight to paper trading.
    [switch]$SkipBacktest
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "No virtualenv at .venv. Run: python -m venv .venv; .venv\Scripts\pip install -e '.[dev]'" }
if (-not (Test-Path $Config)) { throw "Config $Config not found." }

# Python writes progress to stderr; Windows PowerShell 5.1 would turn that into an error under
# "Stop". Run it with "Continue" and judge success by the exit code alone.
function Invoke-Python([string]$What, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $python @Arguments 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
    }
    if ($code -ne 0) { throw "$What failed (exit code $code)" }
}

if (-not $SkipBacktest) {
    Write-Host "== Backtest: diversified core at $($Cash -join ', ') dollars"
    Invoke-Python "core backtest" (@("-m", "quant_os_core.ops.bot_backtest", "--config", $Config, "--cash") + $Cash)

    Write-Host "== Backtest: breakout loop at $($Cash -join ', ') dollars"
    Invoke-Python "breakout backtest" (@("-m", "quant_os_core.ops.bot_backtest", "--config", $Config, "--breakout", "--cash") + $Cash)
    Write-Host "Saved under reports\backtests (history.csv compares every run)."
}

if ($Paper -eq "none") { return }

# Keys may have been saved after this window opened: read the user environment too.
foreach ($name in @("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")) {
    if (-not (Test-Path "Env:$name")) {
        $value = [Environment]::GetEnvironmentVariable($name, "User")
        if ($value) { Set-Item "Env:$name" $value }
    }
}
if (-not $env:APCA_API_KEY_ID -or -not $env:APCA_API_SECRET_KEY) {
    throw "Alpaca paper keys are not set. Run .\scripts\setup_alpaca.ps1 first."
}

if ($Paper -eq "loop") {
    Write-Host "== Paper trading loop on Alpaca paper (Ctrl+C to stop)"
    Invoke-Python "paper loop" @("-m", "quant_os_core.ops.run_paper", "--config", $Config)
    return
}

Write-Host "== Paper trading: one step on Alpaca paper"
Invoke-Python "paper step" @("-m", "quant_os_core.ops.run_paper", "--config", $Config, "--once")

$paperDir = Join-Path $root "reports\paper"
New-Item -ItemType Directory -Force $paperDir | Out-Null
$reportFile = Join-Path $paperDir ("{0}.md" -f (Get-Date -Format "yyyy-MM-dd"))
Invoke-Python "paper report" @("-m", "quant_os_core.ops.report", "--config", $Config, "--dry-run") |
    Out-File -Encoding utf8 $reportFile
Write-Host "Paper report saved to $reportFile"
Write-Host "Dashboard: .venv\Scripts\python -m quant_os_core.ops.dashboard --config $Config"
