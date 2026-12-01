<#
.SYNOPSIS
    Saves your Alpaca PAPER keys as user environment variables and checks that they work.

.DESCRIPTION
    Prompts for the key ID and the secret with masked input (nothing is echoed, nothing is
    written to a file or to the history), then stores them as user environment variables
    APCA_API_KEY_ID and APCA_API_SECRET_KEY, the only place the bot reads them from
    (GUARDRAILS rule 18). Only paper keys are accepted: Alpaca paper key IDs start with "PK";
    live keys ("AK...") are refused, because live trading stays behind the two-key interlock.

    It then calls the Alpaca paper API once (GET /v2/account, read-only) and prints the account
    status and equity, never the keys.

    New windows and apps see the variables after this script; restart Claude or open a new
    terminal for them to pick them up.

.EXAMPLE
    .\scripts\setup_alpaca.ps1
.EXAMPLE
    .\scripts\setup_alpaca.ps1 -Remove
#>
[CmdletBinding()]
param(
    # Delete the saved keys instead of setting them.
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$names = @("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")

if ($Remove) {
    foreach ($name in $names) {
        [Environment]::SetEnvironmentVariable($name, $null, "User")
        Remove-Item "Env:$name" -ErrorAction SilentlyContinue
    }
    Write-Host "Alpaca keys removed from your user environment."
    return
}

function Read-Secret([string]$Prompt) {
    $secure = Read-Host -Prompt $Prompt -AsSecureString
    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer).Trim()
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
    }
}

Write-Host "Paste your Alpaca PAPER keys (alpaca.markets > Paper Trading > API keys)."
Write-Host "Input is hidden. Live keys are refused."
$keyId = Read-Secret "API key ID"
$secret = Read-Secret "API secret key"

if (-not $keyId -or -not $secret) {
    throw "Both the key ID and the secret are needed. Nothing was saved."
}
if (-not $keyId.StartsWith("PK")) {
    throw "That key ID does not start with 'PK', so it is not a paper key. Nothing was saved."
}

$headers = @{ "APCA-API-KEY-ID" = $keyId; "APCA-API-SECRET-KEY" = $secret }
try {
    $account = Invoke-RestMethod -Uri "https://paper-api.alpaca.markets/v2/account" `
        -Headers $headers -Method Get -TimeoutSec 20
}
catch {
    throw "Alpaca refused the keys or could not be reached ($($_.Exception.Message)). Nothing was saved."
}

[Environment]::SetEnvironmentVariable("APCA_API_KEY_ID", $keyId, "User")
[Environment]::SetEnvironmentVariable("APCA_API_SECRET_KEY", $secret, "User")
$env:APCA_API_KEY_ID = $keyId
$env:APCA_API_SECRET_KEY = $secret
$keyId = $null
$secret = $null

Write-Host ""
Write-Host "Saved. Alpaca paper account: status $($account.status), equity $($account.equity) $($account.currency)."
if ([decimal]$account.equity -gt 1000) {
    Write-Host "Note: the bot sizes trades from this equity. To paper trade a `$50 or `$100 account,"
    Write-Host "reset the paper balance to that amount in the Alpaca dashboard first."
}
Write-Host "Next: .\scripts\run_backtest_and_paper.ps1"
