[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    if (!(Test-Path -LiteralPath ".venv\Scripts\python.exe") -or !(Test-Path -LiteralPath "frontend\dist\index.html")) {
        throw "Run .\Setup-VeriPixel.ps1 first to install dependencies and build the dashboard."
    }
    Write-Host "Open http://127.0.0.1:8000 in your browser. Press Ctrl+C here to stop VeriPixel."
    & .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
    if ($LASTEXITCODE -ne 0) { throw "The local server exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
}
