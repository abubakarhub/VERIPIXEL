[CmdletBinding()]
param([string]$Python = "python")

$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)"
    if ($LASTEXITCODE -ne 0) { throw "Use a Python 3.11, 3.12 or 3.13 interpreter. Python 3.12 is verified." }
    if (!(Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
        & $Python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw "Python virtual environment creation failed." }
    }
    & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Python dependency installation failed." }
    & npm.cmd --prefix frontend ci
    if ($LASTEXITCODE -ne 0) { throw "Frontend dependency installation failed." }
    & npm.cmd --prefix frontend run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed." }
    try {
        & (Join-Path $PSScriptRoot "scripts/Install-AiModel.ps1")
    } catch {
        Write-Warning "AI model setup failed. Edit analysis is ready. Rerun scripts/Install-AiModel.ps1 to enable the AI check."
    }
    Write-Host "VeriPixel is ready. Run .\Start-VeriPixel.ps1"
} finally {
    Pop-Location
}
