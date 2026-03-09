# DomainMind - Run the app (PowerShell)
# Double-click this file or run: powershell -ExecutionPolicy Bypass -File run.ps1

$ProjectRoot = $PSScriptRoot
if (-not $ProjectRoot) { $ProjectRoot = Get-Location }

Set-Location $ProjectRoot

$Py = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "ERROR: .venv not found. Run setup first (see RUN_COMMANDS.md)." -ForegroundColor Red
    Write-Host "  cd $ProjectRoot"
    Write-Host "  python -m venv .venv"
    Write-Host "  .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

& $Py main.py
