@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv not found. Run setup first.
    echo   See RUN_COMMANDS.md
    pause
    exit /b 1
)
.venv\Scripts\python.exe main.py
pause
