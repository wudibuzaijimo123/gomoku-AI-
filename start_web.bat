@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "training\.venv\Scripts\python.exe" (
    "training\.venv\Scripts\python.exe" "serve_game.py" %*
) else (
    python "serve_game.py" %*
)
pause
