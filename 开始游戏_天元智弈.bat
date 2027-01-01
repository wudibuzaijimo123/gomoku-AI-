@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "training\.venv\Scripts\python.exe" (
    "training\.venv\Scripts\python.exe" "launch_game.py"
) else (
    python "launch_game.py"
)
