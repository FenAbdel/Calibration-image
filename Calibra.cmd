@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Follow the Windows setup instructions in README.md first.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "src\main.py"
