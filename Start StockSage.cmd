@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Install the local environment as described in README.md first.
  pause
  exit /b 1
)
set LOKY_MAX_CPU_COUNT=1
".venv\Scripts\python.exe" -m stocksage.api.admin local
if errorlevel 1 pause
