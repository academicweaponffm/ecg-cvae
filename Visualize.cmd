@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create .venv and install requirements first. See README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u generate.py --window %*
if errorlevel 1 (
  echo ECG generation failed. See the error above.
  pause
  exit /b 1
)
