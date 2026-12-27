@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Python environment missing. Follow "Set up" in README.md first.
  pause
  exit /b 1
)
echo DefectVision is starting. The browser opens when it is ready, usually within 15 seconds.
echo Close this window to stop it.
.venv\Scripts\python.exe -m defectvision.server --open
pause
