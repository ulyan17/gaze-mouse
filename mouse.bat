@echo off
chcp 65001 >nul
title GazeMouse - mouse
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist .venv\Scripts\python.exe (echo Run 1_install.bat first & pause & exit /b 1)
.venv\Scripts\python.exe -m gazemouse mouse %*
pause
