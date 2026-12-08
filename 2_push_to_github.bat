@echo off
chcp 65001 >nul
title GazeMouse - push
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\push.ps1" -Message "GazeMouse 1.0: full prototype (tracking, calibration, blink clicks, filtering, demos, docs, tests)"
echo.
pause
