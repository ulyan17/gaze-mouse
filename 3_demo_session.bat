@echo off
chcp 65001 >nul
title GazeMouse - demo session
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\demo.ps1"
echo.
pause
