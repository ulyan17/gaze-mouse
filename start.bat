@echo off
rem Gaze Mouse — запуск в Windows.
rem 1) находит Python 3.12 (или 3.11/3.13) через py-лаунчер или PATH;
rem 2) создаёт локальное окружение .venv в папке программы (глобальное окружение не меняется);
rem 3) устанавливает проверенные версии зависимостей из requirements.txt;
rem 4) проверяет/скачивает модель MediaPipe в папку models;
rem 5) запускает программу; ошибки пишутся в logs\start.log, окно не закрывается при ошибке.
chcp 65001 >nul
setlocal EnableExtensions
title Gaze Mouse
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "logs" mkdir "logs"
set "LOG=%~dp0logs\start.log"
echo ==== %DATE% %TIME% ==== >> "%LOG%"
set "VPY=%~dp0.venv\Scripts\python.exe"

if exist "%VPY%" (
    "%VPY%" -c "import gazemouse, mediapipe, cv2, PySide6" >> "%LOG%" 2>&1
    if not errorlevel 1 goto model
    echo Окружение неполное — устанавливаю зависимости заново...
    goto install
)

set "PY="
for %%V in (3.12 3.11 3.13) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined PY (
            echo %%P | find /i "WindowsApps" >nul || (
                "%%P" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY="%%P""
            )
        )
    )
)
if not defined PY (
    echo.
    echo Не найден Python 3.10–3.13. Установите Python 3.12 с https://www.python.org/downloads/
    echo ^(при установке отметьте «Add python.exe to PATH»^) и запустите start.bat снова.
    echo Python not found >> "%LOG%"
    pause
    exit /b 1
)
echo Используется: %PY%
echo Создание окружения .venv ...
%PY% -m venv ".venv" >> "%LOG%" 2>&1
if not exist "%VPY%" (
    echo Не удалось создать окружение .venv. Подробности: logs\start.log
    pause
    exit /b 1
)

:install
echo Установка зависимостей (первый запуск занимает несколько минут)...
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1
"%VPY%" -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 (
    echo Ошибка установки зависимостей. Проверьте подключение к интернету. Подробности: logs\start.log
    pause
    exit /b 1
)

:model
"%VPY%" -m gazemouse.setup_model >> "%LOG%" 2>&1
if errorlevel 1 (
    echo Не удалось подготовить модель MediaPipe. Подробности: logs\start.log
    type "%LOG%" | more
    pause
    exit /b 1
)

echo Запуск Gaze Mouse...
"%VPY%" -m gazemouse %* 2>> "%LOG%"
if errorlevel 1 (
    echo.
    echo Программа завершилась с ошибкой. Подробности: logs\start.log
    pause
    exit /b 1
)
endlocal
