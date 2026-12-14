@echo off
rem Gaze Mouse — воспроизведение вычислительных экспериментов (Windows).
rem Камера и реальная мышь не используются: все данные порождает геометрический симулятор.
rem
rem   run_experiments.bat           полный прогон (около 1.5-2.5 ч на 2 ядрах), графики, отчёт, проверка README
rem   run_experiments.bat --quick   сокращённый прогон для проверки (5-10 мин)
rem
rem Нужны зависимости из requirements-dev.txt (scipy, plotly — только для экспериментов).
rem Сценарий на Windows не запускался в рамках этой работы; при ошибке см. вывод в окне.
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=py -3.12"
set "MODE=--full"
if /I "%~1"=="--quick" set "MODE=--quick"
%PY% -c "import scipy, plotly, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo Не найдены scipy/plotly/matplotlib. Установите: %PY% -m pip install -r requirements-dev.txt
    pause
    exit /b 1
)
%PY% tools\reproduce_experiments.py %MODE% || goto err
%PY% tools\generate_figures.py --all || goto err
%PY% tools\build_interactive_report.py || goto err
%PY% tools\build_results_doc.py || goto err
%PY% tools\validate_readme.py || goto err
echo Готово. Таблицы: benchmarks\results\studies, графики: docs\assets\figures, отчёт: docs\interactive_report.html
pause
exit /b 0
:err
echo Ошибка при выполнении. Последняя команда завершилась с кодом %ERRORLEVEL%.
pause
exit /b 1
