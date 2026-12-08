$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force "logs" | Out-Null
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
Start-Transcript -Path (Join-Path $Root "logs\demo.log") -Append | Out-Null
if (-not (Test-Path $VPy)) {
    Write-Host "Окружение не установлено — сначала запускаю установку…" -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "install.ps1")
}
Write-Host ""
Write-Host "=== GazeMouse: демонстрационная сессия ===" -ForegroundColor Cyan
Write-Host "Сядьте напротив камеры. Программа пройдёт 6 этапов (~8 минут):"
Write-Host "  калибровка → тест точности → рисование → клавиатура → игра → управление курсором Windows"
Write-Host "Всё записывается: видео, скриншоты, журналы, графики."
Write-Host "Esc — пропустить этап, F10 — завершить управление курсором."
Read-Host "Нажмите Enter, чтобы начать"
& $VPy -m gazemouse demo
Write-Host ""
Write-Host "=== Подготовка результатов (сжатие видео, графики, отчёт) ===" -ForegroundColor Cyan
& $VPy tools\publish_session.py --latest
$last = Get-ChildItem sessions -Directory | Sort-Object Name | Select-Object -Last 1
Write-Host ""
Write-Host "=== Отправка результатов в GitHub ===" -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "push.ps1") -Message "Результаты испытаний: сессия $($last.Name)"
Write-Host ""
Write-Host "Готово. Отчёт: docs\results\$($last.Name)\README.md" -ForegroundColor Green
Stop-Transcript | Out-Null
