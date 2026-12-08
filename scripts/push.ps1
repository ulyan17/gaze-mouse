param([string]$Message = "")
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force "logs" | Out-Null
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
Start-Transcript -Path (Join-Path $Root "logs\push.log") -Append | Out-Null
$Remote = "https://github.com/ulyan17/gaze-mouse.git"
Write-Host ""
Write-Host "=== GazeMouse: отправка в GitHub ($Remote) ===" -ForegroundColor Cyan
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Git не установлен." -ForegroundColor Yellow
    $ans = Read-Host "Установить Git через winget? (Y/N)"
    if ($ans -match '^[YyДд]') {
        winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Host "Git недоступен — отправка отменена" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
}
if (-not (Test-Path ".git")) {
    git init -b main
    git remote add origin $Remote
}
if (-not (git config user.name)) { git config user.name "ulyan17" }
if (-not (git config user.email)) { git config user.email "ulyan17@users.noreply.github.com" }
git fetch origin main 2>$null
$hasRemote = ($LASTEXITCODE -eq 0)
git rev-parse --verify HEAD 2>$null | Out-Null
$hasLocal = ($LASTEXITCODE -eq 0)
if ($hasRemote -and -not $hasLocal) { git reset --mixed origin/main | Out-Null }
git add -A
if (-not $Message) { $Message = "GazeMouse: обновление" }
$trailer = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_01BqxqySB8Xkf4PpzwsToni4"
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    git commit -m $Message -m $trailer
} else { Write-Host "Новых изменений нет." }
if ($hasRemote -and $hasLocal) { git pull --rebase origin main }
git push -u origin main
if ($LASTEXITCODE -eq 0) {
    Write-Host "Отправлено: https://github.com/ulyan17/gaze-mouse" -ForegroundColor Green
} else {
    Write-Host "Отправка не удалась. Если открылось окно входа GitHub — войдите и запустите скрипт ещё раз." -ForegroundColor Red
}
git log --oneline -5
Stop-Transcript | Out-Null
