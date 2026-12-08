$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force "logs" | Out-Null
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
Start-Transcript -Path (Join-Path $Root "logs\install.log") -Force | Out-Null
Write-Host ""
Write-Host "=== GazeMouse: установка ===" -ForegroundColor Cyan
Write-Host "Папка проекта: $Root"

function Get-PythonCandidates {
    $list = @()
    foreach ($v in "3.12", "3.11", "3.10", "3.13") {
        try {
            $p = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { $list += $p.Trim() }
        } catch {}
    }
    foreach ($c in "python", "python3") {
        $cmd = Get-Command $c -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike "*WindowsApps*") {
            $ver = & $cmd.Source -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($ver -match '^3\.(9|10|11|12|13)$') { $list += $cmd.Source }
        }
    }
    return $list | Select-Object -Unique
}

$ok = $false
if (Test-Path $VPy) {
    Write-Host "Найдено существующее окружение .venv — проверяю…"
    & $VPy -c "import mediapipe, cv2, numpy, PIL, matplotlib" 2>$null
    if ($LASTEXITCODE -eq 0) { $ok = $true; Write-Host "Окружение в порядке." -ForegroundColor Green }
    else { Write-Host "Окружение неполное — переустанавливаю зависимости."; & $VPy -m pip install -r requirements.txt; if ($LASTEXITCODE -eq 0) { $ok = $true } }
}

if (-not $ok) {
    $cands = Get-PythonCandidates
    if (-not $cands) {
        Write-Host "Python 3.10–3.13 не найден." -ForegroundColor Yellow
        $ans = Read-Host "Установить Python 3.12 через winget? (Y/N)"
        if ($ans -match '^[YyДд]') {
            winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
            $cands = Get-PythonCandidates
        }
    }
    foreach ($py in $cands) {
        Write-Host ""
        Write-Host "--- Пробую Python: $py" -ForegroundColor Cyan
        & $py --version
        if (Test-Path ".venv") { Remove-Item -Recurse -Force ".venv" }
        & $py -m venv .venv
        if (-not (Test-Path $VPy)) { Write-Host "Не удалось создать venv"; continue }
        & $VPy -m pip install --upgrade pip --quiet
        & $VPy -m pip install -r requirements.txt
        if ($LASTEXITCODE -eq 0) {
            & $VPy -c "import mediapipe, cv2; print('mediapipe', mediapipe.__version__, '| opencv', cv2.__version__)"
            if ($LASTEXITCODE -eq 0) { $ok = $true; break }
        }
        Write-Host "Установка с этим Python не удалась, пробую следующий…" -ForegroundColor Yellow
    }
}

$status = [ordered]@{ install = $ok; unit_tests = $null; ui_selftest = $null; camera = $null }
if ($ok) {
    Write-Host ""
    Write-Host "=== Проверка 1/3: модульные тесты ===" -ForegroundColor Cyan
    & $VPy -m pytest -q -m "not slow"
    $status.unit_tests = ($LASTEXITCODE -eq 0)

    Write-Host ""
    Write-Host "=== Проверка 2/3: самопроверка интерфейса с виртуальным пользователем (~1.5 мин) ===" -ForegroundColor Cyan
    & $VPy -m pytest -q -m slow -p no:cacheprovider
    $status.ui_selftest = ($LASTEXITCODE -eq 0)

    Write-Host ""
    Write-Host "=== Проверка 3/3: камера и MediaPipe (5 с, посмотрите в камеру) ===" -ForegroundColor Cyan
    & $VPy -m gazemouse check
    $status.camera = ($LASTEXITCODE -eq 0)
}
$status | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Root "logs\install_status.json")
Write-Host ""
Write-Host "=== ИТОГ ===" -ForegroundColor Cyan
foreach ($k in $status.Keys) {
    $v = $status[$k]
    $c = if ($v -eq $true) { "Green" } elseif ($v -eq $false) { "Red" } else { "Yellow" }
    Write-Host ("  {0,-12} {1}" -f $k, $v) -ForegroundColor $c
}
if ($ok -and $status.camera) { Write-Host "Готово! Теперь запустите 2_push_to_github.bat, затем 3_demo_session.bat" -ForegroundColor Green }
Stop-Transcript | Out-Null
