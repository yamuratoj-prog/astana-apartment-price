# Запуск проекта одной командой (Windows PowerShell 5.1+ / PowerShell 7):
#     .\run.ps1
# Если PowerShell ругается на политику выполнения скриптов - запустите run.bat
# (двойной клик) или выполните:  powershell -ExecutionPolicy Bypass -File .\run.ps1
#
# Скрипт сам создаёт .venv, ставит зависимости, генерирует данные, обучает модель
# (если её ещё нет) и запускает сайт на http://localhost:8000
param(
    [switch]$Retrain,      # обучить модель заново, даже если она уже есть
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"                       # чтобы кириллица в консоли не ломалась
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"

function Run-Checked {
    # Нативные команды не бросают исключение сами, поэтому проверяем код возврата.
    param([string]$Title, [scriptblock]$Command)
    Write-Host "==> $Title" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Ошибка на шаге: $Title (код $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

# 1. Виртуальное окружение
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    $basePython = Get-Command python -ErrorAction SilentlyContinue
    if (-not $basePython) { $basePython = Get-Command py -ErrorAction SilentlyContinue }
    if (-not $basePython) {
        Write-Host "Python не найден. Установите Python 3.11+ с python.org (галочка Add to PATH)." -ForegroundColor Red
        exit 1
    }
    Run-Checked "Создаю виртуальное окружение .venv" { & $basePython.Source -m venv .venv }
}

# 2. Зависимости (повторно ставим только если requirements.txt менялся)
$marker = Join-Path $PSScriptRoot ".venv\.deps-installed"
$needInstall = (-not (Test-Path $marker)) -or
    ((Get-Item "requirements.txt").LastWriteTime -gt (Get-Item $marker).LastWriteTime)
if ($needInstall) {
    Run-Checked "Устанавливаю зависимости (первый раз 1-3 минуты)" {
        & $venvPython -m pip install --disable-pip-version-check -r requirements.txt
    }
    New-Item -ItemType File -Path $marker -Force | Out-Null
}

# 3. Данные и модель
$csv = "data\sample\apartments_synthetic.csv"
if (-not (Test-Path $csv)) {
    Run-Checked "Генерирую синтетические данные" { & $venvPython scripts\generate_synthetic_data.py }
}
if ($Retrain -or -not (Test-Path "models\model.joblib")) {
    Run-Checked "Обучаю модель (около минуты)" { & $venvPython -m astana_price.train --data $csv }
}

# 4. Открываем браузер, когда сервер поднимется, и запускаем сервер
Start-Job -ArgumentList $Port -ScriptBlock {
    param($p)
    for ($i = 0; $i -lt 60; $i++) {
        try {
            Invoke-WebRequest "http://localhost:$p/health" -UseBasicParsing -TimeoutSec 2 | Out-Null
            Start-Process "http://localhost:$p"
            return
        } catch { Start-Sleep -Seconds 1 }
    }
} | Out-Null

Write-Host "==> Сайт: http://localhost:$Port   (остановить: Ctrl+C)" -ForegroundColor Green
& $venvPython -m uvicorn astana_price.api.main:app --host 127.0.0.1 --port $Port
