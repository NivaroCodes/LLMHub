# Автоматический запуск LLMHub вместе с PostgreSQL, Redis и Prometheus
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

function Test-DockerReady {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    docker info 2>$null | Out-Null
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prev
    return $ok
}

# 1. Проверяем, запущен ли Docker Daemon; если нет — стартуем Docker Desktop
if (-not (Test-DockerReady)) {
    Write-Host "Docker не запущен. Запускаю Docker Desktop..." -ForegroundColor Yellow
    $dockerExe = "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
    if (-not (Test-Path $dockerExe)) {
        Write-Error "Docker Desktop не найден по пути: $dockerExe"
        exit 1
    }
    Start-Process $dockerExe
    Write-Host "Ожидаю готовности Docker..." -ForegroundColor Yellow
    while (-not (Test-DockerReady)) {
        Start-Sleep -Seconds 3
    }
}

# 2. Поднимаем Postgres, Redis, Prometheus и ждём healthcheck
Write-Host "Поднимаю контейнеры (Postgres, Redis, Prometheus)..." -ForegroundColor Cyan
docker compose up -d --wait
if ($LASTEXITCODE -ne 0) {
    Write-Host "Обнаружены устаревшие контейнеры/сеть, пересоздаю стек..." -ForegroundColor Yellow
    docker compose down
    docker compose up -d --wait
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Не удалось поднять docker compose"
        exit 1
    }
}

# 3. Запускаем FastAPI-сервер
Write-Host "Запускаю LLMHub на http://127.0.0.1:8000 ..." -ForegroundColor Green
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
