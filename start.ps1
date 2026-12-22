# Автоматический запуск LLMHub вместе с PostgreSQL, Redis и Prometheus
$ErrorActionPreference = "Stop"

# 1. Проверяем, запущен ли Docker Daemon; если нет — стартуем Docker Desktop
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker не запущен. Запускаю Docker Desktop..." -ForegroundColor Yellow
    $dockerExe = "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
    if (-not (Test-Path $dockerExe)) {
        Write-Error "Docker Desktop не найден по пути: $dockerExe"
        exit 1
    }
    Start-Process $dockerExe
    Write-Host "Ожидаю готовности Docker..." -ForegroundColor Yellow
    do {
        Start-Sleep -Seconds 3
        docker info *> $null
    } while ($LASTEXITCODE -ne 0)
}

# 2. Поднимаем Postgres, Redis, Prometheus и ждём healthcheck
Write-Host "Поднимаю контейнеры (Postgres, Redis, Prometheus)..." -ForegroundColor Cyan
docker compose up -d --wait
if ($LASTEXITCODE -ne 0) {
    Write-Error "Не удалось поднять docker compose"
    exit 1
}

# 3. Запускаем FastAPI-сервер
Write-Host "Запускаю LLMHub на http://127.0.0.1:8000 ..." -ForegroundColor Green
uvicorn app.main:app --host 0.0.0.0 --port 8000
