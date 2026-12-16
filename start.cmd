@echo off
setlocal
cd /d "%~dp0"
if not exist "data\demo\before.tif" goto missing
if not exist "data\demo\after.tif" goto missing
if not exist "model\artifacts\forest.skops" goto missing
if not exist "model\artifacts\catboost.cbm" goto missing
docker info >nul 2>&1
if errorlevel 1 (
  echo Start Docker Desktop and wait for the engine.
  goto failed
)
docker image inspect amur-analysis:map-v3 >nul 2>&1
if errorlevel 1 (
  docker compose build
  if errorlevel 1 goto failed
)
docker compose up -d --no-build --wait
if errorlevel 1 goto failed
start "" "http://127.0.0.1:8086/"
exit /b 0
:missing
echo Missing input data or model. See README or run dvc pull.
:failed
pause
exit /b 1
