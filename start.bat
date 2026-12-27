@echo off
setlocal enabledelayedexpansion
title SecondBrain Launcher
cd /d "%~dp0"

echo ========================================================
echo   Launching SecondBrain Workspace...
echo ========================================================
echo.

REM 1. Ensure setup has been run
if not exist ".venv\Scripts\python.exe" (
    echo [!] First-time setup needed. Running setup.bat...
    call "%~dp0setup.bat"
    if errorlevel 1 exit /b 1
)

REM 2. Build frontend\dist if missing
if not exist "frontend\dist\index.html" (
    echo [1/3] Building React frontend...
    pushd frontend
    set "NODE_OPTIONS=--use-system-ca"
    if not exist "node_modules" call npm install --no-audit --no-fund
    call npm run build
    if errorlevel 1 (
        echo [ERROR] Frontend build failed.
        popd
        pause
        exit /b 1
    )
    popd
) else (
    echo [1/3] Frontend bundle ready.
)

REM 3. Start Ollama if not already listening on port 11434
curl -s http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
    where ollama >nul 2>&1
    if not errorlevel 1 (
        echo [2/3] Starting Ollama in background...
        start "Ollama" /min ollama serve
        timeout /t 2 /nobreak >nul
    ) else (
        echo [WARN] Ollama not found in PATH. Chat responses require Ollama.
    )
) else (
    echo [2/3] Ollama already running.
)

REM 4. Open browser shortly after server starts
echo [3/3] Starting SecondBrain at http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

echo.
echo   Keep this window open while using SecondBrain.
echo   Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
