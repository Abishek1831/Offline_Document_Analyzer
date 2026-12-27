@echo off
setlocal enabledelayedexpansion
title SecondBrain — One-Time Setup
cd /d "%~dp0"

echo ========================================================
echo   SecondBrain — One-Time Setup
echo ========================================================
echo.

REM 1. Check Python
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Install Python 3.10+ from https://www.python.org/
    pause
    exit /b 1
)

REM 2. Check Node.js
where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm is not installed or not in PATH.
    echo Install Node.js 18+ from https://nodejs.org/
    pause
    exit /b 1
)

REM 3. Create Python virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv
        pause
        exit /b 1
    )
) else (
    echo [1/4] Virtual environment .venv already exists.
)

REM 4. Install Python dependencies
echo [2/4] Installing Python dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install Python packages.
    pause
    exit /b 1
)

REM 5. Install frontend dependencies & build production bundle
echo [3/4] Installing React frontend packages...
pushd frontend
set "NODE_OPTIONS=--use-system-ca"
call npm install --no-audit --no-fund
if errorlevel 1 (
    echo [ERROR] Failed to install npm packages.
    popd
    pause
    exit /b 1
)

echo [4/4] Building production frontend (frontend\dist)...
call npm run build
if errorlevel 1 (
    echo [ERROR] Frontend build failed.
    popd
    pause
    exit /b 1
)
popd

echo.
echo ========================================================
echo   Setup Complete!
echo   Double-click "start.bat" anytime to launch SecondBrain.
echo ========================================================
pause
