@echo off
title Vaani AI Launcher
set "ROOT=%~dp0"

echo Starting Vaani AI backend...
if exist "%ROOT%backend\venv\Scripts\python.exe" (
    start "Vaani AI - Backend" /D "%ROOT%backend" cmd /k ""%ROOT%backend\venv\Scripts\python.exe" main.py"
) else (
    start "Vaani AI - Backend" /D "%ROOT%backend" cmd /k "python main.py"
)

echo Starting Vaani AI frontend...
start "Vaani AI - Frontend" /D "%ROOT%frontend" cmd /k "npm run dev"

echo Waiting for the servers to come up (the backend loads the models, this can take a minute)...
:wait_backend
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 2).StatusCode } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
    timeout /t 2 /nobreak >nul
    goto wait_backend
)
:wait_frontend
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:5173 -TimeoutSec 2).StatusCode } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
    timeout /t 2 /nobreak >nul
    goto wait_frontend
)

echo Opening Chrome...
start chrome "http://127.0.0.1:5173" 2>nul || start "" "http://127.0.0.1:5173"

echo.
echo Vaani AI is running. Close the two server windows to stop it.
timeout /t 5 >nul
