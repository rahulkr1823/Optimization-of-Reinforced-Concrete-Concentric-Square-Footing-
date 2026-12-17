@echo off
setlocal
title RC Square Footing ML Optimizer - Automated Pipeline ^& Launch
chcp 65001 > nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1

set "PY_EXE=C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)

echo ============================================================================
echo   RC SQUARE FOOTING ML OPTIMIZATION PLATFORM (IS 456:2000)
echo   Single-Click Automated Execution ^& Launch
echo ============================================================================
echo Using Python: %PY_EXE%
echo.

"%PY_EXE%" -u run_pipeline.py
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if %EXIT_CODE% NEQ 0 (
    echo [FAILED] Pipeline exited with error code %EXIT_CODE%. Platform was NOT launched.
    pause
    exit /b %EXIT_CODE%
)

echo [DONE] Session closed cleanly.
pause
