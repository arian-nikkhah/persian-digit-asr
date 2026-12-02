@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"

echo ================================================================
echo   ASR.AI - Persian Digit Speech Recognition Interactive Simulator
echo ================================================================
echo.

where python >nul 2>&1
if %errorlevel% equ 0 (
    python run_simulator.py %*
    goto :done
)

where py >nul 2>&1
if %errorlevel% equ 0 (
    py -3 run_simulator.py %*
    goto :done
)

echo [ERROR] Python 3 was not found in PATH.
echo Please install Python 3 and try again.
pause
exit /b 1

:done
if %errorlevel% neq 0 (
    echo.
    echo [INFO] Simulator exited with code %errorlevel%.
    pause
)
endlocal
