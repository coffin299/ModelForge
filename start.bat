@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title ModelForge Launcher

rem ModelForge startup script.
rem Required Python: 3.11.x only.
rem Creates .venv with py -3.11 when missing, then installs requirements.

set "VENV_DIR=.venv"
set "PYTHON_CMD=py -3.11"
set "HOST=127.0.0.1"
set "PORT=8765"
cd /d "%~dp0"

echo ================================
echo ModelForge Launcher
echo ================================
echo [INFO] Python 3.11
echo.

echo [INFO] Checking for Python 3.11 interpreter...
%PYTHON_CMD% --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11 could not be found.
    echo [ERROR] Install Python 3.11 and ensure `py -3.11` works.
    echo [ERROR] Do not use Python 3.12+ as the project default.
    pause
    exit /b 1
)
set "PY311_VERSION=Unknown"
for /f "tokens=2 delims= " %%A in ('%PYTHON_CMD% --version 2^>nul') do set "PY311_VERSION=%%A"
echo [INFO] Detected Python !PY311_VERSION!

rem Recreate venv automatically if it is not Python 3.11.
if exist "%VENV_DIR%\Scripts\python.exe" (
    set "EXISTING_PY_VERSION="
    for /f "tokens=2 delims= " %%A in ('"%VENV_DIR%\Scripts\python.exe" --version 2^>nul') do set "EXISTING_PY_VERSION=%%A"
    if defined EXISTING_PY_VERSION (
        echo [INFO] Existing venv Python: !EXISTING_PY_VERSION!
        echo !EXISTING_PY_VERSION! | find "3.11." >nul
        if errorlevel 1 (
            echo [WARN] .venv is not Python 3.11.x. Recreating...
            rmdir /s /q "%VENV_DIR%"
            if exist "%VENV_DIR%" (
                echo [ERROR] Failed to remove old .venv. Close other programs using it and retry.
                pause
                exit /b 1
            )
            echo [SUCCESS] Old virtual environment removed.
        )
    )
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [INFO] Creating virtual environment in '%VENV_DIR%' folder...
    %PYTHON_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        echo [ERROR] Please check if Python 3.11 is installed correctly.
        pause
        exit /b 1
    )
    echo [SUCCESS] Virtual environment created successfully.
    echo.
) else (
    echo [INFO] Virtual environment already exists.
    echo.
)

echo [INFO] Activating virtual environment...
call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)
echo [SUCCESS] Virtual environment activated.
echo.

set "ACTIVE_PY_VERSION="
for /f "tokens=2 delims= " %%A in ('python --version 2^>nul') do set "ACTIVE_PY_VERSION=%%A"
if not defined ACTIVE_PY_VERSION (
    echo [ERROR] Unable to determine Python version inside virtual environment.
    pause
    exit /b 1
)
echo [INFO] Virtual environment Python version: !ACTIVE_PY_VERSION!
echo !ACTIVE_PY_VERSION! | find "3.11." >nul
if errorlevel 1 (
    echo [ERROR] Virtual environment is not using Python 3.11.x.
    echo [ERROR] Delete the '.venv' folder and re-run this script.
    pause
    exit /b 1
)

echo [INFO] Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo [WARN] pip upgrade failed. Continuing with existing pip.
)

echo [INFO] Installing dependencies from requirements.txt ...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install packages.
    pause
    exit /b 1
)
echo [SUCCESS] All dependencies installed successfully.
echo.

echo ================================
echo Starting ModelForge...
echo ================================
echo [INFO] URL: http://%HOST%:%PORT%
echo.
python -m modelforge serve --host %HOST% --port %PORT% %*
set "EXIT_CODE=!errorlevel!"

echo.
echo ================================
echo ModelForge has stopped.
echo ================================
pause
exit /b !EXIT_CODE!
