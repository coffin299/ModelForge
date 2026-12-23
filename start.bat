@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem ModelForge startup script.
rem Required Python: 3.11 or newer.
rem If .venv exists, that interpreter is used.

cd /d "%~dp0"

set "REQUIRED_MAJOR=3"
set "REQUIRED_MINOR=11"
set "HOST=127.0.0.1"
set "PORT=8765"
set "PYTHON_EXE="
set "PYTHON_SOURCE="

echo ModelForge
echo Required Python: %REQUIRED_MAJOR%.%REQUIRED_MINOR% or newer
echo.

if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
    set "PYTHON_SOURCE=.venv"
    echo Using virtual environment: .venv
) else (
    echo No .venv found. Looking for Python %REQUIRED_MAJOR%.%REQUIRED_MINOR% or newer.
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.11 -c "import sys" >nul 2>&1
        if not errorlevel 1 (
            for /f "delims=" %%I in ('py -3.11 -c "import sys; print(sys.executable)"') do set "PYTHON_EXE=%%I"
            set "PYTHON_SOURCE=py -3.11"
        )
    )
    if not defined PYTHON_EXE (
        where python >nul 2>&1
        if not errorlevel 1 (
            for /f "delims=" %%I in ('python -c "import sys; print(sys.executable)"') do set "PYTHON_EXE=%%I"
            set "PYTHON_SOURCE=python"
        )
    )
)

if not defined PYTHON_EXE (
    echo ERROR: Python %REQUIRED_MAJOR%.%REQUIRED_MINOR% or newer was not found.
    echo Install Python 3.11+, or create .venv with that version.
    echo Example:
    echo   py -3.11 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

"%PYTHON_EXE%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo ERROR: This launcher requires Python %REQUIRED_MAJOR%.%REQUIRED_MINOR% or newer.
    "%PYTHON_EXE%" -c "import sys; print('Detected:', sys.version)"
    echo Interpreter: %PYTHON_EXE%
    pause
    exit /b 1
)

"%PYTHON_EXE%" -c "import fastapi, uvicorn, yaml, requests" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Required packages are missing in:
    echo   %PYTHON_EXE%
    echo Install them with:
    echo   "%PYTHON_EXE%" -m pip install -r requirements.txt
    pause
    exit /b 1
)

for /f "delims=" %%V in ('"%PYTHON_EXE%" -c "import sys; print(sys.version.split()[0])"') do set "PYTHON_VERSION=%%V"

echo Interpreter: %PYTHON_EXE%
echo Python version: %PYTHON_VERSION%
echo Source: %PYTHON_SOURCE%
echo URL: http://%HOST%:%PORT%
echo.

"%PYTHON_EXE%" -m modelforge serve --host %HOST% --port %PORT% %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo ERROR: ModelForge exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
