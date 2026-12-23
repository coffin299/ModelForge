@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title ModelForge Launcher

rem ModelForge startup script.
rem Required Python: 3.11.x only.
rem Reuses an existing .venv when it is already Python 3.11.
rem A non-3.11 .venv is renamed, not deleted. Dependencies install only when needed.

set "VENV_DIR=.venv"
set "PYTHON_CMD=py -3.11"
set "HOST=127.0.0.1"
set "PORT=8765"

cd /d "%~dp0"
if errorlevel 1 (
    echo [ERROR] Failed to change to the ModelForge directory.
    pause
    exit /b 1
)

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

rem Rename a non-3.11 or broken .venv instead of deleting it.
if exist "%VENV_DIR%" (
    set "NEED_BACKUP="
    if not exist "%VENV_DIR%\Scripts\python.exe" (
        set "NEED_BACKUP=1"
        echo [WARN] Existing .venv is incomplete. It will be renamed, not deleted.
    ) else (
        set "EXISTING_PY_VERSION="
        for /f "tokens=2 delims= " %%A in ('"%VENV_DIR%\Scripts\python.exe" --version 2^>nul') do set "EXISTING_PY_VERSION=%%A"
        if defined EXISTING_PY_VERSION (
            echo [INFO] Existing venv Python: !EXISTING_PY_VERSION!
            echo !EXISTING_PY_VERSION! | find "3.11." >nul
            if errorlevel 1 (
                set "NEED_BACKUP=1"
                echo [WARN] .venv is not Python 3.11.x. It will be renamed, not deleted.
            )
        ) else (
            set "NEED_BACKUP=1"
            echo [WARN] Existing .venv Python could not be read. It will be renamed, not deleted.
        )
    )
    if defined NEED_BACKUP (
        set "BACKUP_DIR=.venv.backup-!RANDOM!"
        if exist "!BACKUP_DIR!" set "BACKUP_DIR=.venv.backup-!RANDOM!-!RANDOM!"
        echo [INFO] Renaming existing .venv to !BACKUP_DIR!
        ren "%VENV_DIR%" "!BACKUP_DIR!"
        if exist "%VENV_DIR%" (
            echo [ERROR] Failed to rename old .venv. Close other programs using it and retry.
            pause
            exit /b 1
        )
        if not exist "!BACKUP_DIR!" (
            echo [ERROR] Backup folder was not created. Aborting without deleting the old environment.
            pause
            exit /b 1
        )
        echo [SUCCESS] Old virtual environment was preserved as !BACKUP_DIR!.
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

set "VENV_PY=%CD%\%VENV_DIR%\Scripts\python.exe"
if not exist "!VENV_PY!" (
    echo [ERROR] Virtual environment Python was not found.
    pause
    exit /b 1
)

echo [INFO] Verifying that pip belongs to the virtual environment...
"!VENV_PY!" -c "import pathlib,sys; root=pathlib.Path(r'!VENV_DIR!').resolve(); exe=pathlib.Path(sys.executable).resolve(); raise SystemExit(0 if root in exe.parents else 1)"
if errorlevel 1 (
    echo [ERROR] Virtual environment Python is not inside .venv. Refusing to continue.
    pause
    exit /b 1
)
"!VENV_PY!" -c "import pathlib,pip; root=pathlib.Path(r'!VENV_DIR!').resolve(); pip_path=pathlib.Path(pip.__file__).resolve(); raise SystemExit(0 if root in pip_path.parents else 1)"
if errorlevel 1 (
    echo [ERROR] pip is not installed inside .venv. Refusing to use a global Python.
    pause
    exit /b 1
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
for /f "tokens=2 delims= " %%A in ('"!VENV_PY!" --version 2^>nul') do set "ACTIVE_PY_VERSION=%%A"
if not defined ACTIVE_PY_VERSION (
    echo [ERROR] Unable to determine Python version inside virtual environment.
    pause
    exit /b 1
)
echo [INFO] Virtual environment Python version: !ACTIVE_PY_VERSION!
echo !ACTIVE_PY_VERSION! | find "3.11." >nul
if errorlevel 1 (
    echo [ERROR] Virtual environment is not using Python 3.11.x.
    echo [ERROR] The previous environment was preserved. Re-run this script after checking .venv.
    pause
    exit /b 1
)

set "REQ_HASH="
for /f "delims=" %%H in ('"!VENV_PY!" -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())"') do set "REQ_HASH=%%H"
set "STAMP_FILE=%VENV_DIR%\.modelforge-req-hash"
set "OLD_HASH="
if exist "!STAMP_FILE!" (
    set /p OLD_HASH=<"!STAMP_FILE!"
)
set "NEED_INSTALL=1"
if defined REQ_HASH if "!OLD_HASH!"=="!REQ_HASH!" (
    "!VENV_PY!" -c "import fastapi,uvicorn,yaml,requests,huggingface_hub,tqdm,pydantic,httpx" >nul 2>&1
    if not errorlevel 1 set "NEED_INSTALL="
)
if defined NEED_INSTALL (
    echo [INFO] Installing dependencies from requirements.txt ...
    "!VENV_PY!" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install packages.
        pause
        exit /b 1
    )
    if defined REQ_HASH (
        >"!STAMP_FILE!" echo !REQ_HASH!
    )
    echo [SUCCESS] Dependencies installed.
    echo.
) else (
    echo [INFO] Dependencies already satisfied. Skipping pip.
    echo.
)

echo ================================
echo Starting ModelForge...
echo ================================
echo [INFO] URL: http://%HOST%:%PORT%
echo.
"!VENV_PY!" -m modelforge serve --host %HOST% --port %PORT% %*
set "EXIT_CODE=!errorlevel!"

echo.
echo ================================
echo ModelForge has stopped.
echo ================================
pause
exit /b !EXIT_CODE!
