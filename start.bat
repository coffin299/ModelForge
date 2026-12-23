@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem ModelForge startup script.
rem Required Python: 3.11.x only.
rem If .venv exists, that interpreter must also be Python 3.11.
rem Otherwise search for an installed Python 3.11 and prefer one that already has dependencies.

cd /d "%~dp0"

set "REQUIRED_MAJOR=3"
set "REQUIRED_MINOR=11"
set "HOST=127.0.0.1"
set "PORT=8765"
set "PYTHON_EXE="
set "PYTHON_SOURCE="
set "FALLBACK_EXE="
set "FALLBACK_SOURCE="

echo ModelForge
echo Required Python: %REQUIRED_MAJOR%.%REQUIRED_MINOR%
echo.

if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
    set "PYTHON_SOURCE=.venv"
    echo Using virtual environment: .venv
) else (
    echo No .venv found. Looking for Python %REQUIRED_MAJOR%.%REQUIRED_MINOR%.
    rem Ask the Python launcher for 3.11 first.
    call :try_py 3.11
    rem Then scan registered interpreters, PATH, and common install folders.
    call :scan_py_list
    call :scan_where python
    call :scan_where python3
    call :scan_common_dirs
    if defined PYTHON_EXE (
        rem A Python 3.11 interpreter with dependencies was found.
    ) else if defined FALLBACK_EXE (
        rem Keep the first Python 3.11 so the package error can name it.
        set "PYTHON_EXE=!FALLBACK_EXE!"
        set "PYTHON_SOURCE=!FALLBACK_SOURCE!"
    )
)

if not defined PYTHON_EXE (
    echo ERROR: Python %REQUIRED_MAJOR%.%REQUIRED_MINOR% was not found.
    echo Install Python 3.11, or create .venv with that version.
    echo Example:
    echo   py -3.11 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

"%PYTHON_EXE%" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)"
if errorlevel 1 (
    echo ERROR: This launcher requires Python %REQUIRED_MAJOR%.%REQUIRED_MINOR%.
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

echo Interpreter: %PYTHON_EXE%
echo|set /p="Python version: "
"%PYTHON_EXE%" -c "import sys; print(sys.version.split()[0])"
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

:try_py
rem Ask the Python launcher for 3.11 and test that executable.
if defined PYTHON_EXE goto :eof
py -%1 -c "import sys" >nul 2>&1
if errorlevel 1 goto :eof
for /f "delims=" %%I in ('py -%1 -c "import sys; print(sys.executable)"') do (
    call :consider "%%I" "py -%1"
)
goto :eof

:scan_py_list
rem Parse "py -0p" so 3.11 is not skipped when it is not the default python.
if defined PYTHON_EXE goto :eof
where py >nul 2>&1
if errorlevel 1 goto :eof
for /f "tokens=*" %%L in ('py -0p 2^>nul') do (
    set "PY_LINE=%%L"
    call :consider_py_line
)
goto :eof

:consider_py_line
rem Take the path from the drive letter so the default "*" marker is not globbed.
set "PY_REST=!PY_LINE!"
set "PY_PATH="
:find_py_drive
if not defined PY_REST goto :eof
if "!PY_REST:~1,2!"==":\" (
    set "PY_PATH=!PY_REST!"
    goto :trim_py_path
)
set "PY_REST=!PY_REST:~1!"
goto :find_py_drive
:trim_py_path
if not defined PY_PATH goto :eof
if "!PY_PATH:~-1!"==" " (
    set "PY_PATH=!PY_PATH:~0,-1!"
    goto :trim_py_path
)
if /I not "!PY_PATH:~-10!"=="python.exe" goto :eof
call :consider "!PY_PATH!" "py -0p"
goto :eof

:scan_where
rem Check every PATH match and keep only Python 3.11.
if defined PYTHON_EXE goto :eof
for /f "delims=" %%P in ('where %1 2^>nul') do (
    call :consider "%%P" "%1"
)
goto :eof

:scan_common_dirs
rem Cover per-user, system, and Python install manager locations for 3.11.
if defined PYTHON_EXE goto :eof
for /d %%D in ("%LocalAppData%\Programs\Python\Python311*") do call :consider "%%D\python.exe" "install dir"
for /d %%D in ("%ProgramFiles%\Python311*") do call :consider "%%D\python.exe" "install dir"
for /d %%D in ("%ProgramFiles%\Python\Python311*") do call :consider "%%D\python.exe" "install dir"
for /d %%D in ("C:\Python311*") do call :consider "%%D\python.exe" "install dir"
for /d %%D in ("%LocalAppData%\Python\pythoncore-3.11*") do call :consider "%%D\python.exe" "install dir"
goto :eof

:consider
rem Keep the first Python 3.11 as fallback, and stop at the first 3.11 with dependencies.
if defined PYTHON_EXE goto :eof
if not exist "%~1" goto :eof
echo "%~1" | find /I "\WindowsApps\" >nul
if not errorlevel 1 goto :eof
"%~1" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>&1
if errorlevel 1 goto :eof
if not defined FALLBACK_EXE (
    set "FALLBACK_EXE=%~1"
    set "FALLBACK_SOURCE=%~2"
)
"%~1" -c "import fastapi, uvicorn, yaml, requests" >nul 2>&1
if errorlevel 1 goto :eof
set "PYTHON_EXE=%~1"
set "PYTHON_SOURCE=%~2"
goto :eof
