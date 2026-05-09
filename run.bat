@echo off
set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment not found at %VENV_PYTHON%
    echo Please make sure the .venv folder exists in this directory.
    pause
    exit /b 1
)

echo [INFO] Starting OmniSearch GUI...
"%VENV_PYTHON%" gui_launcher.py
