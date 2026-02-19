@echo off
REM Activate phase0 virtual environment
REM Run: activate.bat
cd /d "%~dp0"
if not exist "venv\Scripts\activate.bat" (
    echo Creating venv...
    python -m venv venv
    call venv\Scripts\pip.exe install -r requirements-phase0.txt
)
call venv\Scripts\activate.bat
echo Phase0 venv activated. Use 'deactivate' to exit.
