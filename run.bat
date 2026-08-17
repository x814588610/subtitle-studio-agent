@echo off
setlocal
cd /d "%~dp0"
where pyw >nul 2>nul
if %errorlevel% equ 0 (
    start "" pyw -3 app.py
    exit /b 0
)
where pythonw >nul 2>nul
if %errorlevel% equ 0 (
    start "" pythonw app.py
    exit /b 0
)
echo Python 3 was not found. Install Python 3.10 or newer first.
pause
exit /b 1
