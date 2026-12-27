@echo off
setlocal
rem PowerShell 7 passes on module paths that Windows PowerShell cannot load.
set "PSModulePath="
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-SilksongRL.ps1" %*
if errorlevel 1 (
    pause
    exit /b 1
)
