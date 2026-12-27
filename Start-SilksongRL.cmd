@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-SilksongRL.ps1"
if errorlevel 1 pause
