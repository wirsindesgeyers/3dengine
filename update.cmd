@echo off
rem Double-click to update 3dengine to the latest version on GitHub (see update.ps1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0update.ps1" %*
pause
