@echo off
rem vidcomp installer: double-click this file. No admin rights needed.
cd /d "%~dp0"
rem a PowerShell 7 module path breaks Windows PowerShell 5.1 module loading
set PSModulePath=
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %*
set RC=%errorlevel%
echo.
pause
exit /b %RC%
