@echo off
rem Starts vidcomp. Close this window (or press Ctrl+C) to stop it.
setlocal
cd /d "%~dp0"
title vidcomp
if not exist ".venv\Scripts\python.exe" (
  echo vidcomp is not installed yet: double-click install.bat first.
  echo.
  pause
  exit /b 1
)
set PYTHONUTF8=1
set VIRTUAL_ENV=
set PYTHONPATH=
set PYTHONHOME=
".venv\Scripts\python.exe" -m vidcomp %*
if errorlevel 1 (
  echo.
  echo vidcomp stopped with an error. The log is in data\logs\vidcomp.log
  pause
)
