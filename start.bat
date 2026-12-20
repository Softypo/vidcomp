@echo off
rem Starts vidcomp. Close this window (or press Ctrl+C) to stop it.
rem start.bat --http or start.bat --https skips the question.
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

set MODE=
echo %* | findstr /i /c:"--http" >nul && goto run
echo How should vidcomp start?
echo   1 = http:  phones and other devices can type to the assistant
echo   2 = https: they can also use the microphone and camera; each device warns about
echo              the certificate the first time ^(see the README to remove the warning^)
choice /c 12 /n /t 20 /d 1 /m "Press 1 or 2 (http in 20 seconds): "
if errorlevel 2 (set MODE=--https) else (set MODE=--http)
echo.
if not "%MODE%"=="--https" goto run

rem https needs a package that older installs lack: add it if missing
".venv\Scripts\python.exe" -c "import cryptography" >nul 2>&1 && goto run
echo Adding the package https needs...
set UV=.tools\uv\uv.exe
if not exist "%UV%" set UV=uv
"%UV%" sync --frozen --project "%~dp0." >nul 2>&1
if errorlevel 1 echo Could not add it: run install.bat again. Starting in http mode for now.

:run
".venv\Scripts\python.exe" -m vidcomp %MODE% %*
if errorlevel 1 (
  echo.
  echo vidcomp stopped with an error. The log is in data\logs\vidcomp.log
  pause
)
