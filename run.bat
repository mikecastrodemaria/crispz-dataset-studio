@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
REM UTF-8 console (the banner's boxes), Python in UTF-8, a window title
chcp 65001 >nul 2>&1
set PYTHONUTF8=1
title crispz Dataset Studio
REM Dataset Studio runs in ITS OWN .venv, made on the first start (2026-12-12). It used
REM to borrow crispz-klein's or crispz-flux3's venv: what worked (the DINOv2 look
REM score) then depended on which engine was installed, and a package added for the
REM studio could land in an engine's venv. The neighbours stay a last resort, said.
if not exist ".venv\Scripts\python.exe" call install.bat auto
set RUNPY=
if exist ".venv\Scripts\python.exe" set RUNPY=.venv\Scripts\python.exe
if "!RUNPY!"=="" (
  if exist "..\crispz-klein\.venv\Scripts\python.exe" set RUNPY=..\crispz-klein\.venv\Scripts\python.exe
  if "!RUNPY!"=="" if exist "..\crispz-flux3\.venv\Scripts\python.exe" set RUNPY=..\crispz-flux3\.venv\Scripts\python.exe
  if "!RUNPY!"=="" set RUNPY=py -3
  echo WARNING: no .venv for Dataset Studio ^(install.bat failed^): running on !RUNPY!
)
!RUNPY! -c "import PIL" >nul 2>&1
if errorlevel 1 (
  echo Pillow is missing for !RUNPY! : run install.bat
  pause
  exit /b 1
)
!RUNPY! ds_server.py %*
REM An older instance still running (or a crash): keep the window open to read why.
if errorlevel 1 pause
endlocal
