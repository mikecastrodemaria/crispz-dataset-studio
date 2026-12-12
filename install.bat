@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
REM Dataset Studio's own .venv (2026-12-12): Pillow, then optionally DINOv2 for the
REM look score (requirements-look.txt, CPU torch, about 250 MB).
REM   install.bat         create or update .venv, ask about DINOv2
REM   install.bat look    add DINOv2 to .venv without asking
REM   install.bat auto    called by run.bat on the first start (no pause at the end)
set MODE=%~1
if not exist ".venv\Scripts\python.exe" (
  echo Creating Dataset Studio's .venv ...
  set MADE=
  for %%V in (3.13 3.12 3.11 3.10) do (
    if "!MADE!"=="" py -%%V -m venv .venv >nul 2>&1 && set MADE=%%V
  )
  if "!MADE!"=="" py -3 -m venv .venv >nul 2>&1 && set MADE=3
  if "!MADE!"=="" (
    echo Python 3.10+ not found ^(the py launcher^): install Python from python.org
    if /i not "%MODE%"=="auto" pause
    exit /b 1
  )
  echo .venv created with Python !MADE!
)
.venv\Scripts\python -m pip install --upgrade pip -q
.venv\Scripts\python -m pip install -r requirements.txt -q || (echo pip failed & if /i not "%MODE%"=="auto" pause & exit /b 1)
if not exist config.json copy config-sample.json config.json >nul
set LOOK=
if /i "%MODE%"=="look" set LOOK=y
.venv\Scripts\python -c "import torch, transformers" >nul 2>&1 && (
  echo DINOv2 look score: available
  set LOOK=done
)
if "!LOOK!"=="" (
  echo.
  echo Optional: DINOv2 scores object and concept datasets on their shapes ^(CPU, about 250 MB^).
  echo Without it the look score uses colour and texture only.
  set /p LOOK=Install DINOv2 now? [y/N] 
)
if /i "!LOOK!"=="y" (
  .venv\Scripts\python -m pip install -r requirements-look.txt || echo DINOv2 install failed: the look score stays on colour and texture
) else if not "!LOOK!"=="done" (
  echo Skipped: run "install.bat look" any time to add it.
)
echo Done. Engine folders and ports: Settings in the app, then run.bat
if /i not "%MODE%"=="auto" pause
endlocal
