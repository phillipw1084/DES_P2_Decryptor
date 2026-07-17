@echo off
setlocal

set "PYTHON_CMD="

where py >nul 2>&1
if not errorlevel 1 (
  set "PYTHON_CMD=py -3"
)

if not defined PYTHON_CMD (
  where python >nul 2>&1
  if not errorlevel 1 (
    set "PYTHON_CMD=python"
  )
)

if not defined PYTHON_CMD (
  echo ERROR: neither py -3 nor python was found on PATH.
  exit /b 1
)

%PYTHON_CMD% -m pip install --upgrade pyinstaller PySide6 nvidia-ml-py
if errorlevel 1 (
  echo ERROR: dependency installation failed.
  exit /b 1
)

%PYTHON_CMD% -m PyInstaller --onefile --windowed --add-binary "libgpu_search.dll;." --add-data "main_window.ui;." --hidden-import=nvidia_ml_py --hidden-import=pynvml main.py
if errorlevel 1 (
  echo ERROR: PyInstaller build failed.
  exit /b 1
)

if exist "dist\main.exe" (
  echo Build complete. Check dist\main.exe
) else (
  echo ERROR: build command finished but dist\main.exe was not created.
  exit /b 1
)
