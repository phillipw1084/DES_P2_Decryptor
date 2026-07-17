@echo off
setlocal

where nvcc >nul 2>&1
if errorlevel 1 (
  echo ERROR: nvcc not found. Ensure the CUDA toolkit is installed and on PATH.
  exit /b 1
)

where cl >nul 2>&1
if errorlevel 1 (
  set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
  if exist "%VSWHERE%" (
    for /f "delims=" %%I in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS_INSTALL=%%I"
    if defined VS_INSTALL if exist "%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat" (
      call "%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
    )
  )
  where cl >nul 2>&1
  if errorlevel 1 (
    echo ERROR: cl.exe not found.
    echo Install the Visual Studio C++ build tools, or open a Developer Command Prompt and rerun this script.
    exit /b 1
  )
)

for /f "delims=" %%I in ('where cl 2^>nul') do set "CL_PATH=%%I"
echo Found cl.exe at %CL_PATH%
echo Compiler version:
"%CL_PATH%" > "%TEMP%\cl_version.txt" 2>&1
type "%TEMP%\cl_version.txt"

echo Building CUDA shared library...
nvcc -O3 -x cu -std=c++17 ^
  -gencode arch=compute_86,code=sm_86 ^
  -gencode arch=compute_89,code=sm_89 ^
  -shared -Xcompiler "/MD /O2 /EHsc" ^
  -Xlinker "/NODEFAULTLIB:LIBCMT" ^
  -Xlinker "/NODEFAULTLIB:LIBCMTD" ^
  -o libgpu_search.dll gpu_search.cu
if errorlevel 1 (
  echo ERROR: nvcc build failed.
  exit /b 1
)

if exist "libgpu_search.dll" (
  echo Built libgpu_search.dll
) else (
  echo ERROR: build command finished but libgpu_search.dll was not created.
  exit /b 1
)
