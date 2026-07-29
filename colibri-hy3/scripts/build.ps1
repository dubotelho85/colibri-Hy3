@echo off
REM ============================================================
REM build.ps1 - Colibri-Hy3 Build Script (Windows)
REM ============================================================
setlocal enabledelayedexpansion

echo ===============================================
echo  Colibri-Hy3 - Build
echo ===============================================
echo.

REM 1. Find VS
echo [1/5] Finding Visual Studio...
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "!VSWHERE!" (
    for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -property installationPath`) do set VS_DIR=%%i
) else (
    echo [ERROR] Visual Studio not found.
    exit /b 1
)
call "!VS_DIR!\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1

REM 2. Build CUDA kernels
echo [2/5] Building CUDA kernels...
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" (
    set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
    set "PATH=!CUDA_PATH!\bin;!PATH!"
    nvcc -O3 -arch=sm_89 --shared src/cuda/cuda_kernels.cu -o build/coli_cuda.dll
    echo  CUDA DLL: build/coli_cuda.dll
) else (
    echo  [WARN] CUDA not found. Building CPU-only.
)

REM 3. Build main engine (CPU)
echo [3/5] Building engine...
if not exist build mkdir build

cl /O2 /EHsc /std:c11 /I src ^
    src/core/hy3.c ^
    src/storage/gguf_reader.c ^
    src/scheduler/scheduler.c ^
    src/cache/expert_cache.c ^
    src/prefetch/prefetch.c ^
    src/pipeline/pipeline.c ^
    src/telemetry/telemetry.c ^
    src/api/api_server.c ^
    /Fe:build/hy3.exe

echo.
echo ===============================================
echo  Build complete!
echo ===============================================
echo.
echo  Binaries:
echo    build/hy3.exe
if exist build/coli_cuda.dll echo    build/coli_cuda.dll
echo.
echo  Run:
echo    .\build\hy3.exe D:\nvme\models\Hy3-Q2_K_XL-mtp.gguf --serve
