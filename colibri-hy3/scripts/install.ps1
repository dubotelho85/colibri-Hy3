@echo off
REM ============================================================
REM install.ps1 - Colibri-Hy3 Environment Setup (Windows)
REM ============================================================
setlocal enabledelayedexpansion

echo ===============================================
echo  Colibri-Hy3 - Environment Setup
echo ===============================================
echo.

REM 1. Check winget
where winget >nul 2>&1
if !ERRORLEVEL! neq 0 (
    echo [ERROR] winget not found. Windows 10/11 required.
    exit /b 1
)

REM 2. Install VS Build Tools
echo [1/6] Installing Visual Studio Build Tools...
winget install Microsoft.VisualStudio.2022.BuildTools --silent --accept-package-agreements >nul 2>&1
if !ERRORLEVEL! neq 0 (
    echo [WARN] VS Build Tools may need manual install.
    echo        Download from: https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022
)

REM 3. Install CUDA Toolkit
echo [2/6] Installing CUDA Toolkit...
winget install NVIDIA.CUDA --silent --accept-package-agreements >nul 2>&1
if !ERRORLEVEL! neq 0 (
    echo [WARN] CUDA Toolkit may need manual install.
    echo        Download from: https://developer.nvidia.com/cuda-downloads
)

REM 4. Install Git
echo [3/6] Installing Git...
winget install Git.Git --silent --accept-package-agreements >nul 2>&1
if !ERRORLEVEL! neq 0 (
    echo [WARN] Git may need manual install.
)

REM 5. Install CMake
echo [4/6] Installing CMake...
winget install Kitware.CMake --silent --accept-package-agreements >nul 2>&1

REM 6. Install Python + uv
echo [5/6] Installing Python + uv...
winget install Python.Python.3.12 --silent --accept-package-agreements >nul 2>&1
pip install uv >nul 2>&1

REM 7. Verify installations
echo [6/6] Verifying installations...
echo.
echo  Tools installed:
where cmake
where git
python --version
pip --version

echo.
echo ===============================================
echo  Setup complete!
echo  Next: .\download-model.ps1
echo  Then: .\build.ps1
echo ===============================================
