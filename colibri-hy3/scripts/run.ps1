# ============================================================
# run.ps1 - Colibri-Hy3 Run Script
# ============================================================
param(
    [string]$ModelDir = "D:\nvme\models",
    [string]$ModelFile = "Hy3-Q2_K_XL-mtp.gguf",
    [int]$Port = 8080,
    [int]$Slots = 4,
    [string]$Devices = "0,1",
    [switch]$Serve,
    [switch]$Benchmark,
    [switch]$Doctor
)

$ErrorActionPreference = "Stop"

$ModelPath = Join-Path $ModelDir $ModelFile

if (!(Test-Path $ModelPath)) {
    Write-Host "Model not found: $ModelPath" -ForegroundColor Red
    Write-Host "Run download-model.ps1 first."
    exit 1
}

# Environment
$env:CUDA_VISIBLE_DEVICES = $Devices
$env:COLI_CUDA = "1"
$env:COLI_POLICY = "balanced"

Write-Host ""
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "  Colibri-Hy3 Multi-GPU" -ForegroundColor Cyan
Write-Host "  RTX 5090 + RTX 4090" -ForegroundColor Cyan
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""

if ($Doctor) {
    & ".\build\hy3.exe" $ModelPath --doctor
} elseif ($Benchmark) {
    & ".\build\hy3.exe" $ModelPath --benchmark
} elseif ($Serve) {
    Write-Host "Starting API server on port $Port ..."
    & ".\build\hy3.exe" $ModelPath --serve --port $Port --slots $Slots
} else {
    & ".\build\hy3.exe" $ModelPath --serve --port $Port --slots $Slots
}
