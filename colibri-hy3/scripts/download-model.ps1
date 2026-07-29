# download-model.ps1 - Download Hy3-GGUF model
$ErrorActionPreference = "Stop"

# ============================================================
# Configuration
# ============================================================

$ModelRepo = "AngelSlim/Hy3-GGUF"
$ModelFile = "Hy3-Q2_K_XL-mtp.gguf"

$BaseDir = "D:\nvme"
$TargetDir = Join-Path $BaseDir "models"
$TargetFile = Join-Path $TargetDir $ModelFile

$CacheDir = Join-Path $BaseDir ".cache"
$env:HF_HOME = $CacheDir
$env:HUGGINGFACE_HUB_CACHE = Join-Path $CacheDir "hub"

$MaxWorkers = 16

# ============================================================
# Banner
# ============================================================

Write-Host ""
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "  Colibri-Hy3 - Download Hy3-GGUF" -ForegroundColor Cyan
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Model : $ModelRepo / $ModelFile"
Write-Host "Size  : ~102 GB (Q2_K_XL)"
Write-Host "Dest  : $TargetFile"
Write-Host ""

# ============================================================
# Verify HF CLI
# ============================================================

if (-not (Get-Command huggingface-cli -ErrorAction SilentlyContinue)) {
    Write-Host "HuggingFace CLI not found. Installing..." -ForegroundColor Yellow
    pip install -U huggingface_hub[cli]
}

# ============================================================
# Verify Login
# ============================================================

Write-Host "Verifying authentication..."
try {
    huggingface-cli whoami | Out-Null
} catch {
    Write-Host ""
    Write-Host "Not authenticated to Hugging Face." -ForegroundColor Yellow
    Write-Host "Run: huggingface-cli login"
    Write-Host ""
    exit 1
}

# ============================================================
# Create directories
# ============================================================

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

# ============================================================
# Download model
# ============================================================

Write-Host "Downloading Hy3-GGUF (Q2_K_XL with MTP head)..."
Write-Host "This is a ~102 GB download. Ensure sufficient NVMe space." -ForegroundColor Yellow
Write-Host ""

$Start = Get-Date

huggingface-cli download `
    $ModelRepo `
    $ModelFile `
    --local-dir "$TargetDir" `
    --resume-download `
    --max-workers $MaxWorkers

if ($LASTEXITCODE -ne 0) {
    throw "Download failed."
}

# ============================================================
# Verify
# ============================================================

$Size = (Get-Item $TargetFile).Length / 1GB

$Elapsed = (Get-Date) - $Start
$Speed = $Size / $Elapsed.TotalHours

Write-Host ""
Write-Host "===============================================" -ForegroundColor Green
Write-Host "Download complete!" -ForegroundColor Green
Write-Host "===============================================" -ForegroundColor Green
Write-Host ""
Write-Host ("Size    : {0:N2} GB" -f $Size)
Write-Host ("Time    : {0:N1} min" -f $Elapsed.TotalMinutes)
Write-Host ("Speed   : {0:N1} GB/h" -f $Speed)
Write-Host ""
Write-Host "Model available at:"
Write-Host $TargetFile
