# download-model.ps1

$ErrorActionPreference = "Stop"

# ============================================================
# Configuração
# ============================================================

$ModelRepo = "mateogrgic/GLM-5.2-colibri-int4-with-int8-mtp"

$BaseDir = "D:\github\51-colibri-sandbox\nvme"
$TargetDir = Join-Path $BaseDir "glm52_i4"

# Cache da HuggingFace
$env:HF_HOME = Join-Path $BaseDir ".cache"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $env:HF_HOME "hub"

# Número de downloads paralelos
$MaxWorkers = 16

# ============================================================
# Banner
# ============================================================

Write-Host ""
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "      Colibri - Download GLM 5.2 INT4" -ForegroundColor Cyan
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""

# ============================================================
# Verifica HF CLI
# ============================================================

if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {

    Write-Host ""
    Write-Host "HuggingFace CLI não encontrada." -ForegroundColor Red
    Write-Host ""
    Write-Host "Instale executando:"
    Write-Host ""
    Write-Host "    pip install -U huggingface_hub"
    Write-Host ""

    exit 1
}

# ============================================================
# Cria diretórios
# ============================================================

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
New-Item -ItemType Directory -Force -Path $env:HUGGINGFACE_HUB_CACHE | Out-Null

# ============================================================
# Verifica login
# ============================================================

Write-Host "Verificando autenticação..."

try {

    hf auth whoami | Out-Null

}
catch {

    Write-Host ""
    Write-Host "Você ainda não está autenticado no Hugging Face." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Execute:"
    Write-Host ""
    Write-Host "    hf login"
    Write-Host ""

    exit 1
}

# ============================================================
# Informações
# ============================================================

Write-Host ""
Write-Host "Modelo : $ModelRepo"
Write-Host "Destino: $TargetDir"
Write-Host "Cache  : $env:HUGGINGFACE_HUB_CACHE"
Write-Host "Workers: $MaxWorkers"
Write-Host ""

# ============================================================
# Download
# ============================================================

hf download `
    $ModelRepo `
    --local-dir "$TargetDir" `
    --max-workers $MaxWorkers

if ($LASTEXITCODE -ne 0) {
    throw "Falha durante o download."
}

# ============================================================
# Estatísticas
# ============================================================

Write-Host ""
Write-Host "Calculando tamanho..."

$Size = (
    Get-ChildItem $TargetDir -Recurse -File |
    Measure-Object Length -Sum
).Sum / 1GB

Write-Host ""
Write-Host "===============================================" -ForegroundColor Green
Write-Host "Download concluído com sucesso!" -ForegroundColor Green
Write-Host "===============================================" -ForegroundColor Green
Write-Host ""
Write-Host ("Tamanho: {0:N2} GB" -f $Size)
Write-Host ""
Write-Host "Modelo disponível em:"
Write-Host $TargetDir
Write-Host ""