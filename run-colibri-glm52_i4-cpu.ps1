$ErrorActionPreference = "Stop"

# ==========================================================
# Configuração
# ==========================================================

$ProjectDir = "D:\github\51-colibri-sandbox\colibri\c"
$ModelDir   = "D:\github\51-colibri-sandbox\nvme\glm52_i4"

$Venv = Join-Path $ProjectDir ".venv"

# RTX 4090
$env:CUDA_VISIBLE_DEVICES="0"

# memória CUDA
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# tokenizer
$env:TOKENIZERS_PARALLELISM="false"

# cache
$env:HF_HOME="D:\github\51-colibri-sandbox\nvme\.cache"

# ==========================================================
# Verificações
# ==========================================================

if (!(Test-Path $ProjectDir))
{
    throw "Projeto Colibri não encontrado."
}

if (!(Test-Path $ModelDir))
{
    throw "Modelo não encontrado."
}

Set-Location $ProjectDir

# ==========================================================
# Ambiente Python
# ==========================================================

if (!(Test-Path $Venv))
{
    Write-Host ""
    Write-Host "Criando ambiente virtual..."
    Write-Host ""

    python -m venv .venv
}

& "$Venv\Scripts\Activate.ps1"

python -m pip install --upgrade pip

# ==========================================================
# Dependências
# ==========================================================

if (Test-Path "requirements.txt")
{
    pip install -r requirements.txt
}

# ==========================================================
# Executa
# ==========================================================

# python coli plan --model "$ModelDir"
# python coli doctor --model "$ModelDir"
python coli serve --host 127.0.0.1 --port 8000 --model "$ModelDir"