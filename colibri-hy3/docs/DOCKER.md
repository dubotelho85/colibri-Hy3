# Colibri-Hy3 Multi-GPU Docker Setup

## Requisitos

- **Docker** 24+ com `nvidia-container-toolkit` instalado
- **NVIDIA drivers** 550+ (RTX 5090) / 535+ (RTX 4090)
- **Modelo Hy3-GGUF** baixado (~102 GB)

## Instalar NVIDIA Container Toolkit

```bash
# Linux (Ubuntu/Debian)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -sL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Baixar o Modelo

```bash
# Opcao 1: Baixar no host
huggingface-cli login
huggingface-cli download AngelSlim/Hy3-GGUF Hy3-Q2_K_XL-mtp.gguf \
  --local-dir ./models --resume-download --max-workers 16

# Opcao 2: Baixar dentro do container
docker compose run --rm colibri-hy3 --bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli download AngelSlim/Hy3-GGUF Hy3-Q2_K_XL-mtp.gguf \
  --local-dir /models --resume-download
```

## Estrutura de Diretorios

```
colibri-hy3/
  models/          # Modelos GGUF (montado em /models)
    Hy3-Q2_K_XL-mtp.gguf
  nvme/            # Cache NVMe (montado em /nvme)
  cache/           # Cache HuggingFace (montado em /cache)
  build/           # Artefatos de build
  compose.yaml     # Docker Compose principal
```

## Uso

### Compilar e Iniciar Servidor

```bash
# Build da imagem
docker compose build

# Iniciar servidor API
docker compose up -d

# Ver logs
docker compose logs -f

# Testar healthcheck
curl http://localhost:8080/health

# Testar chat completion
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"hy3-q2_k_xl","messages":[{"role":"user","content":"Ola"}],"stream":false}'
```

### Diagnostico

```bash
docker compose run --rm colibri-hy3 --doctor
```

### Benchmark

```bash
docker compose run --rm colibri-hy3 --benchmark
```

### Shell Interativo

```bash
docker compose run --rm colibri-hy3 --bash
```

## Configuracao Multi-GPU

O `compose.yaml` ja configura 2 GPUs com `count: 2`. Para validar:

```bash
# Ver GPUs disponiveis no container
docker compose run --rm colibri-hy3 --bash -c "nvidia-smi && ls -la /models/"
```

Variaveis de ambiente para controle:

| Variavel | Default | Descricao |
|----------|---------|-----------|
| `CUDA_DEVICES` | `0,1` | IDs das GPUs |
| `MODEL_PATH` | `/models/Hy3-Q2_K_XL-mtp.gguf` | Caminho do modelo |
| `PORT` | `8080` | Porta do servidor API |
| `SLOTS` | `4` | Slots de cache KV |
| `COLI_POLICY` | `balanced` | Politica de operacao |

## Desenvolvimento

Para desenvolvimento com codigo fonte montado ao vivo:

```bash
# Usar override de dev (monta src/ como volume)
docker compose -f compose.yaml -f compose.dev.yaml up -d

# Recompilar de dentro do container
docker compose exec colibri-hy3 --build

# Ou compilar manualmente
docker compose exec colibri-hy3 bash -c "cd /workspace/colibri-hy3 && \
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DCOLI_CUDA=ON && \
  cmake --build build --parallel \$(nproc)"
```

## Notas

- O modelo Hy3-Q2_K_XL tem ~102 GB. Certifique-se de ter espaco em disco.
- RTX 5090 (32 GB VRAM) + RTX 4090 (24 GB VRAM) = 56 GB VRAM total.
- Para otimizar I/O, monte o diretorio do modelo em um NVMe.
- `shm_size: 64gb` necessario para comunicacao inter-processo.
- `ulimit memlock=-1` permite paginação de memoria grande.
