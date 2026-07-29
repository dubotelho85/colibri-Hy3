# Plano de Desenvolvimento — Colibri-Hy3 Multi-GPU (RTX 5090 + RTX 4090)

> Objetivo: Desenvolver uma versão customizada do Colibri capaz de executar o modelo Hy3-GGUF utilizando streaming inteligente de experts, múltiplas GPUs e armazenamento NVMe, disponibilizando uma API compatível com OpenAI.

---

# Visão Geral

## Objetivos

- Executar Hy3-GGUF localmente
- Aproveitar simultaneamente RTX 5090 e RTX 4090
- Minimizar uso de VRAM através de streaming
- Maximizar throughput utilizando prefetch inteligente
- Disponibilizar servidor OpenAI API
- Suportar execução Windows inicialmente
- Manter arquitetura portátil para Linux

- Colobri: https://github.com/JustVugg/colibri
- Hy3: Hy3-Q2_K_XL-mtp.gguf - https://huggingface.co/AngelSlim/Hy3-GGUF

---

# Stack

## Linguagens

- C++
- CUDA
- Python
- CMake
- PowerShell

## Bibliotecas

- CUDA Toolkit
- llama.cpp (branch Hy3)
- GGUF
- HuggingFace Hub
- pybind11 (caso necessário)
- uv
- FastAPI (API auxiliar)
- Prometheus (opcional)
- fmt
- spdlog

---

# Organização do Projeto

```
colibri-hy3/

docs/
plans/
benchmarks/

scripts/

build/
third_party/

src/

core/

scheduler/

prefetch/

cache/

gpu/

cuda/

storage/

pipeline/

loader/

server/

api/

telemetry/

tests/

integration/

performance/

unit/

models/

config/

tools/
```

---

# FASE 1 — Estudo e Preparação

## Objetivos

- Conhecer completamente o Colibri
- Conhecer Hy3
- Conhecer GGUF utilizado

### Entregáveis

- Documento arquitetura Colibri
- Documento arquitetura Hy3
- Fluxograma completo

---

## Atividades

- Clonar Colibri
- Compilar sem alterações
- Executar exemplos
- Mapear código
- Mapear classes
- Mapear fluxo

---

## Resultado esperado

Conhecer exatamente:

```
startup

↓

load config

↓

load tokenizer

↓

load gguf

↓

inference

↓

stream experts
```

---

# FASE 2 — Ambiente

## Objetivos

Automatizar completamente o ambiente.

---

## Scripts

PowerShell

```
install.ps1
```

Responsável por

- instalar Visual Studio Build Tools
- CUDA
- Git
- CMake
- Python
- uv

---

## Script

```
download-model.ps1
```

Baixar

Hy3-GGUF

para

```
nvme/models/
```

---

## Script

```
build.ps1
```

Compilar

- Colibri
- CUDA
- testes

---

## Resultado

Novo desenvolvedor deve conseguir preparar ambiente com apenas

```
.\install.ps1
```

---

# FASE 3 — Compilação Base

## Objetivos

Compilar Colibri original.

### Verificações

- CPU
- GPU
- CUDA
- leitura GGUF
- tokenizer
- benchmark

---

## Entregáveis

```
colibri.exe
```

funcionando.

---

# FASE 4 — Benchmark Base

Executar benchmark.

Coletar

- Tokens/s
- Latência
- RAM
- VRAM
- SSD
- GPU

Salvar resultados.

---

# FASE 5 — Fork do Projeto

Criar

```
colibri-hy3
```

Alterações:

```
core/

scheduler/

storage/

gpu/
```

---

# FASE 6 — Suporte Hy3

Objetivos

Adicionar suporte oficial ao Hy3.

Implementar

- parser
- tokenizer
- configuração
- experts
- dense layers

Testes

- carregamento
- inferência
- geração

---

# FASE 7 — Novo Scheduler

Substituir scheduler atual.

Novo fluxo

```
Token

↓

Router

↓

Experts necessários

↓

Cache

↓

GPU

↓

Inference
```

---

## Recursos

Cache de experts

Fila de leitura

Fila de escrita

Fila GPU

Fila CPU

---

# FASE 8 — Multi GPU

Objetivo

Suporte completo

```
GPU0

RTX 5090
```

Responsável

- Dense
- Attention
- KV

---

```
GPU1

RTX4090
```

Responsável

- Experts
- Overflow
- Prefetch

---

Implementar

```
GPU Manager
```

Capaz de

- detectar GPUs
- medir VRAM
- distribuir carga

---

# FASE 9 — Cache Inteligente

Implementar

```
ExpertCache
```

Níveis

```
VRAM

↓

RAM

↓

NVMe
```

Políticas

- LRU
- LFU
- Adaptive

---

# FASE 10 — Prefetch Inteligente

Enquanto

```
Expert A

executando
```

Carregar

```
Expert B
```

Critérios

- histórico
- frequência
- probabilidade

---

# FASE 11 — Pipeline Assíncrono

Pipeline

```
SSD

↓

RAM

↓

CUDA Upload

↓

GPU

↓

Inference
```

Tudo assíncrono.

---

# FASE 12 — Compressão

Implementar

Experts frios

↓

Compactação

↓

RAM

↓

Descompactação automática

---

# FASE 13 — API

Servidor

Compatível

```
OpenAI API
```

Endpoints

```
/chat/completions

/completions

/models

/health

/metrics
```

---

# FASE 14 — Configuração

Criar

```
config.yaml
```

Exemplo

```yaml
model:

path:

gpu0:

gpu1:

prefetch:

cache:

scheduler:

api:
```

---

# FASE 15 — Observabilidade

Implementar

Logs

```
INFO

WARN

ERROR

DEBUG
```

Métricas

- Tokens/s
- Cache Hit
- Cache Miss
- SSD Read
- RAM
- VRAM
- Experts carregados

---

# FASE 16 — Benchmarks

Executar

Hy3 IQ1

Hy3 IQ2

Hy3 IQ3

Comparar

- 5090
- 4090
- CPU

---

# FASE 17 — Testes

## Unitários

- cache
- scheduler
- tokenizer
- parser
- pipeline

---

## Integração

- carregar modelo
- inferência
- troca de experts
- streaming

---

## Stress

- 24 horas

- 100 sessões

- 1000 prompts

---

## Regressão

Comparar

- saída
- velocidade
- memória

---

# FASE 18 — Ferramentas

Criar

```
doctor
```

Verifica

- CUDA
- GPU
- SSD
- RAM
- Modelo

---

Criar

```
benchmark
```

Executa benchmark automaticamente.

---

Criar

```
stats
```

Mostra

- Tokens/s
- Cache
- GPU

---

# FASE 19 — Empacotamento

Gerar

```
release/

bin/

config/

scripts/

docs/

examples/
```

---

# FASE 20 — Documentação

Criar

- Guia instalação
- Guia configuração
- Guia benchmark
- Guia API
- Guia troubleshooting
- Guia desenvolvimento
- Guia arquitetura

---

# Execução Final

## Preparação

```
git clone ...

.\install.ps1

.\download-model.ps1

.\build.ps1
```

---

## Benchmark

```
colibri benchmark
```

---

## Doctor

```
colibri doctor
```

---

## Iniciar servidor

```
colibri serve
```

---

## API

```
http://localhost:8080/v1
```

Compatível com

- OpenAI SDK
- LM Studio
- Open WebUI
- Pi Agent
- OpenCode
- Continue.dev
- Cline
- Roo Code

---

# Critérios de Aceite

## Funcionais

- Modelo Hy3 carregado corretamente.
- Inferência funcional em sessão única e múltiplas sessões.
- Distribuição automática entre RTX 5090 e RTX 4090.
- Streaming de experts sem interrupções.
- API OpenAI compatível.

## Não Funcionais

- Build reproduzível em ambiente limpo.
- Logs estruturados e configuráveis.
- Cobertura mínima de testes unitários de 80%.
- Testes de integração automatizados.
- Documentação completa.
- Benchmark comparativo antes e depois das otimizações.

---

# Evoluções Futuras

## v2

- Suporte a Linux.
- Balanceamento dinâmico por utilização das GPUs.
- Auto-tuning de cache e prefetch.

## v3

- Cluster distribuído (múltiplos computadores).
- Streaming remoto de experts.
- Suporte a InfiniBand/RDMA.

## v4

- Múltiplos modelos simultâneos.
- Hot swap de modelos sem reinicialização.
- Interface Web para monitoramento e administração.
- Painel de métricas em tempo real.