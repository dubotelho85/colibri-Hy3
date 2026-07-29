# Arquitetura do Colibri (Engine Original)

## Visão Geral

Colibri é um motor de inferência em C puro para modelos Transformer Mixture-of-Experts (MoE),
projetado para executar modelos massivos (744B parâmetros) com streaming de experts do disco.

### Princípio Fundamental

Apenas os pesos densos (atenção, embeddings, shared experts, normas) residem em RAM.
Os experts roteados são carregados sob demanda do disco, cacheados em LRU e
evictados sob pressão de memória.

---

## Estrutura de Diretórios

```
colibri/
  c/                  # Engine C (~80k linhas, ~25 arquivos)
    colibri.c         # Engine principal: GLM-5.2 (MLA, MoE, 7125 linhas)
    inkling.c         # Engine secundário: arquitetura Inkling (1501 linhas)
    st.h              # Leitor safetensors (pread-based, sem mmap)
    tok.h             # Tokenizer BPE byte-level (cl100k/o200k)
    quant.h           # Kernels SIMD de matmul quantizado (AVX2/AVX-512/NEON)
    tier.h            # Cache LFRU para slots de experts residentes
    grammar.h         # Parser GBNF byte-level + PDA
    sample.h          # RNG xorshift64*, argmax, top-p, stop-set
    json.h            # Parser JSON recursivo descendente
    schema_gbnf.h     # Compilador JSON-Schema -> GBNF
    decode_batch.h    # Parser de header de batch ColiSubmit
    telemetry.h       # Protocolo de dashboard, métricas, hardware probe
    kv_persist.h      # Persistência de cache KV em disco
    backend_cuda.h/.cu       # Backend CUDA (DLL)
    backend_cuda_ink.h/.cu   # Backend CUDA mínimo para inkling
    backend_loader.c         # Carregador runtime de coli_cuda.dll
    backend_gpu_compat.h     # Camada de portabilidade CUDA <-> HIP
    backend_metal.h/.mm      # Backend Metal para Apple Silicon
    compat.h          # Compatibilidade cross-platform
    uring.h           # Interface io_uring Linux para leitura async
    fse_coli.h        # Compressão/descompressão FSE (grammar)
    Makefile          # Build system cross-platform
    build_cuda.bat    # Script de build CUDA Windows
    openai_server.py  # Servidor HTTP compatível com OpenAI
    doctor.py         # Script de diagnóstico
    resource_plan.py  # Planejamento de memória
    download_fp8.py   # Download de pesos FP8
  colibri/
    __init__.py
    cli.py            # CLI `coli` instalável via pip
  pyproject.toml
```

---

## Fluxo de Inicialização

```
main()
  |
  +-> tunedmp()              # Tuning OpenMP: hot-thread policy
  +-> SNAP env               # Diretório do modelo
  +-> model_init()           # Carrega config.json
  |     +-> st_open_all()    # Abre arquivos safetensors
  |     +-> Cfg: hidden, n_layers, n_heads, n_experts, topk, etc.
  |     +-> tok_read_file()  # Carrega tokenizer (cl100k/o200k)
  |     +-> qt_load()        # Carrega pesos densos (embedding, normas)
  |     +-> pin_load()       # Carrega expert PIN (hot-store)
  |     +-> cap_for_ram()    # Ajusta cache expert para budget RAM
  +-> run_text/serve/score   # Modo de execução
```

---

## Fluxo de Inferência

### Prefill (step())

```
step(ids, S, pos_base):
  embed_row(ids[s]) -> x[s, hidden]
  layers_forward(x, S, pos_base)
  mtp_absorb(ids[1:], h_all, S-1)
  rmsnorm(last, final_norm)
  matmul_qt(lm_head, last)  # logits [vocab]
```

### Layer Forward

```
layer_forward_rows(x, S):
  rmsnorm(x, in_ln) -> nrm
  attention_rows(x, nrm, S)  # MLA absorption (S<=4) ou full
  residual add
  rmsnorm(x, post_ln) -> nrm
  if sparse:
    moe(x, nrm, S)  # Router sigmoid + expert matmuls
  else:
    matmul(gate) + silu + matmul(up) + matmul(down)
  residual add
```

### MoE com Streaming

```
moe(x, nrm, S):
  FASE A: Router
    sigmoid(x @ W_router + bias) -> scores
    topk(scores, K) -> expert indices

  FASE B: Batch-union
    Unir experts únicos necessários por todos os tokens do batch

  FASE C/D: Resolve experts
    Para cada expert único:
      if PIN: usa de pin[] (nunca evicta)
      elif ecache hit: usa de ecache[] (LRU)
      else: expert_load() do disco -> ws[] (load paralelo via PIPE/URING)
    Se ecache cheio: tier_pick_swap() evicção LFRU

  FASE E: Shared expert
    sh_gate, sh_up, sh_down (sempre residente)
```

---

## Pipeline de I/O Assíncrono

### PIPE Mode (Windows default)

```
dispatch():
  |-> pipe_dispatch(): publica estado do batch com cursor lock-free
  |-> pipe_worker(): workers fazem CAS, carregam experts em ws[]
  |-> pipe_wait(): main thread spin/yield em ready[q]
```

### URING Mode (Linux)

```
URING:
  |-> io_uring_setup: fila de submissão
  |-> Até 512 requests in flight, 64 loads por batch
  |-> O_DIRECT support: reads alinhados 4K
```

### PILOT Prefetch

```
PILOT=1:
  |-> Prefetch experts da PRÓXIMA layer baseado no routing atual
  |-> PILOT_REAL: carrega completo em ecache[L+1]
  |-> PILOT_TWO: two-step com shared-expert approximation
  |-> COUPLE: co-activation tables offline
```

---

## Sistema de Cache

### Três Níveis

1. **PIN (hot-store)**: Pré-carregados no startup, MLOCK'd, nunca evictados
2. **LRU ecache**: Pool per-layer, evicção LFRU (frequência + recência)
3. **Working set (ws[])**: 64 slots, load paralelo para o batch atual

### Algoritmo LFRU (tier.h)

```
tier_lfru_score(heat, last, clock):
  age = clock - last
  recent = age < 255 ? 255 - age : 0
  return (heat << 8) | recent

- Frequência (heat) é o sinal primário
- Recência (last) desempate, máximo 255 pontos
- 1 count de frequência vale 256 pontos (não deixando recência dominar)
```

---

## Quantização

| fmt | Nome | bits/param | Estrutura |
|-----|------|-----------|-----------|
| 0 | f32 | 32 | float32 |
| 1 | int8 per-row | 8 | int8 + f32 scale por output row |
| 2 | int4 per-row | 4 | 2 valores/byte + f32 scale por row |
| 3 | int2 per-row | 2 | 4 valores/byte + f32 scale |
| 4 | int4 grouped | 4+grupo | nibbles + scale por grupo |
| 5 | int3 g64 | 3.5 | 24B/64 inputs + f32 scale |
| 6 | E8/IQ3 lattice | 3.0625 | 98B/256 weights |

---

## Backend CUDA

- **DLL separada** (`coli_cuda.dll`) carregada em runtime via `backend_loader.c`
- Contorna incompatibilidade MinGW + nvcc no Windows
- Suporta Tensor Cores (int4 WMMA, int8, fp16)
- Multi-GPU: round-robin para tensores densos
- Expert tier em VRAM: auto-fill para VRAM livre
- P2P: `coli_cuda_pipe_peer_copy` para atenção sharded entre GPUs

### Distribuição Multi-GPU (Plano)

- **GPU0 (RTX 5090)**: Dense, Attention, KV Cache
- **GPU1 (RTX 4090)**: Experts, Overflow, Prefetch

---

## Parâmetros do Modelo GLM-5.2

| Propriedade | Valor |
|------------|-------|
| Layers | 78 |
| Hidden (D) | 6144 |
| Heads (H) | 64 |
| Routed experts | 256 |
| Top-K | 8 |
| Shared experts | 2 |
| q_lora_rank | 2048 |
| kv_lora_rank | 512 |
| qk_rope_dim | 64 |
| MoE intermediate | 2048 |
| Expert bytes (int4) | ~19 MB |
| Total resident (int4) | ~8.7 GB |

---

## Variáveis de Ambiente Principais

| Variável | Função |
|----------|--------|
| `SNAP` | Diretório do modelo |
| `PIN` | Hot-store de usage history |
| `PIN_GB` | Budget para pinned experts |
| `RAM_GB` | Budget total de RAM |
| `CTX` | Tamanho do contexto |
| `PIPE` | Async expert load pipeline |
| `URING` | io_uring backend (Linux) |
| `DIRECT` | O_DIRECT para leitura de experts |
| `COLI_CUDA` | Habilita backend CUDA |
| `CUDA_EXPERT_GB` | VRAM budget para expert tier |
| `CUDA_DEVICES` | IDs dos dispositivos GPU |
| `DRAFT` | Profundidade MTP |
| `GRAMMAR` | Grammar-constrained decoding |
| `SERVE` | Modo servidor persistente |
| `KV_SLOTS` | Número de slots de contexto |
