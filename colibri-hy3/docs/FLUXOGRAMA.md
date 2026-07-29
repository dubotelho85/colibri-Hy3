# Fluxograma Completo — Colibri-Hy3 Multi-GPU

## Fluxo de Inicializacao

```mermaid
graph TD
    A["main()"] --> B["tunedmp() Tuning OpenMP"]
    B --> C["Ler SNAP env (diretorio do modelo)"]
    C --> D["model_init()"]
    D --> E["st_open_all() Abrir safetensors"]
    E --> F["Ler config.json"]
    F --> G["Detectar arquitetura hy_v3"]
    G --> H["Configurar Cfg: hidden, layers, heads, experts, topk, etc."]
    H --> I["tok_read_file() Carregar tokenizer"]
    I --> J["qt_load() Carregar pesos densos"]
    J --> K["pin_load() Carregar expert PIN (hot-store)"]
    K --> L["cap_for_ram() Ajustar cache expert"]
    L --> M["gpu_init() Detectar GPUs"]
    M --> N{"Multi-GPU?"}
    N -->|"Sim"| O["gpu_manager_init() Distribuir carga"]
    N -->|"Nao"| P["Modo single GPU/CPU"]
    O --> Q["GPU0 (RTX 5090): Dense + Attention + KV"]
    O --> R["GPU1 (RTX 4090): Experts + Overflow + Prefetch"]
    Q --> S["Upload pesos densos para GPU0 VRAM"]
    R --> T["Upload expert PIN para GPU1 VRAM"]
    S --> U["Pronto para inferencia"]
    T --> U
    P --> U
```

## Fluxo de Inferencia (Prefill)

```mermaid
graph TD
    A["step(ids, S, pos_base)"] --> B["embed_row() Embedding lookup"]
    B --> C["layers_forward(x, S, pos_base)"]
    C --> D["Para cada layer L"]
    D --> E["rmsnorm(x, in_ln) -> nrm"]
    E --> F{"Layer tipo?"}
    F -->|"Densa L==0"| G["attention_rows() GQA com RoPE"]
    F -->|"MoE L>=1"| H["attention_rows() GQA com RoPE"]
    G --> I["residual add"]
    H --> I
    I --> J["rmsnorm(x, post_ln) -> nrm"]
    J --> K{"Layer tipo?"}
    K -->|"Densa"| L["dense_mlp() gate+up+down"]
    K -->|"MoE"| M["moe() Router + Experts"]
    M --> N["residual add"]
    L --> N
    N --> O["Proxima layer"]
    O --> C
    C --> P["mtp_absorb() Treinar MTP head"]
    P --> Q["rmsnorm(last, final_norm)"]
    Q --> R["matmul_qt(lm_head, last) Logits"]
```

## MoE com Streaming de Experts

```mermaid
graph TD
    A["moe(x, nrm, S)"] --> B["FASE A: Router"]
    B --> C["sigmoid(x @ W_router + expert_bias)"]
    C --> D["topk(scores, 192) -> 8 experts"]
    D --> E["FASE B: Batch-union"]
    E --> F["Unir experts unicos do batch"]
    F --> G["FASE C: Resolve experts"]
    G --> H{"Expert em PIN?"}
    H -->|"Sim"| I["Usar de pin[] (nunca evicta)"]
    H -->|"Nao"| J{"Expert em ecache?"}
    J -->|"Sim"| K["Usar de ecache[] (LRU)"]
    J -->|"Nao"| L["expert_load() do disco"]
    L --> M["Carregar slab em ws[] via PIPE/URING"]
    I --> N["FASE D: Expert matmuls"]
    K --> N
    M --> N
    N --> O["Para cada expert: gate_proj + up_proj + SiLU + down_proj"]
    O --> P["Combinar weighted sum com router scores"]
    P --> Q["FASE E: Shared expert"]
    Q --> R["sh_gate + sh_up + sh_down (sempre residente)"]
    R --> S["Residual add + output"]
```

## Pipeline Assincrono Multi-GPU

```mermaid
graph TD
    A["Token Input"] --> B["CPU: Router (FASE A)"]
    B --> C["CPU: Identificar experts necessarios"]
    C --> D{"Expert em GPU1 VRAM?"}
    D -->|"Sim"| E["GPU1: Expert matmul (Tensor Cores)"]
    D -->|"Nao"| F{"Expert em RAM?"}
    F -->|"Sim"| G["CPU/GPU1: Expert matmul do RAM"]
    F -->|"Nao"| H["NVMe: Expert load (PIPE/URING)"]
    H --> I["RAM: Slab do expert"]
    I --> J["CUDA Upload GPU1"]
    J --> E
    E --> K["GPU0: Attention GQA (GPU0)"]
    K --> L["GPU0: Shared expert (GPU0)"]
    L --> M["GPU0: Residual add"]
    M --> N["Proximo token/decode"]
    
    O["PILOT Prefetch"] --> P["Prever experts prox layer"]
    P --> Q["Prefetch NVMe -> RAM / GPU1"]
```

## Decode Multi-Slot (Batched)

```mermaid
graph TD
    A["run_serve_mux()"] --> B["Pool de KV slots (1-16)"]
    B --> C["Mapear request -> slot por prefixo KV"]
    C --> D["step_decode_batch()"]
    D --> E["Ragged decode: S=NSLOTS tokens"]
    E --> F["Batch-union: experts unicos para todo batch"]
    F --> G["Uma chamada layers_forward() para todas slots"]
    G --> H["Cada slot sua propria KV cache"]
    H --> I["STAT: tokens/s, hit%, RSS"]
```

## Pipeline de I/O Assincrono

```mermaid
graph TD
    A["dispatch()"] --> B["pipe_dispatch()"]
    B --> C["Publicar batch state com generation tag"]
    C --> D["pipe_worker()"]
    D --> E["CAS-advance cursor"]
    E --> F["expert_load() via pread / io_uring"]
    F --> G["Depositar slab em ws[]"]
    G --> H["Set ready[q] flag"]
    H --> I["pipe_wait()"]
    I --> J["Main thread spin/yield em ready[]"]
    J --> K["Processar experts prontos enquanto workers continuam"]
```

## Cache Hierarchy

```mermaid
graph TD
    subgraph "Nivel 0 GPU1 VRAM (RTX 4090)"
        A["Expert PIN (hot-store)"]
        B["Expert frequentes (LRU)"]
    end
    subgraph "Nivel 1 RAM (CPU)"
        C["Expert cache (ecache[])"]
        D["Working set (ws[] 64 slots)"]
        E["Expert PIN fallback"]
    end
    subgraph "Nivel 2 NVMe"
        F["Modelo GGUF em disco"]
        G["Paged experts"]
    end
    
    F -->|"PIPE/URING load"| D
    D -->|"LRU promotion"| C
    C -->|"Frequencia alta"| A
    A -->|"GPU compute"| H["GPU1 Compute"]
    C -->|"CPU compute"| I["CPU Compute"]
    D -->|"Working set"| H
    D -->|"Working set"| I
```

## API Server

```mermaid
graph TD
    A["HTTP Request"] --> B["openai_server.py (Python)"]
    B --> C["Roteamento"]
    C --> D["/v1/chat/completions"]
    C --> E["/v1/completions"]
    C --> F["/v1/models"]
    C --> G["/health"]
    C --> H["/metrics"]
    D --> I["Forks coli serve subprocess"]
    I --> J["Protocolo byte-level stdin/stdout"]
    J --> K["Streaming response"]
    K --> L["OpenAI-compatible JSON"]
```

## Estrategia Multi-GPU

```mermaid
graph TD
    subgraph "GPU0 RTX 5090 (32GB VRAM)"
        A["Dense weights (attention, shared expert, norms)"]
        B["KV Cache (contexto ativo)"]
        C["Attention GQA compute"]
        D["Shared expert compute"]
        E["LM Head compute"]
    end
    subgraph "GPU1 RTX 4090 (24GB VRAM)"
        F["Expert PIN (hot experts)"]
        G["Expert LRU cache"]
        H["Expert matmul (gate+up+down)"]
        I["Overflow experts (RAM transfer)"]
    end
    subgraph "CPU RAM (64GB+)"
        J["ecache[] - expert LRU pool"]
        K["Pending expert loads"]
        L["PILOT prefetch buffer"]
    end
    subgraph "NVMe (2TB+)"
        M["GGUF model file"]
        N["Expert storage"]
    end
    
    M -->|"PIPE/URING"| K
    K -->|"PCIe"| J
    J -->|"PCIe"| G
    J -->|"CUDA upload"| F
    A -->|"GPU0 compute"| C
    C -->|"Result"| D
    F -->|"GPU1 compute"| H
    H -->|"P2P transfer"| D
```

## Ciclo de Vida de um Expert

```mermaid
graph LR
    A["NVMe: ffn_gate_exps[192, 1536, 4096]"] -->|"pread() PIPE/URING"| B["RAM: slab[expert_id]"]
    B -->|"CUDA upload async"| C["GPU1 VRAM: expert tensor"]
    C -->|"Tensor Core matmul"| D["GPU1 Compute"]
    D -->|"Resultado volta CPU/RAM"| E["Accum + combine"]
    B -->|"LRU promotion"| F["ecache slot"]
    F -->|"LRU eviction"| G["Free slab"]
    C -->|"LRU eviction GPU"| H["Free GPU memory"]
    
    I["PILOT prefetch"] -->|"Baseado em routing atual"| B
```
