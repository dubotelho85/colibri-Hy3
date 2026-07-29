# Arquitetura Hy3 (Tencent Hunyuan Large)

## Visão Geral

Hy3 é um modelo de linguagem MoE (Mixture of Experts) desenvolvido pela Tencent,
derivado da linhagem Hunyuan (arquitetura `hy_v3` no GGUF).

- **Parâmetros Totais**: 295B
- **Parâmetros Ativos**: 21B
- **Licença**: Apache 2.0
- **Base**: Hunyuan Large

---

## Parâmetros Arquiteturais

| Propriedade | Hy3 | GLM-5.2 | Diferença Chave |
|------------|-----|---------|-----------------|
| **Hidden Size** | 4096 | 6144 | GLM maior |
| **Layers** | 80 | 78 | Hy3: +2 layers |
| **Attention Heads** | 64 (GQA, 8 KV) | 64 (MLA) | MLA vs GQA |
| **Expert Intermediate** | 1536 | 2048 | GLM maior |
| **Dense Intermediate** | 13312 | 8192 | Hy3 maior denso |
| **N Experts** | 192 | 256 | GLM mais experts |
| **Top-K** | 8 | 8 | Igual |
| **Shared Experts** | 1 | 2 | Hy3: 1 shared |
| **First Dense Layers** | 1 | 3 | Hy3: 1 dense |
| **Router** | Sigmoid | Sigmoid + noaux_tc | Similar |
| **Route Norm** | Sim | Não | Hy3 normalize routing |
| **Expert Bias** | Sim | Sim | Ambos |
| **QK Norm** | Sim | Não implementado | Hy3 tem q_norm, k_norm |
| **Context** | 256K | 128K | Hy3 maior contexto |
| **MTP** | 1 layer | 1 layer | Ambos |
| **Vocab** | 120832 | ~151000 | Similar |
| **Activation** | SiLU | SiLU | Igual |

---

## Estrutura por Layer

### Layer 0 (Dense FFN)

```
input
  -> input_layernorm (RMSNorm)
  -> self_attn (GQA: 64 heads, 8 KV heads, RoPE, QK norm)
    -> post_attention_layernorm (RMSNorm)
    -> dense MLP (intermediate_size=13312)
  -> residual add
```

### Layers 1-79 (MoE)

```
input
  -> input_layernorm (RMSNorm)
  -> self_attn (GQA: 64 heads, 8 KV heads, RoPE, QK norm)
    -> post_attention_layernorm (RMSNorm)
    -> router (sigmoid, 192 experts -> top-8)
    -> shared expert (1, sempre ativo)
    -> 8 routed experts (cada: gate + up -> SiLU -> down)
  -> residual add
```

### MTP Head (Layer 80)

```
input: concat(emb(token_{t+1})_norm, h_last_norm)
  -> MTP attention layer
  -> MTP MLP layer
  -> lm_head projection -> logits para token_{t+2}
```

---

## Tensores GGUF (hy_v3)

### Atenção (por layer)
```
blk.{l}.attn_q.weight     [4096, 4096]      # query (64 heads * 64 head_dim)
blk.{l}.attn_k.weight     [4096, 1024]      # key (8 KV heads * 128 head_dim)
blk.{l}.attn_v.weight     [4096, 1024]      # value (8 KV heads * 128 head_dim)
blk.{l}.attn_o.weight     [4096, 4096]      # output
blk.{l}.attn_q_norm.weight [64]             # QK norm (query)
blk.{l}.attn_k_norm.weight [64]             # QK norm (key)
```

### FFN/Router (por layer)
```
blk.{l}.ffn_gate.weight   [4096, 192]       # router weights
blk.{l}.ffn_gate.bias     [192]             # expert bias
```

### Shared Expert (por layer)
```
blk.{l}.ffn_gate_shexp.weight [4096, 1536]
blk.{l}.ffn_up_shexp.weight   [4096, 1536]
blk.{l}.ffn_down_shexp.weight [1536, 4096]
```

### Routed Experts (por layer) - 3D tensors
```
blk.{l}.ffn_gate_exps.weight [192, 1536, 4096]
blk.{l}.ffn_up_exps.weight   [192, 1536, 4096]
blk.{l}.ffn_down_exps.weight [192, 4096, 1536]
```

### Embedding / LM Head
```
token_embd.weight           [120832, 4096]
output_norm.weight           [4096]
token_embd_norm.weight      [4096]           # MTP input norm
```

---

## Quantização (Q2_K_XL)

### K-Quant Family
- `Q2_K`: 2-bit primário, fração em FP16 para outliers
- `_XL`: "extra large" -- mais bits para tensores importantes

### Mixed-Precision Recipe

| Tensor | Bits | Razão |
|--------|------|-------|
| Attention Q/K/V/O | q8_0 / q4_K | Pequenos, alta sensibilidade |
| Token embedding / lm_head | q8_0 | Pequenos, críticos |
| Shared experts | q5_K - q6_K | Fogo toda layer, alto impacto |
| Routed experts | IQ1_M - IQ3_XXS | Dominam tamanho, compressão agressiva |
| MTP head | K-quant (não IQ) | imatrix não inclui MTP |

### Tamanhos por Quantização

| Quant | Tamanho (com MTP) | Compressão vs BF16 |
|-------|-------------------|-------------------|
| IQ1_M | 91.8 GB | ~3.2x |
| Q2_K_XL | 102 GB | ~2.9x |
| Q3_K_M | 136 GB | ~2.2x |
| Q4_K_M | 185 GB | ~1.6x |

---

## Diferenças do GLM-5.2 para Adaptação

### O que é IGUAL (reuso direto do Colibri):
- Router sigmoid com expert bias
- Shared expert sempre ativo
- MTP head
- First-k-dense layers
- Estrutura MoE (gate/up/down por expert)
- Streaming de experts do disco
- Cache LRU com pin (hot-store)

### O que é DIFERENTE (precisa adaptar):
1. **Atenção**: GQA (8 KV heads) ao invés de MLA
   - Sem KV compression (kv_lora)
   - QK normas (q_norm, k_norm) por layer
   - RoPE padrão (não interleaved parcial)

2. **Config**: hidden=4096, n_heads=64, n_kv_heads=8
   - head_dim = 128 (não qk_rope + qk_nope + v_head)

3. **Dense FFN**: intermediate=13312 (vs 8192 no GLM)
   - Layer 0 apenas

4. **Expert**: 192 experts, intermediate=1536 (vs 2048)
   - 1 shared (vs 2 no GLM)

5. **Tokenizer**: vocab=120832 (vs ~151000)
   - Formato BPE padrão (não cl100k específico)

6. **Pesos 3D**: ffn_gate_exps [192, 1536, 4096]
   - No GLM: experts são tensores 2D separados (um arquivo .qs por expert)
   - No Hy3 GGUF: experts são 3D com primeiro eixo = expert_id

---

## Estratégia de Adaptação

### FASE 6a: Parser de Config Hy3
- Adicionar `hy_v3` ao seletor de arquitetura
- Mapear config.json -> Cfg (hidden, layers, heads, etc.)
- Detectar QK norm e habilitar

### FASE 6b: Tokenizer
- Usar BPE padrão (tok.h já suporta)
- Vocab 120832

### FASE 6c: Atenção GQA
- Substituir MLA por GQA padrão
- QKV projections separadas
- RoPE no Q e K
- QK norm pós-RoPE

### FASE 6d: Expert Loading
- Adaptar st.h para ler tensores 3D
- Extrair slab do expert do tensor [N, I, O] dimension

### FASE 6e: Shared Expert
- 1 shared (n_shared=1)
- Pesos 2D normais
