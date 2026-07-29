#include "core/hy3.h"
#include "storage/gguf_reader.h"
#include "gpu/gpu_manager.h"
#include "scheduler/scheduler.h"
#include "cache/expert_cache.h"
#include "prefetch/prefetch.h"
#include "pipeline/pipeline.h"
#include "telemetry/telemetry.h"
#include "api/api_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>

static Hy3Model g_model;
static Scheduler g_sched;
static PrefetchEngine g_prefetch;
static GPUManager g_gpu;
static APIServer g_server;

static float now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float *falloc(int64_t n) {
    if (n < 0 || (uint64_t)n > SIZE_MAX / sizeof(float)) return NULL;
    float *p = malloc((size_t)n * sizeof(float));
    if (!p) { fprintf(stderr, "OOM: falloc %lld\n", (long long)n); exit(1); }
    return p;
}

static float rmsnorm(const float *x, const float *w, float *out, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = s * x[i] * w[i];
    return s;
}

static void rmsnorm_fused(float *x, const float *w, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) x[i] *= s * w[i];
}

static float dot(const float *a, const float *b, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void matmul(float *y, const float *x, const float *w, int S, int I, int O) {
    #pragma omp parallel for
    for (int o = 0; o < O; o++) {
        for (int s = 0; s < S; s++) {
            float sum = 0;
            const float *xs = x + (int64_t)s * I;
            for (int i = 0; i < I; i++) sum += xs[i] * w[(int64_t)o * I + i];
            y[(int64_t)s * O + o] = sum;
        }
    }
}

static void matmul_qt_f32(float *y, const float *x, QTensor *w, int S) {
    matmul(y, x, w->qf, S, w->I, w->O);
}

static void silu(float *y, const float *x, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

static void add_to(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

static void rope(float *q, float *k, int pos, int head_dim, int n_heads, int n_kv_heads) {
    for (int h = 0; h < n_heads; h++) {
        float *qh = q + (int64_t)h * head_dim;
        for (int i = 0; i < head_dim; i += 2) {
            float freq = 1.0f / powf(10000.0f, (float)i / head_dim);
            float theta = pos * freq;
            float c = cosf(theta), s = sinf(theta);
            float v0 = qh[i], v1 = qh[i + 1];
            qh[i] = v0 * c - v1 * s;
            qh[i + 1] = v0 * s + v1 * c;
        }
    }
    for (int h = 0; h < n_kv_heads; h++) {
        float *kh = k + (int64_t)h * head_dim;
        for (int i = 0; i < head_dim; i += 2) {
            float freq = 1.0f / powf(10000.0f, (float)i / head_dim);
            float theta = pos * freq;
            float c = cosf(theta), s = sinf(theta);
            float v0 = kh[i], v1 = kh[i + 1];
            kh[i] = v0 * c - v1 * s;
            kh[i + 1] = v0 * s + v1 * c;
        }
    }
}

static void apply_qk_norm(float *q, float *k, const float *q_norm, const float *k_norm, int n_heads, int n_kv_heads, int head_dim) {
    for (int h = 0; h < n_heads; h++) {
        float *qh = q + (int64_t)h * head_dim;
        float ss = 0;
        for (int i = 0; i < head_dim; i++) ss += qh[i] * qh[i];
        float s = 1.0f / sqrtf(ss / head_dim + 1e-6f);
        for (int i = 0; i < head_dim; i++) qh[i] *= s * q_norm[i];
    }
    for (int h = 0; h < n_kv_heads; h++) {
        float *kh = k + (int64_t)h * head_dim;
        float ss = 0;
        for (int i = 0; i < head_dim; i++) ss += kh[i] * kh[i];
        float s = 1.0f / sqrtf(ss / head_dim + 1e-6f);
        for (int i = 0; i < head_dim; i++) kh[i] *= s * k_norm[i];
    }
}

static void attention_gqa_cpu(Hy3Model *m, int layer, const float *x, float *out, int S, int pos_base) {
    Hy3Config *cfg = &m->cfg;
    Hy3Layer *L = &m->L[layer];
    int H = cfg->n_heads, KH = cfg->n_kv_heads, HD = cfg->head_dim;
    int G = H / KH;
    float *q = falloc(H * HD * S);
    float *k = falloc(KH * HD * S);
    float *v = falloc(KH * HD * S);
    float *scores = malloc((int64_t)S * m->max_t * sizeof(float));

    for (int s = 0; s < S; s++) {
        const float *xs = x + (int64_t)s * cfg->hidden;
        float *qs = q + (int64_t)s * H * HD;
        float *ks = k + (int64_t)s * KH * HD;
        float *vs = v + (int64_t)s * KH * HD;
        matmul(qs, xs, L->q.qf, 1, cfg->hidden, H * HD);
        matmul(ks, xs, L->k.qf, 1, cfg->hidden, KH * HD);
        matmul(vs, xs, L->v.qf, 1, cfg->hidden, KH * HD);
        if (cfg->has_qk_norm) apply_qk_norm(qs, ks, L->q_norm, L->k_norm, H, KH, HD);
        rope(qs, ks, pos_base + s, HD, H, KH);
    }

    for (int s = 0; s < S; s++) {
        float *qs = q + (int64_t)s * H * HD;
        for (int pos = 0; pos < m->kv_start[layer]; pos++) {
            float *k_pos = m->Kc[layer] + (int64_t)pos * KH * HD;
            float *v_pos = m->Kc[layer] + m->max_t * KH * HD + (int64_t)pos * KH * HD;
            float score_sum = 0;
            for (int h = 0; h < H; h++) {
                int kh = h / G;
                float *qh = qs + (int64_t)h * HD;
                float *kh_pos = k_pos + (int64_t)kh * HD;
                float s_val = dot(qh, kh_pos, HD) / sqrtf(HD);
                scores[(int64_t)s * m->max_t + pos] = s_val;
                if (h == 0 || s_val > score_sum) score_sum = s_val;
            }
            scores[(int64_t)s * m->max_t + pos] = score_sum;
        }
        float *vs = v + (int64_t)s * KH * HD;
        float *out_s = out + (int64_t)s * cfg->hidden;
        memset(out_s, 0, cfg->hidden * sizeof(float));
        int n_pos = m->kv_start[layer];
        for (int pos = 0; pos < n_pos; pos++) {
            float *v_pos = m->Kc[layer] + m->max_t * KH * HD + (int64_t)pos * KH * HD;
            float att = scores[(int64_t)s * m->max_t + pos];
            for (int h = 0; h < H; h++) {
                int kh = h / G;
                float *vh = v_pos + (int64_t)kh * HD;
                for (int i = 0; i < HD; i++) {
                    out_s[(int64_t)h * HD + i] += att * vh[i];
                }
            }
        }
        matmul(out_s, out_s, L->o.qf, 1, H * HD, cfg->hidden);
    }

    free(q); free(k); free(v); free(scores);
}

static void moe_cpu(Hy3Model *m, int layer, const float *x, float *out, int S) {
    Hy3Config *cfg = &m->cfg;
    Hy3Layer *L = &m->L[layer];
    int hidden = cfg->hidden;

    float *scores = falloc(S * cfg->n_experts);
    hy3_router(m, layer, x, scores, S);

    int *topk_ids = malloc(S * cfg->topk * sizeof(int));
    float *topk_w = malloc(S * cfg->topk * sizeof(float));

    for (int s = 0; s < S; s++) {
        float *ss = scores + (int64_t)s * cfg->n_experts;
        for (int k = 0; k < cfg->topk; k++) {
            int best = 0;
            for (int e = 1; e < cfg->n_experts; e++)
                if (ss[e] > ss[best]) best = e;
            topk_ids[(int64_t)s * cfg->topk + k] = best;
            topk_w[(int64_t)s * cfg->topk + k] = ss[best];
            ss[best] = -1e9;
        }
    }

    float *expert_out = falloc(S * hidden);
    memset(expert_out, 0, S * hidden * sizeof(float));

    for (int s = 0; s < S; s++) {
        for (int k = 0; k < cfg->topk; k++) {
            int eid = topk_ids[(int64_t)s * cfg->topk + k];
            float w = topk_w[(int64_t)s * cfg->topk + k];

            ExpertSlot *slot = NULL;
            int found = 0;
            for (int i = 0; i < m->ecn[layer]; i++) {
                if (m->ecache[layer][i].eid == eid) {
                    slot = &m->ecache[layer][i]; found = 1; break;
                }
            }
            if (!found) {
                for (int i = 0; i < m->ecap; i++) {
                    if (m->ws[i].eid == eid) { slot = &m->ws[i]; found = 1; break; }
                }
            }
            if (!found) {
                int ws_idx = -1;
                for (int i = 0; i < HY3_WS_SLOTS; i++) {
                    if (m->ws[i].eid < 0) { ws_idx = i; break; }
                }
                if (ws_idx < 0) ws_idx = 0;
                hy3_expert_load(m, layer, eid, &m->ws[ws_idx]);
                slot = &m->ws[ws_idx];
                slot->eid = eid;
                m->miss++;
            } else {
                m->hits++;
            }

            if (slot) {
                const float *xs = x + (int64_t)s * hidden;
                float *eo = expert_out + (int64_t)s * hidden;
                float gate[1536], up[1536], act[1536], down[4096];
                int mi = cfg->moe_inter;
                matmul(gate, xs, slot->g.qf, 1, hidden, mi);
                matmul(up, xs, slot->u.qf, 1, hidden, mi);
                silu(act, gate, mi);
                for (int i = 0; i < mi; i++) act[i] *= up[i];
                matmul(down, act, slot->d.qf, 1, mi, hidden);
                for (int i = 0; i < hidden; i++) eo[i] += w * down[i];
            }
        }
    }

    float *sh_out = falloc(S * hidden);
    matmul_qt_f32(sh_out, x, &L->sh_gate, S);
    float *sh_up = falloc(S * cfg->moe_inter);
    matmul_qt_f32(sh_up, x, &L->sh_up, S);
    for (int s = 0; s < S; s++) {
        float *sh = sh_out + (int64_t)s * cfg->moe_inter;
        float *su = sh_up + (int64_t)s * cfg->moe_inter;
        for (int i = 0; i < cfg->moe_inter; i++) sh[i] = sh[i] / (1 + expf(-sh[i])) * su[i];
    }
    float *sh_down = falloc(S * hidden);
    matmul_qt_f32(sh_down, sh_out, &L->sh_down, S);
    for (int s = 0; s < S; s++) {
        float *eo = expert_out + (int64_t)s * hidden;
        float *sd = sh_down + (int64_t)s * hidden;
        float *oo = out + (int64_t)s * hidden;
        for (int i = 0; i < hidden; i++) oo[i] = eo[i] + sd[i];
    }

    free(scores); free(topk_ids); free(topk_w);
    free(expert_out); free(sh_out); free(sh_up); free(sh_down);
}

void hy3_router(Hy3Model *m, int layer, const float *x, float *scores, int S) {
    Hy3Config *cfg = &m->cfg;
    Hy3Layer *L = &m->L[layer];
    int hidden = cfg->hidden, n_experts = cfg->n_experts;

    for (int s = 0; s < S; s++) {
        const float *xs = x + (int64_t)s * hidden;
        float *sc = scores + (int64_t)s * n_experts;
        for (int e = 0; e < n_experts; e++) {
            float dot_val = 0;
            for (int i = 0; i < hidden; i++) dot_val += xs[i] * L->router[(int64_t)e * hidden + i];
            sc[e] = 1.0f / (1.0f + expf(-(dot_val + (L->router_bias ? L->router_bias[e] : 0))));
            if (cfg->has_route_norm) sc[e] *= cfg->routed_scale;
        }
    }
}

void hy3_attention_gqa(Hy3Model *m, int layer, const float *x, float *out, int S, int pos_base) {
    attention_gqa_cpu(m, layer, x, out, S, pos_base);
}

void hy3_moe(Hy3Model *m, int layer, const float *x, float *out, int S) {
    moe_cpu(m, layer, x, out, S);
}

int hy3_step(Hy3Model *m, const int *tokens, int n_tokens, float *logits) {
    Hy3Config *cfg = &m->cfg;
    int hidden = cfg->hidden;
    float *x = falloc(hidden * n_tokens);
    float *h = falloc(hidden * n_tokens);
    float *res = falloc(hidden * n_tokens);

    for (int s = 0; s < n_tokens; s++) {
        const float *emb = m->embed.qf + (int64_t)tokens[s] * hidden;
        memcpy(x + (int64_t)s * hidden, emb, hidden * sizeof(float));
    }

    for (int l = 0; l < cfg->n_layers; l++) {
        Hy3Layer *L = &m->L[l];
        if (n_tokens == 1) {
            memcpy(res, x, hidden * sizeof(float));
            rmsnorm_fused(res, L->in_ln, hidden);
            hy3_attention_gqa(m, l, res, h, n_tokens, m->max_t);
            add_to(x, h, hidden);
            memcpy(res, x, hidden * sizeof(float));
            rmsnorm_fused(res, L->post_ln, hidden);
            if (L->sparse) {
                float *moe_out = falloc(hidden);
                hy3_moe(m, l, res, moe_out, n_tokens);
                add_to(x, moe_out, hidden);
                free(moe_out);
            } else {
                float gate[13312], up[13312], act[13312], down[4096];
                matmul_qt_f32(gate, res, &L->gate_proj, 1);
                matmul_qt_f32(up, res, &L->up_proj, 1);
                silu(act, gate, cfg->dense_inter);
                for (int i = 0; i < cfg->dense_inter; i++) act[i] *= up[i];
                matmul_qt_f32(down, act, &L->down_proj, 1);
                add_to(x, down, hidden);
            }
        } else {
            for (int s = 0; s < n_tokens; s++) {
                float *xs = x + (int64_t)s * hidden;
                float *hs = h + (int64_t)s * hidden;
                memcpy(hs, xs, hidden * sizeof(float));
                rmsnorm_fused(hs, L->in_ln, hidden);
            }
            hy3_attention_gqa(m, l, h, res, n_tokens, m->max_t);
            for (int s = 0; s < n_tokens; s++) {
                float *xs = x + (int64_t)s * hidden;
                add_to(xs, res + (int64_t)s * hidden, hidden);
            }
            for (int s = 0; s < n_tokens; s++) {
                float *xs = x + (int64_t)s * hidden;
                float *hs = h + (int64_t)s * hidden;
                memcpy(hs, xs, hidden * sizeof(float));
                rmsnorm_fused(hs, L->post_ln, hidden);
            }
            if (L->sparse) {
                float *moe_out = falloc(hidden * n_tokens);
                hy3_moe(m, l, h, moe_out, n_tokens);
                for (int s = 0; s < n_tokens; s++)
                    add_to(x + (int64_t)s * hidden, moe_out + (int64_t)s * hidden, hidden);
                free(moe_out);
            } else {
                float gate[13312], up[13312], act[13312], down[4096];
                matmul_qt_f32(gate, h, &L->gate_proj, 1);
                matmul_qt_f32(up, h, &L->up_proj, 1);
                silu(act, gate, cfg->dense_inter);
                for (int i = 0; i < cfg->dense_inter; i++) act[i] *= up[i];
                matmul_qt_f32(down, act, &L->down_proj, 1);
                add_to(x, down, hidden);
            }
        }
    }

    float *last = x + (int64_t)(n_tokens - 1) * hidden;
    rmsnorm_fused(last, m->final_norm, hidden);
    matmul_qt_f32(logits, last, &m->lm_head, 1);

    free(x); free(h); free(res);
    return 0;
}

int hy3_decode(Hy3Model *m, int token, int pos, float *logits) {
    return hy3_step(m, &token, 1, logits);
}

int hy3_expert_load(Hy3Model *m, int layer, int eid, ExpertSlot *slot) {
    (void)m; (void)layer; (void)eid; (void)slot;
    return -1;
}

int hy3_model_init(Hy3Model *m, const char *model_path, int ebits, int dbits) {
    memset(m, 0, sizeof(Hy3Model));
    GGUFReader r;
    if (gguf_open(&r, model_path) < 0) return -1;
    if (gguf_read_header(&r) < 0) return -1;
    if (hy3_config_from_gguf(&m->cfg, &r) < 0) return -1;
    gguf_close(&r);

    Hy3Config *cfg = &m->cfg;
    m->L = calloc(cfg->n_layers, sizeof(Hy3Layer));
    m->ecache = calloc(cfg->n_layers, sizeof(ExpertSlot*));
    m->ecn = calloc(cfg->n_layers, sizeof(int));
    m->ecap = 64;

    for (int l = 0; l < cfg->n_layers; l++) {
        m->ecache[l] = calloc(m->ecap, sizeof(ExpertSlot));
        for (int i = 0; i < m->ecap; i++) m->ecache[l][i].eid = -1;
        m->L[l].sparse = (l >= cfg->first_dense) ? 1 : 0;
    }

    m->max_t = 4096;
    int kv_size = m->max_t * (cfg->n_kv_heads * cfg->head_dim);
    m->Lc = calloc(cfg->n_layers, sizeof(float*));
    m->Rc = calloc(cfg->n_layers, sizeof(float*));
    m->Kc = calloc(cfg->n_layers, sizeof(float*));
    m->kv_start = calloc(cfg->n_layers, sizeof(int));

    for (int l = 0; l < cfg->n_layers; l++) {
        m->Lc[l] = calloc(kv_size * 2, sizeof(float));
        m->Rc[l] = calloc(kv_size * 2, sizeof(float));
        m->Kc[l] = calloc(kv_size * 2, sizeof(float));
    }

    m->embed.qf = falloc(cfg->vocab * cfg->hidden);
    m->lm_head.qf = falloc(cfg->hidden * cfg->vocab);
    m->final_norm = falloc(cfg->hidden);
    m->emb_norm = falloc(cfg->hidden);

    return 0;
}

void hy3_model_free(Hy3Model *m) {
    if (!m) return;
    for (int l = 0; l < m->cfg.n_layers; l++) {
        free(m->Lc[l]); free(m->Rc[l]); free(m->Kc[l]);
        if (m->ecache[l]) {
            for (int i = 0; i < m->ecap; i++)
                hy3_expert_free(&m->ecache[l][i]);
            free(m->ecache[l]);
        }
    }
    free(m->Lc); free(m->Rc); free(m->Kc); free(m->kv_start);
    free(m->L); free(m->ecache); free(m->ecn);
    free(m->embed.qf); free(m->lm_head.qf);
    free(m->final_norm); free(m->emb_norm);
    memset(m, 0, sizeof(Hy3Model));
}

void hy3_expert_free(ExpertSlot *slot) {
    if (!slot) return;
    free(slot->slab); slot->slab = NULL;
    free(slot->fslab); slot->fslab = NULL;
    slot->eid = -1;
    free(slot->g.qf); slot->g.qf = NULL;
    free(slot->u.qf); slot->u.qf = NULL;
    free(slot->d.qf); slot->d.qf = NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf> [options]\n", argv[0]);
        fprintf(stderr, "  Options:\n");
        fprintf(stderr, "    --port N       API server port (default: 8080)\n");
        fprintf(stderr, "    --slots N      KV cache slots (default: 4)\n");
        fprintf(stderr, "    --ebits N      Expert quantization bits (default: 4)\n");
        fprintf(stderr, "    --dbits N      Dense quantization bits (default: 8)\n");
        fprintf(stderr, "    --devices N,N  GPU devices (default: 0,1)\n");
        fprintf(stderr, "    --serve        Start API server\n");
        fprintf(stderr, "    --benchmark    Run benchmark\n");
        fprintf(stderr, "    --doctor       Run diagnostics\n");
        return 1;
    }

    const char *model_path = argv[1];
    int port = 8080, n_slots = 4, ebits = 4, dbits = 8, devices[] = {0, 1}, ndev = 2;
    int serve_mode = 0, benchmark_mode = 0, doctor_mode = 0;

    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--slots") && i + 1 < argc) n_slots = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ebits") && i + 1 < argc) ebits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dbits") && i + 1 < argc) dbits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--devices") && i + 1 < argc) {
            char *s = argv[++i], *p; ndev = 0;
            for (char *tok = strtok_r(s, ",", &p); tok && ndev < 2; tok = strtok_r(NULL, ",", &p))
                devices[ndev++] = atoi(tok);
        }
        else if (!strcmp(argv[i], "--serve")) serve_mode = 1;
        else if (!strcmp(argv[i], "--benchmark")) benchmark_mode = 1;
        else if (!strcmp(argv[i], "--doctor")) doctor_mode = 1;
    }

    fprintf(stderr, "Colibri-Hy3 Multi-GPU Engine\n");
    fprintf(stderr, "Model: %s\n", model_path);
    fprintf(stderr, "Devices: %d GPUs\n", ndev);
    fprintf(stderr, "Expert bits: %d, Dense bits: %d\n", ebits, dbits);

    if (hy3_model_init(&g_model, model_path, ebits, dbits) < 0) {
        fprintf(stderr, "Failed to initialize model\n");
        return 1;
    }

    gpu_manager_init(&g_gpu, devices, ndev);
    gpu_manager_detect(&g_gpu);
    gpu_manager_partition(&g_gpu, &g_model);

    scheduler_init(&g_sched, &g_model, SCHED_PIPE_WORKERS, 0);
    scheduler_start(&g_sched);

    prefetch_engine_init(&g_prefetch, PREDICT_HISTORY, 1);

    if (serve_mode) {
        ServerConfig cfg = { .model = (char*)model_path, .port = port, .n_slots = n_slots };
        api_server_init(&g_server, &cfg);
        api_server_start(&g_server, &g_model);
        while (g_server.running) sleep(1);
    } else if (benchmark_mode) {
        printf("Benchmark mode - not yet implemented\n");
    } else if (doctor_mode) {
        printf("Doctor mode:\n");
        printf("  Model loaded: OK\n");
        printf("  GPUs detected: %d\n", g_gpu.ndevices);
        printf("  Config: %d layers, %d experts, %d hidden\n",
               g_model.cfg.n_layers, g_model.cfg.n_experts, g_model.cfg.hidden);
    } else {
        printf("Interactive mode - use --serve for API server\n");
    }

    hy3_model_free(&g_model);
    scheduler_free(&g_sched);
    prefetch_engine_free(&g_prefetch);
    gpu_manager_free(&g_gpu);

    return 0;
}
