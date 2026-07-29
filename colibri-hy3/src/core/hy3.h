#ifndef COLIBRI_HY3_H
#define COLIBRI_HY3_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/mman.h>

#define HY3_MAX_LAYERS 128
#define HY3_MAX_EXPERTS 256
#define HY3_MAX_SHARDS 512
#define HY3_MAX_DEVICES 8
#define HY3_WS_SLOTS 64
#define HY3_MAX_KV_SLOTS 16
#define HY3_MAX_VOCAB 256000

typedef enum { FMT_F32=0, FMT_I8=1, FMT_I4=2, FMT_I2=3, FMT_I4_GRP=4, FMT_I3_G64=5, FMT_E8=6 } QuantFmt;

typedef struct {
    int64_t off, nbytes;
    int fd, dtype, numel;
} TensorInfo;

typedef struct {
    int fmt; float *qf; int8_t *q8; uint8_t *q4; float *s;
    int O, I, gs;
    int cuda_eligible, cuda_failed, cuda_device;
    void *cuda_tensor;
} QTensor;

typedef struct {
    int n_layers, hidden, n_heads, n_kv_heads, head_dim;
    int n_experts, topk, n_shared, first_dense;
    int moe_inter, dense_inter, vocab;
    float eps, theta;
    int has_qk_norm, has_mtp, has_route_norm;
    float routed_scale;
    int stop_ids[16], n_stop;
} Hy3Config;

typedef struct {
    QTensor q, k, v, o;
    float *q_norm, *k_norm;
    float *in_ln, *post_ln;
    int sparse;
    float *router, *router_bias;
    QTensor sh_gate, sh_up, sh_down;
    QTensor gate_proj, up_proj, down_proj;
} Hy3Layer;

typedef struct {
    int eid; QTensor g, u, d;
    uint8_t *slab; float *fslab;
    int64_t slab_cap, fslab_cap;
    uint64_t used;
    int device_id;
} ExpertSlot;

typedef struct {
    float **L, **R, **K;
    int *kv_start, max_t;
} KVState;

typedef struct {
    int token, pos;
} DecodeRow;

typedef struct {
    Hy3Config cfg;
    QTensor embed, lm_head;
    float *final_norm, *emb_norm;
    Hy3Layer *L;
    float **Lc, **Rc, **Kc;
    int max_t, *kv_start;
    KVState *kv;
    ExpertSlot **ecache; int *ecn; int ecap;
    ExpertSlot ws[HY3_WS_SLOTS];
    ExpertSlot **pin; int *npin;
    uint32_t **eusage, **eheat, **elast;
    uint32_t eaccess_clock;
    int has_mtp; Hy3Layer mtpL;
    QTensor eh_proj;
    float *enorm, *hnorm, *mtp_norm;
    int64_t hit_pin, hit_ecache, hits, miss, ereq;
    double t_ewait, t_emm, t_route, t_attn;
} Hy3Model;

typedef struct {
    int fd, dfd;
    char *path;
    int64_t size;
    uint8_t *header;
    int64_t header_size;
} ShardFile;

typedef struct {
    ShardFile files[HY3_MAX_SHARDS];
    int nfiles;
} ShardReader;

int hy3_model_init(Hy3Model *m, const char *model_path, int ebits, int dbits);
int hy3_model_load_gguf(Hy3Model *m, const char *path);
void hy3_model_free(Hy3Model *m);
int hy3_step(Hy3Model *m, const int *tokens, int n_tokens, float *logits);
int hy3_decode(Hy3Model *m, int token, int pos, float *logits);
void hy3_attention_gqa(Hy3Model *m, int layer, const float *x, float *out, int S, int pos_base);
void hy3_moe(Hy3Model *m, int layer, const float *x, float *out, int S);
void hy3_router(Hy3Model *m, int layer, const float *x, float *scores, int S);
int hy3_expert_load(Hy3Model *m, int layer, int eid, ExpertSlot *slot);
int hy3_expert_load_async(Hy3Model *m, int layer, int eid, ExpertSlot *slot);
void hy3_expert_free(ExpertSlot *slot);
int hy3_quantize_tensor(QTensor *t, const float *src, int O, int I, int fmt);
void hy3_matmul_qt(float *y, const float *x, QTensor *w, int S);

int hy3_server_start(Hy3Model *m, int port, int n_slots);
int hy3_server_stop(void);

int hy3_gpu_init(Hy3Model *m, int *devices, int ndev);
int hy3_gpu_upload_dense(Hy3Model *m);
int hy3_gpu_upload_expert(Hy3Model *m, int layer, int eid, int device);
void hy3_gpu_distribute(Hy3Model *m);
void hy3_gpu_stats(void);

#endif
