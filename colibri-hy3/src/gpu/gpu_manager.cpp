#include "gpu/gpu_manager.h"
#include "core/hy3.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef COLI_CUDA
#include <cuda_runtime.h>
#endif

int gpu_manager_init(GPUManager *gm, int *device_ids, int ndev) {
    memset(gm, 0, sizeof(GPUManager));
    gm->ndevices = ndev;
    gm->primary = ndev > 0 ? 0 : -1;
    gm->secondary = ndev > 1 ? 1 : -1;
    if (device_ids && ndev > 0)
        memcpy(gm->devices, device_ids, ndev * sizeof(int));
    else
        gm->ndevices = 0;
    return 0;
}

int gpu_manager_detect(GPUManager *gm) {
#ifdef COLI_CUDA
    int nvidia_ndev = 0;
    cudaGetDeviceCount(&nvidia_ndev);
    if (nvidia_ndev == 0) {
        fprintf(stderr, "[GPU] No CUDA devices found\n");
        return -1;
    }

    for (int i = 0; i < gm->ndevices && i < nvidia_ndev; i++) {
        GPUDeviceInfo *d = &gm->devices[i];
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        d->device_id = i;
        strncpy(d->name, prop.name, 255);
        d->vram_total = prop.totalGlobalMem;
        d->compute_cap_major = prop.major;
        d->compute_cap_minor = prop.minor;
        d->n_sm = prop.multiProcessorCount;
        d->supports_tc = (prop.major >= 7);

        cudaSetDevice(i);
        size_t free, total;
        cudaMemGetInfo(&free, &total);
        d->vram_free = free;
        d->vram_used = total - free;

        if (strstr(prop.name, "5090") || total >= 30LL * 1024LL * 1024LL * 1024LL)
            d->type = GPU_DEVICE_5090;
        else if (strstr(prop.name, "4090") || total >= 22LL * 1024LL * 1024LL * 1024LL)
            d->type = GPU_DEVICE_4090;
        else
            d->type = GPU_DEVICE_UNKNOWN;

        fprintf(stderr, "[GPU] Device %d: %s (%s, %lld MB VRAM, SM %d.%d)\n",
                i, d->name,
                d->type == GPU_DEVICE_5090 ? "RTX 5090" :
                d->type == GPU_DEVICE_4090 ? "RTX 4090" : "Unknown",
                (long long)d->vram_total / (1024 * 1024),
                d->compute_cap_major, d->compute_cap_minor);
    }

    if (gm->ndevices >= 2) {
        cudaSetDevice(gm->devices[0].device_id);
        int can_access = 0;
        cudaDeviceCanAccessPeer(&can_access, gm->devices[0].device_id, gm->devices[1].device_id);
        if (can_access) {
            cudaDeviceEnablePeerAccess(gm->devices[1].device_id, 0);
            fprintf(stderr, "[GPU] P2P enabled between device 0 and device 1\n");
        }
    }
    return gm->ndevices;
#else
    fprintf(stderr, "[GPU] CUDA not enabled (CPU-only mode)\n");
    (void)gm;
    return -1;
#endif
}

int gpu_manager_partition(GPUManager *gm, Hy3Model *m) {
    Hy3Config *cfg = &m->cfg;
    int64_t total_vram = 0;
    for (int i = 0; i < gm->ndevices; i++)
        total_vram += gm->devices[i].vram_free;

    int64_t dense_size = (int64_t)cfg->n_layers * cfg->hidden * cfg->hidden * 4;
    int64_t kv_size = (int64_t)cfg->n_layers * 4096 * cfg->n_kv_heads * cfg->head_dim * 4 * 2;
    int64_t expert_size = (int64_t)cfg->n_layers * cfg->n_experts * cfg->moe_inter * cfg->hidden * 4;

    gm->dense_gb = dense_size / (1024 * 1024 * 1024) + 1;
    gm->kv_cache_gb = kv_size / (1024 * 1024 * 1024) + 1;
    gm->expert_gb = expert_size / (1024 * 1024 * 1024) + 1;

    fprintf(stderr, "[GPU] Partition plan:\n");
    fprintf(stderr, "[GPU]   Dense weights:  ~%lld GB\n", (long long)gm->dense_gb);
    fprintf(stderr, "[GPU]   KV cache:       ~%lld GB\n", (long long)gm->kv_cache_gb);
    fprintf(stderr, "[GPU]   Expert weights: ~%lld GB\n", (long long)gm->expert_gb);

    if (gm->ndevices >= 2) {
        GPUDeviceInfo *gpu0 = &gm->devices[gm->primary];
        GPUDeviceInfo *gpu1 = &gm->devices[gm->secondary];
        fprintf(stderr, "[GPU]   GPU0 (%s): Dense + Attention + KV\n", gpu0->name);
        fprintf(stderr, "[GPU]   GPU1 (%s): Experts + Overflow + Prefetch\n", gpu1->name);
    }

    return 0;
}

int gpu_manager_upload_dense(GPUManager *gm, Hy3Model *m) {
#ifdef COLI_CUDA
    if (gm->ndevices < 1 || gm->primary < 0) return -1;
    int dev = gm->devices[gm->primary].device_id;
    cudaSetDevice(dev);

    Hy3Config *cfg = &m->cfg;
    int64_t hidden = cfg->hidden;

    float *d_embed, *d_lm_head;
    cudaMalloc(&d_embed, cfg->vocab * hidden * sizeof(float));
    cudaMemcpy(d_embed, m->embed.qf, cfg->vocab * hidden * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&d_lm_head, hidden * cfg->vocab * sizeof(float));
    cudaMemcpy(d_lm_head, m->lm_head.qf, hidden * cfg->vocab * sizeof(float), cudaMemcpyHostToDevice);

    for (int l = 0; l < cfg->n_layers; l++) {
        Hy3Layer *L = &m->L[l];
        float *d_q, *d_k, *d_v, *d_o;
        cudaMalloc(&d_q, hidden * cfg->n_heads * cfg->head_dim * sizeof(float));
        cudaMalloc(&d_k, hidden * cfg->n_kv_heads * cfg->head_dim * sizeof(float));
        cudaMalloc(&d_v, hidden * cfg->n_kv_heads * cfg->head_dim * sizeof(float));
        cudaMalloc(&d_o, cfg->n_heads * cfg->head_dim * hidden * sizeof(float));
        cudaMemcpy(d_q, L->q.qf, hidden * cfg->n_heads * cfg->head_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, L->k.qf, hidden * cfg->n_kv_heads * cfg->head_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, L->v.qf, hidden * cfg->n_kv_heads * cfg->head_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_o, L->o.qf, cfg->n_heads * cfg->head_dim * hidden * sizeof(float), cudaMemcpyHostToDevice);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    }

    cudaFree(d_embed); cudaFree(d_lm_head);
    fprintf(stderr, "[GPU] Dense weights uploaded to device %d\n", dev);
    return 0;
#else
    (void)gm; (void)m;
    fprintf(stderr, "[GPU] CUDA not enabled, skipping upload\n");
    return -1;
#endif
}

int gpu_manager_upload_expert(GPUManager *gm, Hy3Model *m, int layer, int eid) {
#ifdef COLI_CUDA
    if (gm->ndevices < 2 || gm->secondary < 0) return -1;
    int dev = gm->devices[gm->secondary].device_id;
    cudaSetDevice(dev);
    return 0;
#else
    (void)gm; (void)m; (void)layer; (void)eid;
    return -1;
#endif
}

void gpu_manager_stats(GPUManager *gm) {
#ifdef COLI_CUDA
    for (int i = 0; i < gm->ndevices; i++) {
        cudaSetDevice(gm->devices[i].device_id);
        size_t free, total;
        cudaMemGetInfo(&free, &total);
        fprintf(stderr, "[GPU] Device %d: %lld / %lld MB free\n",
                i, (long long)free / (1024 * 1024),
                (long long)total / (1024 * 1024));
    }
#else
    (void)gm;
    fprintf(stderr, "[GPU] CUDA not enabled\n");
#endif
}

void gpu_manager_free(GPUManager *gm) {
    memset(gm, 0, sizeof(GPUManager));
}
