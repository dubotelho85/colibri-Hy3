#ifndef GPU_MANAGER_H
#define GPU_MANAGER_H

#ifdef __cplusplus
extern "C" {
#endif

#include "core/hy3.h"

#define GPU_MAX_DEVICES 8

typedef enum {
    GPU_DEVICE_5090,
    GPU_DEVICE_4090,
    GPU_DEVICE_UNKNOWN
} GPUDeviceType;

typedef struct {
    int device_id;
    GPUDeviceType type;
    char name[256];
    int64_t vram_total;
    int64_t vram_free;
    int64_t vram_used;
    int compute_cap_major;
    int compute_cap_minor;
    int n_sm;
    int supports_tc;
} GPUDeviceInfo;

typedef struct {
    GPUDeviceInfo devices[GPU_MAX_DEVICES];
    int ndevices;
    int primary;      
    int secondary;    
    int64_t dense_gb;     
    int64_t expert_gb;    
    int64_t kv_cache_gb;  
} GPUManager;

typedef struct {
    int device_id;
    int64_t vram_budget;
    int n_experts;
    int *expert_ids;
    int64_t used_bytes;
} GPUDevicePartition;

int gpu_manager_init(GPUManager *gm, int *device_ids, int ndev);
int gpu_manager_detect(GPUManager *gm);
int gpu_manager_partition(GPUManager *gm, Hy3Model *m);
int gpu_manager_assign_expert(GPUManager *gm, int layer, int eid, int64_t size_bytes);
int gpu_manager_upload_dense(GPUManager *gm, Hy3Model *m);
int gpu_manager_upload_expert(GPUManager *gm, Hy3Model *m, int layer, int eid);
void gpu_manager_stats(GPUManager *gm);
void gpu_manager_free(GPUManager *gm);

int gpu_attention_async(GPUManager *gm, Hy3Model *m, int layer, const float *x, float *out, int S);
int gpu_moe_async(GPUManager *gm, Hy3Model *m, int layer, const float *x, float *out, int S, const int *expert_ids, int n_experts);

#ifdef __cplusplus
}
#endif

#endif
