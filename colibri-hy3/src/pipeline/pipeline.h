#ifndef PIPELINE_H
#define PIPELINE_H

#include "core/hy3.h"
#include "scheduler/scheduler.h"
#include "cache/expert_cache.h"
#include "prefetch/prefetch.h"
#include "gpu/gpu_manager.h"

typedef enum {
    PIPELINE_SSD,
    PIPELINE_RAM,
    PIPELINE_CUDA_UPLOAD,
    PIPELINE_GPU,
    PIPELINE_INFERENCE
} PipelineStage;

typedef struct {
    PipelineStage stage;
    int layer;
    int expert_id;
    ExpertSlot *slot;
    void *data;
    int64_t size;
    double start_time;
    double end_time;
} PipelineJob;

typedef struct {
    Scheduler *sched;
    ExpertCache *cache;
    PrefetchEngine *prefetch;
    GPUManager *gpu;
    Hy3Model *model;
    pthread_t *workers;
    int n_workers;
    int running;
    int64_t bytes_throughput;
    double total_time;
} AsyncPipeline;

int pipeline_init(AsyncPipeline *p, Hy3Model *m, Scheduler *s, ExpertCache *c, PrefetchEngine *pe, GPUManager *g);
int pipeline_process_layer(AsyncPipeline *p, int layer, const int *expert_ids, int n_experts, int S);
int pipeline_start(AsyncPipeline *p, int n_workers);
void pipeline_stop(AsyncPipeline *p);
void pipeline_free(AsyncPipeline *p);

#endif
