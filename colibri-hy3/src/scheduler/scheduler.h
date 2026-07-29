#ifndef SCHEDULER_H
#define SCHEDULER_H

#include "core/hy3.h"
#include <stdatomic.h>

#define SCHED_MAX_BATCH 64
#define SCHED_PIPE_WORKERS 4
#define SCHED_URING_ENTRIES 512

typedef struct {
    int layer;
    int expert_ids[SCHED_MAX_BATCH];
    int n_experts;
    int pos_base;
    int gen_tag;
    atomic_int cursor;
    atomic_int ready[SCHED_MAX_BATCH];
} SchedBatch;

typedef struct {
    Hy3Model *model;
    SchedBatch batch;
    pthread_t workers[SCHED_PIPE_WORKERS];
    int n_workers;
    int running;
    int pipe_mode;
    int uring_mode;
    _Atomic int64_t bytes_loaded;
    _Atomic int64_t load_time_ns;
} Scheduler;

typedef struct {
    int (*predict)(Hy3Model *m, int layer, const int *current_experts, int n_current, int *next_experts, int max_next);
    int lookahead;
    int coop_depth;
    float accuracy;
    int64_t prefetched_bytes;
    int64_t wasted_bytes;
} PrefetchPredictor;

int scheduler_init(Scheduler *s, Hy3Model *m, int n_workers, int use_uring);
int scheduler_dispatch(Scheduler *s, int layer, const int *expert_ids, int n_experts, int pos_base);
int scheduler_wait(Scheduler *s, int slot_idx);
void scheduler_start(Scheduler *s);
void scheduler_stop(Scheduler *s);
void scheduler_free(Scheduler *s);

int scheduler_batch_union(Hy3Model *m, int layer, const int *token_experts, int n_tokens, int topk, int *unique_experts);

int prefetch_register_callback(PrefetchPredictor *p, int (*fn)(Hy3Model*,int,const int*,int,int*,int));
int prefetch_predict(PrefetchPredictor *p, Hy3Model *m, int layer, const int *current, int n, int *next, int max);
int prefetch_init(PrefetchPredictor *p, int lookahead);
void prefetch_free(PrefetchPredictor *p);

#endif
