#ifndef PREFETCH_H
#define PREFETCH_H

#include "core/hy3.h"
#include "scheduler/scheduler.h"

#define PILOT_MAX_CANDIDATES 32

typedef struct {
    int layer;
    int expert_id;
    float score;
    int priority;
} PrefetchCandidate;

typedef struct {
    PrefetchCandidate queue[PILOT_MAX_CANDIDATES];
    int count;
    pthread_mutex_t lock;
    pthread_t worker;
    int running;
} PrefetchRing;

typedef enum {
    PREDICT_HISTORY,    
    PREDICT_FREQUENCY,  
    PREDICT_PROBABILITY,
    PREDICT_COUPLE      
} PredictMethod;

typedef struct {
    PredictMethod method;
    int lookahead_layers;
    float min_score;
    int max_candidates;
    int use_couple;
    int use_pilot_real;
    int64_t predictions;
    int64_t correct;
    int64_t prefetched;
    int64_t wasted;
} PrefetchEngine;

int prefetch_engine_init(PrefetchEngine *pe, PredictMethod method, int lookahead);
void prefetch_engine_free(PrefetchEngine *pe);

int prefetch_ring_init(PrefetchRing *ring);
void prefetch_ring_push(PrefetchRing *ring, int layer, int expert_id, float score);
int prefetch_ring_pop(PrefetchRing *ring, PrefetchCandidate *out);
void prefetch_ring_start(PrefetchRing *ring, Hy3Model *m, PrefetchEngine *pe);
void prefetch_ring_stop(PrefetchRing *ring);

int prefetch_predict_history(PrefetchEngine *pe, Hy3Model *m, int layer, const int *current, int n, int *next, int max);
int prefetch_predict_frequency(PrefetchEngine *pe, Hy3Model *m, int layer, const int *current, int n, int *next, int max);
int prefetch_predict_couple(PrefetchEngine *pe, Hy3Model *m, int layer, const int *current, int n, int *next, int max);

float prefetch_accuracy(PrefetchEngine *pe);
void prefetch_stats(PrefetchEngine *pe);

#endif
