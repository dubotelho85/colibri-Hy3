#include "pipeline/pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *pipeline_worker_func(void *arg) {
    AsyncPipeline *p = (AsyncPipeline*)arg;
    while (p->running) {
        sched_yield();
    }
    return NULL;
}

int pipeline_init(AsyncPipeline *p, Hy3Model *m, Scheduler *s,
                  ExpertCache *c, PrefetchEngine *pe, GPUManager *g) {
    memset(p, 0, sizeof(AsyncPipeline));
    p->model = m;
    p->sched = s;
    p->cache = c;
    p->prefetch = pe;
    p->gpu = g;
    p->n_workers = 2;
    p->running = 0;
    return 0;
}

int pipeline_start(AsyncPipeline *p, int n_workers) {
    if (p->running) return 0;
    p->running = 1;
    p->n_workers = n_workers;
    p->workers = calloc(n_workers, sizeof(pthread_t));
    for (int i = 0; i < n_workers; i++)
        pthread_create(&p->workers[i], NULL, pipeline_worker_func, p);
    return 0;
}

void pipeline_stop(AsyncPipeline *p) {
    p->running = 0;
    if (p->workers) {
        for (int i = 0; i < p->n_workers; i++)
            pthread_join(p->workers[i], NULL);
        free(p->workers);
        p->workers = NULL;
    }
}

void pipeline_free(AsyncPipeline *p) {
    pipeline_stop(p);
    memset(p, 0, sizeof(AsyncPipeline));
}

int pipeline_process_layer(AsyncPipeline *p, int layer, const int *expert_ids,
                            int n_experts, int S) {
    return scheduler_dispatch(p->sched, layer, expert_ids, n_experts, 0);
}
