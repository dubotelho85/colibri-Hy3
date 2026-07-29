#include "scheduler/scheduler.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *pipe_worker_func(void *arg) {
    Scheduler *s = (Scheduler*)arg;
    while (s->running) {
        int batch = 0;
        sched_yield();
    }
    return NULL;
}

int scheduler_init(Scheduler *s, Hy3Model *m, int n_workers, int use_uring) {
    memset(s, 0, sizeof(Scheduler));
    s->model = m;
    s->n_workers = n_workers;
    s->uring_mode = use_uring;
    s->pipe_mode = 1;
    s->running = 0;
    s->batch.gen_tag = 0;
    s->batch.cursor = 0;
    return 0;
}

void scheduler_start(Scheduler *s) {
    if (s->running) return;
    s->running = 1;
    for (int i = 0; i < s->n_workers; i++) {
        pthread_create(&s->workers[i], NULL, pipe_worker_func, s);
    }
    fprintf(stderr, "[SCHED] Started %d I/O workers\n", s->n_workers);
}

void scheduler_stop(Scheduler *s) {
    s->running = 0;
    for (int i = 0; i < s->n_workers; i++) {
        pthread_join(s->workers[i], NULL);
    }
}

void scheduler_free(Scheduler *s) {
    scheduler_stop(s);
    memset(s, 0, sizeof(Scheduler));
}

int scheduler_dispatch(Scheduler *s, int layer, const int *expert_ids, int n_experts, int pos_base) {
    s->batch.layer = layer;
    s->batch.n_experts = n_experts < SCHED_MAX_BATCH ? n_experts : SCHED_MAX_BATCH;
    s->batch.pos_base = pos_base;
    s->batch.gen_tag++;
    memcpy(s->batch.expert_ids, expert_ids, s->batch.n_experts * sizeof(int));
    atomic_store(&s->batch.cursor, 0);
    for (int i = 0; i < s->batch.n_experts; i++)
        atomic_store(&s->batch.ready[i], 0);
    return s->batch.n_experts;
}

int scheduler_wait(Scheduler *s, int slot_idx) {
    while (!atomic_load(&s->batch.ready[slot_idx]))
        sched_yield();
    return 0;
}

int scheduler_batch_union(Hy3Model *m, int layer, const int *token_experts, int n_tokens, int topk, int *unique_experts) {
    int nunique = 0;
    for (int i = 0; i < n_tokens * topk; i++) {
        int eid = token_experts[i];
        int found = 0;
        for (int j = 0; j < nunique; j++)
            if (unique_experts[j] == eid) { found = 1; break; }
        if (!found) unique_experts[nunique++] = eid;
    }
    return nunique;
}

int prefetch_register_callback(PrefetchPredictor *p, int (*fn)(Hy3Model*,int,const int*,int,int*,int)) {
    p->predict = fn;
    return 0;
}

int prefetch_predict(PrefetchPredictor *p, Hy3Model *m, int layer, const int *current, int n, int *next, int max) {
    if (p->predict) return p->predict(m, layer, current, n, next, max);
    return 0;
}

int prefetch_init(PrefetchPredictor *p, int lookahead) {
    memset(p, 0, sizeof(PrefetchPredictor));
    p->lookahead = lookahead;
    p->predict = NULL;
    return 0;
}

void prefetch_free(PrefetchPredictor *p) {
    memset(p, 0, sizeof(PrefetchPredictor));
}
