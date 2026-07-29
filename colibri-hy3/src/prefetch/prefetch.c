#include "prefetch/prefetch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int prefetch_engine_init(PrefetchEngine *pe, PredictMethod method, int lookahead) {
    memset(pe, 0, sizeof(PrefetchEngine));
    pe->method = method;
    pe->lookahead_layers = lookahead;
    pe->min_score = 0.1f;
    pe->max_candidates = 16;
    pe->use_couple = 0;
    pe->use_pilot_real = 1;
    pe->predictions = 0;
    pe->correct = 0;
    pe->prefetched = 0;
    pe->wasted = 0;
    return 0;
}

void prefetch_engine_free(PrefetchEngine *pe) {
    memset(pe, 0, sizeof(PrefetchEngine));
}

int prefetch_predict_history(PrefetchEngine *pe, Hy3Model *m, int layer,
                              const int *current, int n, int *next, int max) {
    int count = 0;
    for (int i = 0; i < n && count < max; i++) {
        int eid = current[i];
        uint32_t heat = m->eheat ? m->eheat[layer][eid] : 0;
        if (heat > 2) next[count++] = eid;
    }
    pe->predictions++;
    return count;
}

int prefetch_predict_frequency(PrefetchEngine *pe, Hy3Model *m, int layer,
                                const int *current, int n, int *next, int max) {
    int count = 0;
    int *experts_by_heat = malloc(m->cfg.n_experts * sizeof(int));
    int n_heat = 0;

    for (int e = 0; e < m->cfg.n_experts; e++) {
        if (m->eheat && m->eheat[layer][e] > 0) {
            experts_by_heat[n_heat++] = e;
        }
    }

    for (int i = 0; i < n_heat && count < max; i++) {
        int found = 0;
        for (int j = 0; j < n; j++) if (current[j] == experts_by_heat[i]) { found = 1; break; }
        if (!found) next[count++] = experts_by_heat[i];
    }

    free(experts_by_heat);
    return count;
}

int prefetch_predict_couple(PrefetchEngine *pe, Hy3Model *m, int layer,
                             const int *current, int n, int *next, int max) {
    return prefetch_predict_history(pe, m, layer, current, n, next, max);
}

float prefetch_accuracy(PrefetchEngine *pe) {
    if (pe->predictions == 0) return 0;
    return (float)pe->correct / pe->predictions;
}

void prefetch_stats(PrefetchEngine *pe) {
    fprintf(stderr, "[PREFETCH] Predictions: %lld | Correct: %lld | Acc: %.1f%% | "
            "Prefetched: %lld | Wasted: %lld\n",
            (long long)pe->predictions, (long long)pe->correct,
            prefetch_accuracy(pe) * 100,
            (long long)pe->prefetched, (long long)pe->wasted);
}

int prefetch_ring_init(PrefetchRing *ring) {
    memset(ring, 0, sizeof(PrefetchRing));
    pthread_mutex_init(&ring->lock, NULL);
    ring->count = 0;
    ring->running = 0;
    return 0;
}

void prefetch_ring_push(PrefetchRing *ring, int layer, int expert_id, float score) {
    pthread_mutex_lock(&ring->lock);
    if (ring->count < PILOT_MAX_CANDIDATES) {
        ring->queue[ring->count].layer = layer;
        ring->queue[ring->count].expert_id = expert_id;
        ring->queue[ring->count].score = score;
        ring->queue[ring->count].priority = (int)(score * 100);
        ring->count++;
    }
    pthread_mutex_unlock(&ring->lock);
}

int prefetch_ring_pop(PrefetchRing *ring, PrefetchCandidate *out) {
    pthread_mutex_lock(&ring->lock);
    if (ring->count == 0) { pthread_mutex_unlock(&ring->lock); return 0; }
    *out = ring->queue[0];
    memmove(ring->queue, ring->queue + 1, (ring->count - 1) * sizeof(PrefetchCandidate));
    ring->count--;
    pthread_mutex_unlock(&ring->lock);
    return 1;
}

void prefetch_ring_start(PrefetchRing *ring, Hy3Model *m, PrefetchEngine *pe) {
    ring->running = 1;
}

void prefetch_ring_stop(PrefetchRing *ring) {
    ring->running = 0;
}
