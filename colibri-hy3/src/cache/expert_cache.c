#include "cache/expert_cache.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int cache_init(ExpertCache *c, int capacity, CachePolicy policy) {
    memset(c, 0, sizeof(ExpertCache));
    c->capacity = capacity;
    c->policy = policy;
    c->entries = calloc(capacity, sizeof(CacheEntry));
    c->count = 0;
    c->clock = 0;
    c->hits = 0;
    c->misses = 0;
    for (int i = 0; i < capacity; i++) c->entries[i].expert_id = -1;
    return 0;
}

int cache_get(ExpertCache *c, int layer, int expert_id, ExpertSlot **out) {
    *out = NULL;
    for (int i = 0; i < c->count; i++) {
        if (c->entries[i].layer == layer && c->entries[i].expert_id == expert_id) {
            c->entries[i].access_count++;
            c->entries[i].last_access = c->clock++;
            *out = c->entries[i].slot;
            if (c->entries[i].level == CACHE_PIN) c->pin_hits++;
            else c->lru_hits++;
            c->hits++;
            return 1;
        }
    }
    c->misses++;
    return 0;
}

int cache_put(ExpertCache *c, int layer, int expert_id, ExpertSlot *slot, ExpertCacheLevel level) {
    if (c->count < c->capacity) {
        int idx = c->count++;
        c->entries[idx].layer = layer;
        c->entries[idx].expert_id = expert_id;
        c->entries[idx].slot = slot;
        c->entries[idx].level = level;
        c->entries[idx].access_count = 1;
        c->entries[idx].last_access = c->clock++;
        c->entries[idx].freq_score = 1;
        c->entries[idx].device_id = slot ? slot->device_id : -1;
        return 0;
    }

    int victim = -1;
    uint64_t min_score = UINT64_MAX;
    for (int i = 0; i < c->capacity; i++) {
        if (c->entries[i].level == CACHE_PIN) continue;
        CacheEntry *e = &c->entries[i];
        uint64_t score;
        if (c->policy == POLICY_LRU) {
            score = c->clock - e->last_access;
        } else if (c->policy == POLICY_LFU) {
            score = e->access_count;
        } else {
            score = e->freq_score | ((uint64_t)(c->clock - e->last_access) << 32);
        }
        if (score < min_score) { min_score = score; victim = i; }
    }

    if (victim < 0) return -1;
    c->entries[victim].layer = layer;
    c->entries[victim].expert_id = expert_id;
    c->entries[victim].slot = slot;
    c->entries[victim].level = level;
    c->entries[victim].access_count = 1;
    c->entries[victim].last_access = c->clock++;
    c->entries[victim].freq_score = 1;
    return 0;
}

int cache_pin(ExpertCache *c, int layer, int expert_id) {
    for (int i = 0; i < c->count; i++) {
        if (c->entries[i].layer == layer && c->entries[i].expert_id == expert_id) {
            c->entries[i].level = CACHE_PIN;
            c->n_pins++;
            return 0;
        }
    }
    return -1;
}

int cache_unpin(ExpertCache *c, int layer, int expert_id) {
    for (int i = 0; i < c->count; i++) {
        if (c->entries[i].layer == layer && c->entries[i].expert_id == expert_id) {
            c->entries[i].level = CACHE_LRU;
            c->n_pins--;
            return 0;
        }
    }
    return -1;
}

void cache_evict(ExpertCache *c, int n_slots) {
    int evicted = 0;
    while (evicted < n_slots) {
        int victim = -1;
        uint64_t min_score = UINT64_MAX;
        for (int i = 0; i < c->count; i++) {
            if (c->entries[i].level == CACHE_PIN) continue;
            uint64_t score = c->clock - c->entries[i].last_access;
            if (score < min_score) { min_score = score; victim = i; }
        }
        if (victim < 0) break;
        c->entries[victim].expert_id = -1;
        c->entries[victim].slot = NULL;
        evicted++;
    }
    c->count -= evicted;
}

void cache_clear(ExpertCache *c) {
    for (int i = 0; i < c->count; i++) {
        c->entries[i].expert_id = -1;
        c->entries[i].slot = NULL;
    }
    c->count = 0;
}

void cache_free(ExpertCache *c) {
    free(c->entries);
    memset(c, 0, sizeof(ExpertCache));
}

int cache_manager_init(CacheManager *cm, int n_layers, int per_layer_cap, CachePolicy policy) {
    memset(cm, 0, sizeof(CacheManager));
    cm->n_layers = n_layers;
    cm->layer_caches = calloc(n_layers, sizeof(ExpertCache));
    for (int l = 0; l < n_layers; l++)
        cache_init(&cm->layer_caches[l], per_layer_cap, policy);
    return 0;
}

int cache_manager_get(CacheManager *cm, int layer, int expert_id, ExpertSlot **out) {
    if (layer < 0 || layer >= cm->n_layers) return 0;
    return cache_get(&cm->layer_caches[layer], layer, expert_id, out);
}

int cache_manager_put(CacheManager *cm, int layer, int expert_id, ExpertSlot *slot) {
    if (layer < 0 || layer >= cm->n_layers) return -1;
    return cache_put(&cm->layer_caches[layer], layer, expert_id, slot, CACHE_LRU);
}

int cache_manager_pin(CacheManager *cm, int layer, int expert_id) {
    if (layer < 0 || layer >= cm->n_layers) return -1;
    return cache_pin(&cm->layer_caches[layer], layer, expert_id);
}

void cache_manager_stats(CacheManager *cm, uint64_t *hits, uint64_t *misses, uint64_t *pin_hits) {
    *hits = *misses = *pin_hits = 0;
    for (int l = 0; l < cm->n_layers; l++) {
        *hits += cm->layer_caches[l].hits;
        *misses += cm->layer_caches[l].misses;
        *pin_hits += cm->layer_caches[l].pin_hits;
    }
}

int expert_compare_score(const void *a, const void *b) {
    int ea = *(const int*)a, eb = *(const int*)b;
    return ea - eb;
}
