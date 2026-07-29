#ifndef EXPERT_CACHE_H
#define EXPERT_CACHE_H

#include "core/hy3.h"

typedef enum { CACHE_PIN, CACHE_LRU, CACHE_COLD } ExpertCacheLevel;

typedef enum { POLICY_LRU, POLICY_LFU, POLICY_ADAPTIVE } CachePolicy;

typedef struct {
    int layer;
    int expert_id;
    ExpertSlot *slot;
    ExpertCacheLevel level;
    uint32_t access_count;
    uint32_t last_access;
    uint64_t freq_score;
    int device_id;
} CacheEntry;

typedef struct {
    CacheEntry *entries;
    int capacity;
    int count;
    CachePolicy policy;
    uint32_t clock;
    uint64_t hits;
    uint64_t misses;
    uint64_t pin_hits;
    uint64_t lru_hits;
    int n_pins;
} ExpertCache;

typedef struct {
    ExpertCache *layer_caches;
    int n_layers;
    int64_t vram_budget;
    int64_t ram_budget;
    int64_t vram_used;
    int64_t ram_used;
} CacheManager;

int cache_init(ExpertCache *c, int capacity, CachePolicy policy);
int cache_get(ExpertCache *c, int layer, int expert_id, ExpertSlot **out);
int cache_put(ExpertCache *c, int layer, int expert_id, ExpertSlot *slot, ExpertCacheLevel level);
int cache_pin(ExpertCache *c, int layer, int expert_id);
int cache_unpin(ExpertCache *c, int layer, int expert_id);
void cache_evict(ExpertCache *c, int n_slots);
void cache_clear(ExpertCache *c);
void cache_free(ExpertCache *c);

int cache_manager_init(CacheManager *cm, int n_layers, int per_layer_cap, CachePolicy policy);
int cache_manager_get(CacheManager *cm, int layer, int expert_id, ExpertSlot **out);
int cache_manager_put(CacheManager *cm, int layer, int expert_id, ExpertSlot *slot);
int cache_manager_pin(CacheManager *cm, int layer, int expert_id);
int cache_manager_evict(CacheManager *cm, int64_t target_bytes);
void cache_manager_stats(CacheManager *cm, uint64_t *hits, uint64_t *misses, uint64_t *pin_hits);

int64_t expert_size_bytes(Hy3Model *m, int layer, int eid);
int expert_compare_score(const void *a, const void *b);

#endif
