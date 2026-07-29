#include "cache/expert_cache.h"
#include <stdio.h>
#include <assert.h>

int main() {
    ExpertCache cache;
    int ret;

    ret = cache_init(&cache, 16, POLICY_ADAPTIVE);
    assert(ret == 0);
    printf("[PASS] cache_init\n");

    ExpertSlot slots[4];
    for (int i = 0; i < 4; i++) {
        memset(&slots[i], 0, sizeof(ExpertSlot));
        slots[i].eid = i;
        slots[i].slab = malloc(1024);
        slots[i].slab_cap = 1024;
    }

    for (int i = 0; i < 4; i++) {
        ret = cache_put(&cache, 0, i, &slots[i], CACHE_LRU);
        assert(ret == 0);
    }
    printf("[PASS] cache_put 4 experts\n");

    ExpertSlot *out = NULL;
    ret = cache_get(&cache, 0, 2, &out);
    assert(ret == 1);
    assert(out == &slots[2]);
    printf("[PASS] cache_get found expert 2\n");

    ret = cache_get(&cache, 0, 99, &out);
    assert(ret == 0);
    printf("[PASS] cache_get missing expert 99\n");

    ret = cache_pin(&cache, 0, 0);
    assert(ret == 0);
    printf("[PASS] cache_pin expert 0\n");

    assert(cache.hits == 1);
    assert(cache.misses == 1);
    printf("[PASS] cache stats: hits=%llu misses=%llu\n",
           (unsigned long long)cache.hits, (unsigned long long)cache.misses);

    cache_clear(&cache);
    printf("[PASS] cache_clear\n");

    cache_free(&cache);
    printf("[PASS] cache_free\n");

    printf("\nAll tests passed!\n");
    return 0;
}
