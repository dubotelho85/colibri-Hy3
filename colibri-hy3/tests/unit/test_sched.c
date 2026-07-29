#include "scheduler/scheduler.h"
#include <stdio.h>
#include <assert.h>

int main() {
    printf("Scheduler Tests\n");
    printf("===============\n\n");

    Scheduler sched;
    Hy3Model model;
    memset(&model, 0, sizeof(Hy3Model));
    model.cfg.n_experts = 192;

    int ret = scheduler_init(&sched, &model, 4, 0);
    assert(ret == 0);
    printf("[PASS] scheduler_init\n");

    scheduler_start(&sched);
    printf("[PASS] scheduler_start\n");

    int experts[] = {5, 17, 42, 88, 3, 150, 77, 12};
    ret = scheduler_dispatch(&sched, 3, experts, 8, 0);
    assert(ret == 8);
    assert(sched.batch.layer == 3);
    assert(sched.batch.n_experts == 8);
    printf("[PASS] scheduler_dispatch\n");

    int unique[64];
    int nunique = scheduler_batch_union(&model, 3, experts, 4, 2, unique);
    assert(nunique == 8);
    printf("[PASS] scheduler_batch_union: %d unique experts\n", nunique);

    scheduler_stop(&sched);
    printf("[PASS] scheduler_stop\n");

    scheduler_free(&sched);
    printf("[PASS] scheduler_free\n");

    PrefetchPredictor pred;
    prefetch_init(&pred, 1);
    assert(pred.lookahead == 1);
    printf("[PASS] prefetch_init\n");

    prefetch_free(&pred);
    printf("[PASS] prefetch_free\n");

    printf("\nAll tests passed!\n");
    return 0;
}
