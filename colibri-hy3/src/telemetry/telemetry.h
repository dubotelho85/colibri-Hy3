#ifndef TELEMETRY_H
#define TELEMETRY_H

#include "core/hy3.h"

typedef struct {
    double tokens_per_sec;
    double latency_ms;
    double cache_hit_rate;
    int64_t bytes_read_ssd;
    double ram_used_gb;
    double vram_used_gb;
    int experts_loaded;
    int cache_hits;
    int cache_misses;
    int pin_hits;
    uint64_t total_tokens;
    double total_time_s;
} MetricsSnapshot;

typedef struct {
    void (*emit_log)(int level, const char *file, int line, const char *fmt, ...);
    void (*emit_metric)(const char *name, double value);
    void (*snapshot)(MetricsSnapshot *snap);
} Telemetry;

void telemetry_init(Telemetry *t, Hy3Model *m);
void telemetry_log(Telemetry *t, int level, const char *file, int line, const char *fmt, ...);
void telemetry_metric(Telemetry *t, const char *name, double value);
void telemetry_snapshot(Telemetry *t, MetricsSnapshot *snap);
void telemetry_report(FILE *out, MetricsSnapshot *snap);

#define TLOG_INFO 0
#define TLOG_WARN 1
#define TLOG_ERROR 2
#define TLOG_DEBUG 3

#define tlog(t, level, ...) telemetry_log(t, level, __FILE__, __LINE__, __VA_ARGS__)

#endif
