#include "telemetry/telemetry.h"
#include <stdio.h>
#include <string.h>
#include <stdarg.h>

void telemetry_init(Telemetry *t, Hy3Model *m) {
    memset(t, 0, sizeof(Telemetry));
    (void)m;
}

void telemetry_log(Telemetry *t, int level, const char *file, int line, const char *fmt, ...) {
    (void)t;
    const char *labels[] = {"INFO", "WARN", "ERROR", "DEBUG"};
    if (level > TLOG_DEBUG) level = TLOG_DEBUG;
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "[%s] [%s:%d] ", labels[level], file, line);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
}

void telemetry_metric(Telemetry *t, const char *name, double value) {
    (void)t;
    fprintf(stdout, "METRIC %s %.4f\n", name, value);
}

void telemetry_snapshot(Telemetry *t, MetricsSnapshot *snap) {
    (void)t;
    memset(snap, 0, sizeof(MetricsSnapshot));
}

void telemetry_report(FILE *out, MetricsSnapshot *snap) {
    fprintf(out, "--- Metrics ---\n");
    fprintf(out, "Tokens/s:    %.2f\n", snap->tokens_per_sec);
    fprintf(out, "Latency:     %.2f ms\n", snap->latency_ms);
    fprintf(out, "Cache hit:   %.1f%%\n", snap->cache_hit_rate * 100);
    fprintf(out, "SSD read:    %lld bytes\n", (long long)snap->bytes_read_ssd);
    fprintf(out, "RAM used:    %.1f GB\n", snap->ram_used_gb);
    fprintf(out, "VRAM used:   %.1f GB\n", snap->vram_used_gb);
    fprintf(out, "Experts:     %d loaded\n", snap->experts_loaded);
}
