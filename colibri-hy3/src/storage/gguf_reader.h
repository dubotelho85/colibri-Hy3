#ifndef GGUF_READER_H
#define GGUF_READER_H

#include "core/hy3.h"

#define GGUF_MAGIC 0x46554747
#define GGUF_VERSION 3

typedef enum {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12,
    GGUF_TYPE_BF16 = 13,
    GGUF_TYPE_COUNT
} GGUFValueType;

typedef struct {
    char *key;
    GGUFValueType type;
    union {
        uint8_t v_uint8;
        int8_t v_int8;
        uint16_t v_uint16;
        int16_t v_int16;
        uint32_t v_uint32;
        int32_t v_int32;
        float v_float32;
        int v_bool;
        char *v_string;
        struct { void *items; int n; GGUFValueType item_type; } v_array;
        uint64_t v_uint64;
        int64_t v_int64;
        double v_float64;
        uint16_t v_bf16;
    } value;
} GGUFKeyValue;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    GGUFKeyValue *kv;
    int fd;
    int64_t tensor_data_offset;
} GGUFReader;

typedef struct {
    char name[256];
    uint32_t n_dims;
    uint64_t *dims;
    GGUFValueType type;
    int64_t offset;
    int64_t size;
} GGUFTensorInfo;

int gguf_open(GGUFReader *r, const char *path);
int gguf_read_header(GGUFReader *r);
int gguf_find_kv(GGUFReader *r, const char *key, GGUFKeyValue *out);
int gguf_find_tensor(GGUFReader *r, const char *name, GGUFTensorInfo *out);
int gguf_read_tensor(GGUFReader *r, GGUFTensorInfo *ti, void *buf, int64_t size);
int gguf_read_tensor_3d(GGUFReader *r, GGUFTensorInfo *ti, int expert_idx, void *buf, int64_t size);
void gguf_close(GGUFReader *r);

int hy3_config_from_gguf(Hy3Config *cfg, GGUFReader *r);

#endif
