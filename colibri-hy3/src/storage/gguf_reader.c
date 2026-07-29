#include "storage/gguf_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

static int read_at(int fd, int64_t off, void *buf, int64_t size) {
    int64_t total = 0;
    while (total < size) {
        int64_t n = pread(fd, (char*)buf + total, size - total, off + total);
        if (n <= 0) return -1;
        total += n;
    }
    return 0;
}

static int read_value(int fd, int64_t *off, GGUFValueType type, void *out) {
    switch (type) {
    case GGUF_TYPE_UINT8:   return read_at(fd, (*off)++, out, 1);
    case GGUF_TYPE_INT8:    return read_at(fd, (*off)++, out, 1);
    case GGUF_TYPE_UINT16:  { int16_t v; if (read_at(fd, *off, &v, 2) < 0) return -1; *off += 2; *(uint16_t*)out = v; return 0; }
    case GGUF_TYPE_INT16:   { int16_t v; if (read_at(fd, *off, &v, 2) < 0) return -1; *off += 2; *(int16_t*)out = v; return 0; }
    case GGUF_TYPE_UINT32:  { uint32_t v; if (read_at(fd, *off, &v, 4) < 0) return -1; *off += 4; *(uint32_t*)out = v; return 0; }
    case GGUF_TYPE_INT32:   { int32_t v; if (read_at(fd, *off, &v, 4) < 0) return -1; *off += 4; *(int32_t*)out = v; return 0; }
    case GGUF_TYPE_FLOAT32: { float v; if (read_at(fd, *off, &v, 4) < 0) return -1; *off += 4; *(float*)out = v; return 0; }
    case GGUF_TYPE_BOOL:    { uint8_t v; if (read_at(fd, (*off)++, &v, 1) < 0) return -1; *(int*)out = v; return 0; }
    case GGUF_TYPE_UINT64:  { uint64_t v; if (read_at(fd, *off, &v, 8) < 0) return -1; *off += 8; *(uint64_t*)out = v; return 0; }
    case GGUF_TYPE_INT64:   { int64_t v; if (read_at(fd, *off, &v, 8) < 0) return -1; *off += 8; *(int64_t*)out = v; return 0; }
    case GGUF_TYPE_FLOAT64: { double v; if (read_at(fd, *off, &v, 8) < 0) return -1; *off += 8; *(double*)out = v; return 0; }
    case GGUF_TYPE_BF16:    { uint16_t v; if (read_at(fd, *off, &v, 2) < 0) return -1; *off += 2; *(uint16_t*)out = v; return 0; }
    default: return -1;
    }
}

static int read_string(int fd, int64_t *off, char **out) {
    uint64_t len;
    if (read_at(fd, *off, &len, 8) < 0) return -1; *off += 8;
    *out = malloc(len + 1);
    if (read_at(fd, *off, *out, len) < 0) return -1; *off += len;
    (*out)[len] = 0;
    return 0;
}

int gguf_open(GGUFReader *r, const char *path) {
    memset(r, 0, sizeof(GGUFReader));
    r->fd = open(path, O_RDONLY);
    if (r->fd < 0) { perror(path); return -1; }
    return 0;
}

int gguf_read_header(GGUFReader *r) {
    int64_t off = 0;
    read_at(r->fd, off, &r->magic, 4); off += 4;
    read_at(r->fd, off, &r->version, 4); off += 4;
    read_at(r->fd, off, &r->tensor_count, 8); off += 8;
    read_at(r->fd, off, &r->kv_count, 8); off += 8;

    r->kv = calloc(r->kv_count, sizeof(GGUFKeyValue));
    for (uint64_t i = 0; i < r->kv_count; i++) {
        read_string(r->fd, &off, &r->kv[i].key);
        read_at(r->fd, &off, &r->kv[i].type, 4); off += 4;
        switch (r->kv[i].type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
        case GGUF_TYPE_BF16:
            read_value(r->fd, &off, r->kv[i].type, &r->kv[i].value);
            break;
        case GGUF_TYPE_STRING:
            read_string(r->fd, &off, &r->kv[i].value.v_string);
            break;
        case GGUF_TYPE_ARRAY: {
            uint32_t item_type; int64_t n;
            read_at(r->fd, &off, &item_type, 4); off += 4;
            read_at(r->fd, &off, &n, 8); off += 8;
            r->kv[i].value.v_array.item_type = item_type;
            r->kv[i].value.v_array.n = n;
            int item_size = 4;
            r->kv[i].value.v_array.items = malloc(n * item_size);
            for (int j = 0; j < n; j++)
                read_value(r->fd, &off, item_type, (char*)r->kv[i].value.v_array.items + j * item_size);
            break;
        }
        default: break;
        }
    }
    r->tensor_data_offset = off;
    uint64_t ti_size = 0;
    for (uint64_t i = 0; i < r->tensor_count; i++) {
        uint64_t name_len;
        read_at(r->fd, &off, &name_len, 8); off += 8;
        off += name_len;
        uint32_t ndims;
        read_at(r->fd, &off, &ndims, 4); off += 4;
        off += ndims * 8;
        uint32_t dtype;
        read_at(r->fd, &off, &dtype, 4); off += 4;
        int64_t tensor_off;
        read_at(r->fd, &off, &tensor_off, 8); off += 8;
        ti_size = off;
    }
    r->tensor_data_offset = ti_size;
    return 0;
}

int gguf_find_kv(GGUFReader *r, const char *key, GGUFKeyValue *out) {
    for (uint64_t i = 0; i < r->kv_count; i++) {
        if (!strcmp(r->kv[i].key, key)) { *out = r->kv[i]; return 0; }
    }
    return -1;
}

int hy3_config_from_gguf(Hy3Config *cfg, GGUFReader *r) {
    GGUFKeyValue kv;
    memset(cfg, 0, sizeof(Hy3Config));

    if (gguf_find_kv(r, "hy3.context_length", &kv) == 0) cfg->n_layers = 80;
    if (gguf_find_kv(r, "hy3.embedding_length", &kv) == 0)
        cfg->hidden = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.block_count", &kv) == 0)
        cfg->n_layers = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.attention.head_count", &kv) == 0)
        cfg->n_heads = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.attention.head_count_kv", &kv) == 0)
        cfg->n_kv_heads = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.expert_count", &kv) == 0)
        cfg->n_experts = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.expert_used_count", &kv) == 0)
        cfg->topk = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.expert_feed_forward_length", &kv) == 0)
        cfg->moe_inter = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.feed_forward_length", &kv) == 0)
        cfg->dense_inter = kv.value.v_uint32;
    if (gguf_find_kv(r, "hy3.rope.freq_base", &kv) == 0)
        cfg->theta = kv.value.v_float32;
    if (gguf_find_kv(r, "hy3.attention.layer_norm_epsilon", &kv) == 0)
        cfg->eps = kv.value.v_float32;

    cfg->head_dim = cfg->hidden / cfg->n_heads;
    if (cfg->n_kv_heads == 0) cfg->n_kv_heads = cfg->n_heads;
    cfg->first_dense = 1;
    cfg->n_shared = 1;
    cfg->has_qk_norm = 1;
    cfg->has_mtp = 1;
    cfg->has_route_norm = 1;
    cfg->routed_scale = 2.826f;

    return 0;
}

int gguf_find_tensor(GGUFReader *r, const char *name, GGUFTensorInfo *out) {
    int64_t off = 0;
    read_at(r->fd, off, &r->magic, 4); off += 4;
    off += 16;
    uint64_t tensor_count;
    read_at(r->fd, off, &tensor_count, 8); off += 8;
    off += 8;
    for (uint64_t i = 0; i < tensor_count; i++) {
        char *tname = NULL;
        read_string(r->fd, &off, &tname);
        int match = !strcmp(tname, name);
        uint32_t ndims;
        read_at(r->fd, &off, &ndims, 4); off += 4;
        uint64_t dims[4] = {0};
        for (uint32_t d = 0; d < ndims; d++) {
            read_at(r->fd, &off, &dims[d], 8); off += 8;
        }
        uint32_t dtype;
        read_at(r->fd, &off, &dtype, 4); off += 4;
        int64_t tensor_off;
        read_at(r->fd, &off, &tensor_off, 8); off += 8;
        if (match) {
            strncpy(out->name, tname, 255);
            out->n_dims = ndims;
            out->dims = malloc(ndims * sizeof(uint64_t));
            memcpy(out->dims, dims, ndims * sizeof(uint64_t));
            out->type = dtype;
            out->offset = tensor_off;
            out->size = 1;
            for (uint32_t d = 0; d < ndims; d++) out->size *= dims[d];
            if (dtype == 0) out->size *= 2;
            else if (dtype == 1) out->size *= 2;
            else if (dtype == 2) out->size *= 4;
            free(tname);
            return 0;
        }
        free(tname);
    }
    return -1;
}

int gguf_read_tensor(GGUFReader *r, GGUFTensorInfo *ti, void *buf, int64_t size) {
    return read_at(r->fd, r->tensor_data_offset + ti->offset, buf, size < ti->size ? size : ti->size);
}

int gguf_read_tensor_3d(GGUFReader *r, GGUFTensorInfo *ti, int expert_idx, void *buf, int64_t size) {
    int64_t expert_size = ti->dims[1] * ti->dims[2];
    if (ti->type == 0) expert_size *= 2;
    else if (ti->type == 2) expert_size *= 4;
    int64_t expert_off = ti->offset + (int64_t)expert_idx * expert_size;
    return read_at(r->fd, r->tensor_data_offset + expert_off, buf, size < expert_size ? size : expert_size);
}

void gguf_close(GGUFReader *r) {
    if (r->fd >= 0) close(r->fd);
    if (r->kv) {
        for (uint64_t i = 0; i < r->kv_count; i++) {
            free(r->kv[i].key);
            if (r->kv[i].type == GGUF_TYPE_STRING) free(r->kv[i].value.v_string);
            if (r->kv[i].type == GGUF_TYPE_ARRAY) free(r->kv[i].value.v_array.items);
        }
        free(r->kv);
    }
}
