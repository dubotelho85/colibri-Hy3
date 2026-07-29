# Colibri-Hy3 Multi-GPU Build System
# Targets: native (Linux), cross (MinGW Windows)

.PHONY: all clean hy3 cuda tests install

CC ?= gcc
CXX ?= g++
NVCC ?= nvcc
AR ?= ar

CFLAGS ?= -O3 -march=native -mtune=native -ffast-math -fopenmp -pthread
CFLAGS += -Wall -Wextra -Wno-unused-parameter -std=c11
CFLAGS += -I./src

LDFLAGS ?= -lm -lpthread -lstdc++ -fopenmp

SRC_DIR := src
BUILD_DIR := build

CORE_SRCS := $(SRC_DIR)/core/hy3.c
STORAGE_SRCS := $(SRC_DIR)/storage/gguf_reader.c
SCHED_SRCS := $(SRC_DIR)/scheduler/scheduler.c
CACHE_SRCS := $(SRC_DIR)/cache/expert_cache.c
PREFETCH_SRCS := $(SRC_DIR)/prefetch/prefetch.c
PIPELINE_SRCS := $(SRC_DIR)/pipeline/pipeline.c
TELEMETRY_SRCS := $(SRC_DIR)/telemetry/telemetry.c
API_SRCS := $(SRC_DIR)/api/api_server.c

COMMON_SRCS := $(CORE_SRCS) $(STORAGE_SRCS) $(SCHED_SRCS) $(CACHE_SRCS) \
	$(PREFETCH_SRCS) $(PIPELINE_SRCS) $(TELEMETRY_SRCS) $(API_SRCS)
COMMON_OBJS := $(COMMON_SRCS:$(SRC_DIR)/%.c=$(BUILD_DIR)/%.o)

GPU_SRCS := $(SRC_DIR)/gpu/gpu_manager.c
GPU_OBJS := $(GPU_SRCS:$(SRC_DIR)/%.c=$(BUILD_DIR)/%.o)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/gpu/%.o: $(SRC_DIR)/gpu/%.c
	@mkdir -p $(BUILD_DIR)/gpu
	$(CC) $(CFLAGS) -c $< -o $@

hy3: $(COMMON_OBJS) $(GPU_OBJS)
	$(CC) $(COMMON_OBJS) $(GPU_OBJS) $(LDFLAGS) -o $(BUILD_DIR)/hy3
	@echo "Build complete: $(BUILD_DIR)/hy3"

hy3-cuda: CFLAGS += -DCOLI_CUDA
hy3-cuda: $(COMMON_OBJS) $(GPU_OBJS) $(CUDA_OBJS)
	$(CC) $(COMMON_OBJS) $(GPU_OBJS) $(CUDA_OBJS) $(LDFLAGS) -lcuda -lcudart -o $(BUILD_DIR)/hy3_cuda
	@echo "Build complete (CUDA): $(BUILD_DIR)/hy3_cuda"

tests: $(COMMON_OBJS)
	$(CC) tests/unit/test_cache.c $(CACHE_SRCS) $(CFLAGS) $(LDFLAGS) -o $(BUILD_DIR)/test_cache
	$(CC) tests/unit/test_gguf.c $(STORAGE_SRCS) $(CFLAGS) $(LDFLAGS) -o $(BUILD_DIR)/test_gguf
	$(CC) tests/unit/test_sched.c $(SCHED_SRCS) $(CFLAGS) $(LDFLAGS) -o $(BUILD_DIR)/test_sched
	@echo "Tests built in $(BUILD_DIR)/"

install:
	@mkdir -p $(DESTDIR)/usr/local/bin
	cp $(BUILD_DIR)/hy3 $(DESTDIR)/usr/local/bin/colibri-hy3

clean:
	rm -rf $(BUILD_DIR)/*.o $(BUILD_DIR)/hy3 $(BUILD_DIR)/hy3_cuda
	find $(BUILD_DIR) -name '*.o' -delete
	@echo "Clean complete"

# Cross-compile for Windows (MinGW)
hy3.exe: CC=x86_64-w64-mingw32-gcc
hy3.exe: CFLAGS += -D_WIN32 -D_GNU_SOURCE
hy3.exe: LDFLAGS += -lws2_32
hy3.exe: $(COMMON_SRCS)
	$(CC) $(COMMON_SRCS) $(CFLAGS) $(LDFLAGS) -o $(BUILD_DIR)/hy3.exe
	@echo "Windows build: $(BUILD_DIR)/hy3.exe"

# CUDA DLL for Windows
coli_cuda.dll: $(CUDA_SRCS)
	$(NVCC) -O3 -arch=sm_89 --shared -o $(BUILD_DIR)/coli_cuda.dll $(CUDA_SRCS)
	@echo "CUDA DLL: $(BUILD_DIR)/coli_cuda.dll"
