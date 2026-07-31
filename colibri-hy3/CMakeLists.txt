# Colibri-Hy3 - CMake Build System
cmake_minimum_required(VERSION 3.20)
project(colibri-hy3 VERSION 0.1.0 LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP QUIET)
find_package(CUDAToolkit QUIET)

option(COLI_CUDA "Enable CUDA backend" ON)
option(COLI_TESTS "Build tests" ON)

set(SOURCES
    src/core/hy3.c
    src/storage/gguf_reader.c
    src/scheduler/scheduler.c
    src/cache/expert_cache.c
    src/prefetch/prefetch.c
    src/pipeline/pipeline.c
    src/telemetry/telemetry.c
    src/api/api_server.c
)

set(CUDA_SOURCES
    src/cuda/cuda_kernels.cu
)

set(GPU_SOURCES
    src/gpu/gpu_manager.cpp
)

add_executable(hy3 ${SOURCES})
target_include_directories(hy3 PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(hy3 PRIVATE -O3 -ffast-math)
if(OpenMP_C_FOUND)
    target_link_libraries(hy3 PRIVATE OpenMP::OpenMP_C)
    target_compile_options(hy3 PRIVATE -fopenmp)
endif()

if(COLI_CUDA AND CUDAToolkit_FOUND)
    target_sources(hy3 PRIVATE ${CUDA_SOURCES} ${GPU_SOURCES})
    target_include_directories(hy3 PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(hy3 PRIVATE CUDA::cudart CUDA::cuda_driver)
    target_compile_definitions(hy3 PRIVATE COLI_CUDA)
    set_target_properties(hy3 PROPERTIES CUDA_ARCHITECTURES "89;90")
    message(STATUS "CUDA backend enabled")
else()
    message(STATUS "CUDA backend disabled (CPU-only mode)")
endif()

if(COLI_TESTS)
    enable_testing()
    add_test(NAME test_cache COMMAND tests/unit/test_cache)
    add_test(NAME test_gguf COMMAND tests/unit/test_gguf)
endif()

install(TARGETS hy3 RUNTIME DESTINATION bin)
