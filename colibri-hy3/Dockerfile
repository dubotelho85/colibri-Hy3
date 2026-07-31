# Colibri-Hy3 Multi-GPU Docker Image
# Base: CUDA 12.8 with cuDNN for RTX 5090/4090 (sm_89)
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

LABEL description="Colibri-Hy3 Multi-GPU Inference Engine"
LABEL maintainer="Colibri-Hy3 Team"

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
ENV NCCL_IGNORE_DISABLED_P2P=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    python3 \
    python3-pip \
    python3-venv \
    libomp-dev \
    libpthread-stubs0-dev \
    pkg-config \
    numactl \
    hwloc \
    nvtop \
    && rm -rf /var/lib/apt/lists/*

# Install uv for Python package management
RUN pip3 install --break-system-packages uv

# Create workspace
WORKDIR /workspace/colibri-hy3

# Copy source code
COPY CMakeLists.txt Makefile ./
COPY src/ src/
COPY config/ config/
COPY tests/ tests/
COPY tools/ tools/
COPY scripts/*.sh scripts/

# Build: configure
RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCOLI_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="89;90" \
    -DCOLI_TESTS=ON

# Build: compile
RUN cmake --build build --parallel "$(nproc)" && \
    cp build/hy3 /usr/local/bin/colibri-hy3

# Create model and cache directories
RUN mkdir -p /models /cache /nvme

# Copy entrypoint
COPY scripts/docker-entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

# Expose API port
EXPOSE 8080

# Default: serve the model
# Invoke /bin/bash directly so the shebang/interpreter is never an issue
ENTRYPOINT ["/bin/bash", "/entrypoint.sh"]
CMD ["--serve"]
