# Colibri-Hy3 v2 - Prebuilt Runtime Image
# No compilation happens here: the hy3 binary is already built and shipped
# inside this image. CUDA 11.8 runtime matches the binary's libcudart.so.11.
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

LABEL description="Colibri-Hy3 Multi-GPU Inference Engine (prebuilt)"
LABEL maintainer="Colibri-Hy3 Team"

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
ENV NCCL_IGNORE_DISABLED_P2P=1

# Minimal runtime dependencies (no build toolchain needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    coreutils \
    curl \
    libgomp1 \
    numactl \
    hwloc \
    nvtop \
    && rm -rf /var/lib/apt/lists/*

# Create model and cache directories
RUN mkdir -p /models /cache /nvme

# Install prebuilt binary
COPY bin/hy3 /usr/local/bin/colibri-hy3
RUN chmod +x /usr/local/bin/colibri-hy3

# Copy entrypoint
COPY entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

# Expose API port
EXPOSE 8080

# Default: serve the model
# Invoke /bin/bash directly so the shebang/interpreter is never an issue
ENTRYPOINT ["/bin/bash", "/entrypoint.sh"]
CMD ["--serve"]
