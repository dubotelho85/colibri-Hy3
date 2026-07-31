#!/bin/bash
# Colibri-Hy3 Docker Entrypoint
set -e

MODEL_PATH="${MODEL_PATH:-/models/Hy3-Q2_K_XL-mtp.gguf}"
PORT="${PORT:-8080}"
SLOTS="${SLOTS:-4}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1}"
COLI_POLICY="${COLI_POLICY:-balanced}"

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export COLI_CUDA=1
export COLI_POLICY="$COLI_POLICY"

# Detect GPUs
echo ""
echo "============================================"
echo "  Colibri-Hy3 Multi-GPU"
echo "  RTX 5090 + RTX 4090"
echo "============================================"
echo ""

if command -v nvidia-smi &>/dev/null; then
    echo "[GPU] Available devices:"
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader
    echo ""
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "[ERROR] Model not found: $MODEL_PATH"
    echo ""
    echo "Mount the model file to /models/ or set MODEL_PATH env var."
    echo ""
    echo "Example:"
    echo "  docker run -v /path/to/models:/models ..."
    echo ""
    echo "Available files in /models/:"
    ls -lh /models/ 2>/dev/null || echo "  (empty)"
    exit 1
fi

MODEL_SIZE=$(stat -c%s "$MODEL_PATH" 2>/dev/null | numfmt --to=iec 2>/dev/null || echo "unknown")
echo "[MODEL] $MODEL_PATH ($MODEL_SIZE)"
echo ""

case "${1:-}" in
    --serve)
        shift
        echo "[API] Starting server on port $PORT with $SLOTS KV slots..."
        exec colibri-hy3 "$MODEL_PATH" --serve --port "$PORT" --slots "$SLOTS" "$@"
        ;;
    --benchmark)
        shift
        echo "[BENCH] Running benchmark..."
        exec colibri-hy3 "$MODEL_PATH" --benchmark "$@"
        ;;
    --doctor)
        shift
        echo "[DOCTOR] Running diagnostics..."
        exec colibri-hy3 "$MODEL_PATH" --doctor "$@"
        ;;
    --bash)
        shift
        exec /bin/bash "$@"
        ;;
    --build)
        echo "[BUILD] Rebuilding..."
        cd /workspace/colibri-hy3
        cmake -B build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCOLI_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES="89;90" \
            -DCOLI_TESTS=ON
        cmake --build build --parallel $(nproc)
        cp build/hy3 /usr/local/bin/colibri-hy3
        echo "[BUILD] Complete"
        exec "$0" "$@"
        ;;
    *)
        echo "Usage: docker run <image> [COMMAND]"
        echo ""
        echo "Commands:"
        echo "  --serve       Start API server (default)"
        echo "  --benchmark   Run benchmark"
        echo "  --doctor      Run diagnostics"
        echo "  --build       Rebuild from source"
        echo "  --bash        Open shell"
        echo ""
        echo "Environment variables:"
        echo "  MODEL_PATH     Path to model file (default: /models/Hy3-Q2_K_XL-mtp.gguf)"
        echo "  PORT           API server port (default: 8080)"
        echo "  SLOTS          Number of KV slots (default: 4)"
        echo "  CUDA_DEVICES   GPU device IDs (default: 0,1)"
        echo "  COLI_POLICY    Operating policy (default: balanced)"
        echo ""
        exec colibri-hy3 "$MODEL_PATH" --serve --port "$PORT" --slots "$SLOTS" "$@"
        ;;
esac
