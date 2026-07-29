#!/bin/bash
# Colibri-Hy3 Doctor - System Diagnostics
echo "============================================"
echo "  Colibri-Hy3 Doctor"
echo "============================================"

echo ""
echo "[CPU]"
grep "model name" /proc/cpuinfo | head -1
echo "  Cores: $(nproc)"
echo "  RAM:   $(free -h | grep Mem | awk '{print $2}')"

echo ""
echo "[GPU]"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader 2>/dev/null
else
    echo "  NVIDIA drivers not found"
fi

echo ""
echo "[CUDA]"
if command -v nvcc &>/dev/null; then
    nvcc --version | grep release
else
    echo "  CUDA Toolkit not found"
fi

echo ""
echo "[Storage]"
for d in /workspace/colibri-hy3/models /workspace/nvme; do
    if [ -d "$d" ]; then
        SIZE=$(du -sh "$d" 2>/dev/null | cut -f1)
        echo "  $d: $SIZE"
    fi
done

echo ""
echo "[Model]"
MODEL_PATH="${1:-/workspace/colibri-hy3/models/Hy3-Q2_K_XL-mtp.gguf}"
if [ -f "$MODEL_PATH" ]; then
    SIZE=$(stat -c%s "$MODEL_PATH" 2>/dev/null | numfmt --to=iec)
    echo "  $MODEL_PATH: $SIZE"
else
    echo "  Model not found at $MODEL_PATH"
fi

echo ""
echo "[Build]"
if [ -f "build/hy3" ]; then
    ls -lh build/hy3
else
    echo "  Binary not built"
fi

echo ""
echo "[Python]"
python3 --version 2>/dev/null || echo "  Python not found"

echo ""
echo "============================================"
