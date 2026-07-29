#!/bin/bash
# download-model.sh - Download Hy3-GGUF model in Docker/Linux
set -e

MODEL_REPO="${MODEL_REPO:-AngelSlim/Hy3-GGUF}"
MODEL_FILE="${MODEL_FILE:-Hy3-Q2_K_XL-mtp.gguf}"
MODEL_DIR="${MODEL_DIR:-/models}"
CACHE_DIR="${CACHE_DIR:-/cache}"

echo "============================================"
echo "  Download Hy3-GGUF Model"
echo "============================================"
echo ""
echo "Model : $MODEL_REPO / $MODEL_FILE"
echo "Size  : ~102 GB (Q2_K_XL)"
echo "Dest  : $MODEL_DIR/$MODEL_FILE"
echo ""

if ! command -v huggingface-cli &>/dev/null; then
    echo "Installing HuggingFace CLI..."
    pip3 install --break-system-packages -U huggingface_hub[cli]
fi

mkdir -p "$MODEL_DIR" "$CACHE_DIR"
export HF_HOME="$CACHE_DIR"
export HUGGINGFACE_HUB_CACHE="$CACHE_DIR/hub"

echo "Checking authentication..."
huggingface-cli whoami 2>/dev/null || {
    echo ""
    echo "Not authenticated. Please login:"
    echo "  huggingface-cli login"
    echo ""
    exit 1
}

# Check free space
AVAIL_GB=$(df -BG "$MODEL_DIR" | tail -1 | awk '{print $4}' | sed 's/G//')
echo "Available space: ${AVAIL_GB}G"
echo ""

START=$(date +%s)

huggingface-cli download \
    "$MODEL_REPO" \
    "$MODEL_FILE" \
    --local-dir "$MODEL_DIR" \
    --resume-download \
    --max-workers 16

ELAPSED=$(( $(date +%s) - START ))
SIZE=$(stat -c%s "$MODEL_DIR/$MODEL_FILE" 2>/dev/null | numfmt --to=iec)
SPEED=$(echo "scale=1; $SIZE / $ELAPSED" | bc 2>/dev/null || echo "?")

echo ""
echo "============================================"
echo "  Download complete!"
echo "============================================"
echo ""
echo "Size  : $SIZE"
echo "Time  : $((ELAPSED / 60)) min"
echo ""
echo "Model available at:"
echo "  $MODEL_DIR/$MODEL_FILE"
