#!/usr/bin/env bash
# ==============================================================================
# 🚀 TeleZip V4: Autonomous RunPod Extreme-Throughput Worker Launcher
# ==============================================================================
# Usage:
#   curl -s http://100.82.176.81:8005/v4/run-runpod.sh | bash
# ==============================================================================

set -e

SERVER_URL="${SERVER:-http://127.0.0.1:8005}"
BATCH_SIZE="${BATCH_SIZE:-2048}"

export NO_PROXY="pypi.org,files.pythonhosted.org,huggingface.co,hf.co,github.com,127.0.0.1,localhost"
export no_proxy="pypi.org,files.pythonhosted.org,huggingface.co,hf.co,github.com,127.0.0.1,localhost"

echo "=================================================================="
echo " ⚡ TeleZip V4: Autonomous RunPod GPU Worker (Rust-Accelerated)"
echo " Target Server:    $SERVER_URL"
echo " Batch Size:       $BATCH_SIZE"
echo "=================================================================="

# 1. Detect GPUs
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ Error: nvidia-smi not found. Ensure this pod has an Nvidia GPU attached."
    exit 1
fi

GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "✓ Detected $GPU_COUNT Nvidia GPU(s):"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 2. Test Network Reachability through Tailscale userspace proxy
PROXY_ARG=""
if curl -s -m 1 http://127.0.0.1:1055 >/dev/null 2>&1 || (exec 3<>/dev/tcp/127.0.0.1/1055) 2>/dev/null; then
    PROXY_ARG="--proxy http://127.0.0.1:1055"
fi

echo -e "\n[1/4] Testing connectivity to $SERVER_URL..."
if ! curl -s $PROXY_ARG -m 5 "$SERVER_URL/config" > /dev/null; then
    echo "⚠️ Cannot reach $SERVER_URL. Verifying Tailscale..."
    exit 1
fi
echo "✓ Connected to TeleZip master server."

# 3. Download Native Rust Shared Library
echo -e "\n[2/4] Downloading pre-compiled native Rust accelerator (libfast_tokenizer.so)..."
curl -s $PROXY_ARG -f "$SERVER_URL/v4/libfast_tokenizer.so" -o libfast_tokenizer.so
chmod +x libfast_tokenizer.so
echo "✓ Downloaded libfast_tokenizer.so ($(wc -c < libfast_tokenizer.so) bytes)."

# 4. Download V4 Worker Script
echo -e "\n[3/4] Downloading V4 worker script from $SERVER_URL/v4/worker..."
curl -s $PROXY_ARG -f "$SERVER_URL/v4/worker" -o worker_v4.py
echo "✓ Downloaded worker_v4.py."

# 5. Install Dependencies
echo -e "\n[4/4] Checking Python dependencies..."
pip install -q --no-cache-dir "transformers<4.48" zstandard requests || true

# 6. Launch Worker with Auto-Reload Loop
echo -e "\n=================================================================="
echo " 🚀 Spawning V4 Hybrid Worker (Rust + PyTorch CUDA)..."
echo "=================================================================="

trap 'echo -e "\nStopping worker..."; pkill -f worker_v4.py || true; exit 0' SIGINT SIGTERM

while true; do
    echo -e "\n[Sync] Checking for updated worker_v4.py from $SERVER_URL/v4/worker..."
    curl -s $PROXY_ARG -f "$SERVER_URL/v4/worker" -o worker_v4.py || true

    echo "⚡ Launching worker process (Batch: $BATCH_SIZE, Device: cuda)..."
    python3 -u worker_v4.py \
        --server "$SERVER_URL" \
        --batch-size "$BATCH_SIZE" \
        --so-path "./libfast_tokenizer.so" \
        --device cuda || true

    echo "Worker process exited. Restarting in 3 seconds..."
    sleep 3
done
