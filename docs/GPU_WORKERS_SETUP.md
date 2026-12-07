# Distributed GPU Workers Setup Guide (RunPod, Linux, Windows, macOS)

Threadex scales embedding & PQ48 quantization horizontally across any mix of cloud and local GPUs.

---

## Architecture Overview

1. **Master Server** (`threadex/pipeline/master_server.py`) leases chunks (e.g., 10k–50k messages), compresses raw text with **Zstd level 3** (~4x compression), and writes returned 56-byte quantized records (`row_idx` + `centroid_id` + `pq48`) directly into `records_96.bin`.
2. **GPU Workers** (`threadex/pipeline/gpu_worker.py`) fetch chunks over HTTP keep-alive, tokenize in parallel using the native Rust C-ABI library (`libfast_tokenizer.so`), run FP16 Transformer inference + Residual PQ48 quantization on GPU, and POST binary results back asynchronously.

---

## 1. Master Server Setup (Storage Host)

On the machine holding `records_96.bin` and your raw dataset:

1. *(Optional, for Linux/RunPod V4 workers)* Compile the Rust C-ABI tokenizer:
   ```bash
   cd rust/rust_tokenizer
   cargo build --release
   # Produces: rust/rust_tokenizer/target/release/libfast_tokenizer.so
   ```
2. Start the Master Server:
   ```bash
   python -m threadex.pipeline.master_server \
       --host 0.0.0.0 \
       --port 8005 \
       --records ./index_data/records_96.bin \
       --csv ./data/messages.csv \
       --centroids ./index_data/centroids_4096_f32.bin \
       --pq ./index_data/pq48_codebooks_f32.bin \
       --checkpoint ./index_data/progress_checkpoint.json \
       --chunk-size 50000
   ```
3. Monitor progress anytime:
   ```bash
   curl http://127.0.0.1:8005/status
   ```

---

## 2. RunPod Cloud GPU Fleet (Zero-Touch)

You can rent 1–8+ RTX 4090 / A6000 pods and connect them privately over Tailscale.

1. Configure credentials once:
   ```bash
   python threadex/pipeline/runpod_manager.py config \
       --api-key YOUR_RUNPOD_API_KEY \
       --tailscale-key YOUR_TAILSCALE_AUTHKEY
   ```
2. Launch a fleet (replace `<TAILSCALE_IP>` with your master server's Tailscale IP):
   ```bash
   python threadex/pipeline/runpod_manager.py launch \
       --gpu 4090 \
       --count 4 \
       --cloud-type ALL \
       --server http://<TAILSCALE_IP>:8005
   ```
3. Manage & terminate pods when finished:
   ```bash
   python threadex/pipeline/runpod_manager.py list
   python threadex/pipeline/runpod_manager.py stop-all
   ```

**Manual pod bootstrap** (if you launch a pod manually in the RunPod UI):
```bash
SERVER="http://<MASTER_IP>:8005" BATCH_SIZE=2500 bash threadex/pipeline/runpod_worker_start.sh
```

---

## 3. Linux Worker (NVIDIA CUDA)

1. Install dependencies & build the Rust tokenizer:
   ```bash
   pip install torch transformers zstandard requests numpy
   cd rust/rust_tokenizer && cargo build --release && cd ../..
   ```
2. Start the worker:
   ```bash
   python -m threadex.pipeline.gpu_worker \
       --server http://<MASTER_IP>:8005 \
       --device cuda \
       --batch-size 2500 \
       --so-path ./rust/rust_tokenizer/target/release/libfast_tokenizer.so
   ```
   - **RTX 4090 (24GB):** `--batch-size 2500` (~12,500 msg/s)
   - **RTX 3080 (12GB):** `--batch-size 1024` (~6,000–8,000 msg/s)
   - **GTX 1650 (4GB):** `--batch-size 512` (~1,200–1,700 msg/s)
   - **GTX 1050 (4GB):** `--batch-size 256` (~400–550 msg/s)

---

## 4. Windows Worker (NVIDIA CUDA)

1. Install Python 3.10+, CUDA-enabled PyTorch, and Rust (`rustup-init.exe`).
2. Build the Rust tokenizer DLL (`fast_tokenizer.dll`):
   ```powershell
   cd rust\rust_tokenizer
   cargo build --release
   ```
3. Run the worker from PowerShell:
   ```powershell
   python -m threadex.pipeline.gpu_worker `
       --server http://<MASTER_IP>:8005 `
       --device cuda `
       --batch-size 1024 `
       --so-path .\rust\rust_tokenizer\target\release\fast_tokenizer.dll
   ```

---

## 5. macOS Worker (Apple Silicon MPS)

Apple Silicon Macs (M1/M2/M3/M4) accelerate PyTorch via Metal Performance Shaders (`--device mps`).

1. Build the Rust tokenizer shared library (`libfast_tokenizer.dylib`):
   ```bash
   cd rust/rust_tokenizer
   cargo build --release
   cd ../..
   ```
2. Launch the worker (in `fish` or `zsh`):
   ```fish
   python3 -m threadex.pipeline.gpu_worker \
       --server http://<MASTER_IP>:8005 \
       --device mps \
       --batch-size 512 \
       --so-path ./rust/rust_tokenizer/target/release/libfast_tokenizer.dylib
   ```

> **Note for smaller/local jobs on Windows & macOS:** If you don't want to compile the Rust tokenizer, use `threadex ingest --batch-size 256` directly against a local provider (`jsonl`, `sqlite`, or `csv_offset`), which uses HuggingFace's built-in Python/Rust `AutoTokenizer` with zero manual compilation.
