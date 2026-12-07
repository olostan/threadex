#!/usr/bin/env python3
"""
TeleZip V4 Extreme-Throughput GPU Worker (Decoupled 3-Stage Pipeline)
Architecture:
  Stage 1: 16 Parallel Network Fetchers (Pure HTTP Keep-Alive streaming to RAM)
  Stage 2: 1 Dedicated Tokenizer Worker (Native Rust Rayon SIMD with zero context switching)
  Stage 3: Main GPU Pipeline (PyTorch CUDA FlashAttention + IVF/PQ48 on Tensor Cores)
  Stage 4: Async Result Uploader (HTTP POST)
"""

import os
import sys
import time
import queue
import socket
import struct
import threading
import ctypes
from typing import Optional, Tuple, Any

import numpy as np
import torch
from transformers import AutoModel

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    import urllib.request

RESULT_DTYPE = np.dtype([
    ('row_idx', np.uint32),
    ('centroid_id', np.uint32),
    ('pq48', np.uint8, (48,))
])

# -------------------------------------------------------------------------
# Native Rust Tokenizer C-ABI Bridge
# -------------------------------------------------------------------------
class FastTokenizerBridge:
    def __init__(self, so_path: str, tokenizer_json_path: str, max_seq_len: int = 96, pad_id: int = 1):
        self.max_seq_len = max_seq_len
        if not os.path.exists(so_path):
            raise FileNotFoundError(f"Shared library not found at: {so_path}")

        self.lib = ctypes.CDLL(so_path)
        self.lib.init_tokenizer.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32]
        self.lib.init_tokenizer.restype = ctypes.c_void_p

        self.lib.free_tokenizer.argtypes = [ctypes.c_void_p]
        self.lib.free_tokenizer.restype = None

        self.lib.tokenize_chunk_to_tensors.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_bool,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.tokenize_chunk_to_tensors.restype = ctypes.c_int32

        self.handle = self.lib.init_tokenizer(tokenizer_json_path.encode('utf-8'), max_seq_len, pad_id)
        if not self.handle:
            raise RuntimeError(f"Failed to initialize fast tokenizer from {tokenizer_json_path}")

    def __del__(self):
        if hasattr(self, 'handle') and self.handle and hasattr(self, 'lib'):
            self.lib.free_tokenizer(self.handle)
            self.handle = None

    def tokenize_chunk(self, raw_bytes: bytes, is_compressed: bool = True, max_batch_size: int = 10000):
        pin = torch.cuda.is_available()
        input_ids = torch.empty((max_batch_size, self.max_seq_len), dtype=torch.int64, pin_memory=pin)
        attention_mask = torch.empty((max_batch_size, self.max_seq_len), dtype=torch.int64, pin_memory=pin)

        num_messages = ctypes.c_size_t(0)
        chunk_id = ctypes.c_uint32(0)
        start_row = ctypes.c_uint32(0)

        data_arr = (ctypes.c_uint8 * len(raw_bytes)).from_buffer_copy(raw_bytes)

        ret = self.lib.tokenize_chunk_to_tensors(
            self.handle,
            data_arr,
            len(raw_bytes),
            is_compressed,
            ctypes.cast(input_ids.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            ctypes.cast(attention_mask.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            self.max_seq_len,
            max_batch_size,
            ctypes.byref(num_messages),
            ctypes.byref(chunk_id),
            ctypes.byref(start_row)
        )

        if ret != 0:
            raise RuntimeError(f"tokenize_chunk_to_tensors failed with error code: {ret}")

        n = num_messages.value
        return chunk_id.value, start_row.value, input_ids[:n], attention_mask[:n]


# -------------------------------------------------------------------------
# GPU Quantizer (IVF Centroids + Residual PQ48)
# -------------------------------------------------------------------------
class GPUQuantizer:
    def __init__(self, centroids: np.ndarray, pq_codebooks: np.ndarray, device: str = "cuda"):
        self.device = device
        self.dtype = torch.float16 if ("cuda" in device or "mps" in device) else torch.float32
        self.centroids = torch.from_numpy(centroids).to(device=device, dtype=self.dtype)
        self.pq_codebooks = torch.from_numpy(pq_codebooks).to(device=device, dtype=self.dtype)

        self.m_sub = self.pq_codebooks.shape[0]   # 48
        self.k_sub = self.pq_codebooks.shape[1]   # 256
        self.sub_dim = self.pq_codebooks.shape[2] # 8
        self.codebook_sq_norms = (self.pq_codebooks ** 2).sum(dim=2)

    @torch.inference_mode()
    def quantize_batch(self, dense_vectors: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = dense_vectors.shape[0]
        centroid_scores = torch.matmul(dense_vectors, self.centroids.T)
        centroid_ids = torch.argmax(centroid_scores, dim=1).to(torch.int64)

        selected_centroids = self.centroids[centroid_ids]
        residuals = dense_vectors - selected_centroids

        r_sub = residuals.view(B, self.m_sub, self.sub_dim).permute(1, 0, 2)
        r_dots = torch.bmm(r_sub, self.pq_codebooks.permute(0, 2, 1))
        r_sq_norms = (r_sub ** 2).sum(dim=2, keepdim=True)
        distances = r_sq_norms - (2.0 * r_dots) + self.codebook_sq_norms.unsqueeze(1)

        best_sub_codes = torch.argmin(distances, dim=2).to(torch.uint8)
        pq_codes = best_sub_codes.permute(1, 0).contiguous()

        return centroid_ids.to(torch.uint32), pq_codes


def get_proxy_url() -> Optional[str]:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        res = sock.connect_ex(('127.0.0.1', 1055))
        sock.close()
        if res == 0:
            return 'http://127.0.0.1:1055'
    except Exception:
        pass
    return None

def create_http_session(proxy_url: Optional[str] = None) -> Any:
    if not REQUESTS_AVAILABLE:
        return None
    session = requests.Session()
    if proxy_url:
        session.proxies = {'http': proxy_url, 'https': proxy_url}
    adapter = HTTPAdapter(
        pool_connections=32,
        pool_maxsize=64,
        max_retries=Retry(total=5, backoff_factor=0.2, status_forcelist=[500, 502, 503, 504])
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({
        "Connection": "keep-alive",
        "User-Agent": "TeleZipWorkerV4/4.0"
    })
    return session

def download_codebooks(server_url: str, output_dir: str = "/tmp/telezip_codebooks"):
    os.makedirs(output_dir, exist_ok=True)
    c_path = os.path.join(output_dir, "centroids_4096_f32.bin")
    pq_path = os.path.join(output_dir, "pq48_codebooks_f32.bin")

    if not (os.path.exists(c_path) and os.path.exists(pq_path)):
        url = f"{server_url}/download/codebooks"
        proxy_url = get_proxy_url()
        session = create_http_session(proxy_url)
        if session:
            resp = session.get(url, timeout=30)
            data = resp.content
        else:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()

        c_len = struct.unpack('<I', data[:4])[0]
        c_bytes = data[4 : 4 + c_len]
        pq_offset = 4 + c_len
        pq_len = struct.unpack('<I', data[pq_offset : pq_offset + 4])[0]
        pq_bytes = data[pq_offset + 4 : pq_offset + 4 + pq_len]

        with open(c_path, 'wb') as f: f.write(c_bytes)
        with open(pq_path, 'wb') as f: f.write(pq_bytes)

    centroids = np.fromfile(c_path, dtype=np.float32).reshape(4096, 384)
    pq_codebooks = np.fromfile(pq_path, dtype=np.float32).reshape(48, 256, 8)
    return centroids, pq_codebooks


# -------------------------------------------------------------------------
# Stage 1: Parallel Network Fetchers (Pure I/O)
# -------------------------------------------------------------------------
class PureNetworkFetcher(threading.Thread):
    def __init__(
        self,
        server_url: str,
        worker_id: str,
        download_queue: queue.Queue,
        stop_event: threading.Event,
        proxy_url: Optional[str] = None,
        fetcher_idx: int = 0
    ):
        super().__init__(daemon=True)
        self.server_url = server_url
        self.worker_id = worker_id
        self.download_queue = download_queue
        self.stop_event = stop_event
        self.proxy_url = proxy_url
        self.fetcher_idx = fetcher_idx
        self.session = create_http_session(proxy_url)

    def run(self):
        url = f"{self.server_url}/batch?worker={self.worker_id}_fetch{self.fetcher_idx}"
        while not self.stop_event.is_set():
            try:
                t0 = time.perf_counter()
                if self.session:
                    resp = self.session.get(url, headers={"Accept-Encoding": "zstd"}, timeout=20)
                    if resp.headers.get("X-Action") == "restart":
                        print("🔄 Received restart signal. Exiting for live reload...")
                        os._exit(0)
                    if resp.headers.get("X-Done") == "1":
                        print("🎉 Ingestion 100% complete! Worker shutting down...")
                        os._exit(0)
                    if resp.status_code == 204:
                        # Leased or waiting for remaining chunks, retry shortly
                        time.sleep(1.0)
                        continue
                    compressed_data = resp.content
                    encoding = resp.headers.get("Content-Encoding", "zstd")
                else:
                    req = urllib.request.Request(url, headers={"Accept-Encoding": "zstd"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        if resp.headers.get("X-Action") == "restart":
                            print("🔄 Received restart signal. Exiting for live reload...")
                            os._exit(0)
                        if resp.headers.get("X-Done") == "1":
                            print("🎉 Ingestion 100% complete! Worker shutting down...")
                            os._exit(0)
                        if resp.status == 204:
                            time.sleep(1.0)
                            continue
                        compressed_data = resp.read()
                        encoding = resp.headers.get("Content-Encoding", "zstd")

                t_fetch = time.perf_counter() - t0
                wire_kb = len(compressed_data) / 1024.0

                self.download_queue.put((compressed_data, wire_kb, encoding, t_fetch))
            except Exception as e:
                if not self.stop_event.is_set():
                    time.sleep(0.5)


# -------------------------------------------------------------------------
# Stage 2: Dedicated Native Rust Tokenizer Worker
# -------------------------------------------------------------------------
class DedicatedTokenizerWorker(threading.Thread):
    def __init__(
        self,
        bridge: FastTokenizerBridge,
        download_queue: queue.Queue,
        ready_queue: queue.Queue,
        stop_event: threading.Event
    ):
        super().__init__(daemon=True)
        self.bridge = bridge
        self.download_queue = download_queue
        self.ready_queue = ready_queue
        self.stop_event = stop_event

    def run(self):
        while not self.stop_event.is_set():
            try:
                item = self.download_queue.get(timeout=1.0)
                if item is None:
                    self.ready_queue.put(None)
                    break
                compressed_data, wire_kb, encoding, t_fetch = item

                t0_tok = time.perf_counter()
                chunk_id, start_row, input_ids, attention_mask = self.bridge.tokenize_chunk(
                    compressed_data,
                    is_compressed=True
                )
                t_tok = time.perf_counter() - t0_tok

                self.ready_queue.put((chunk_id, start_row, input_ids, attention_mask, t_fetch, t_tok, wire_kb, encoding))
            except queue.Empty:
                continue
            except Exception as e:
                if not self.stop_event.is_set():
                    print(f"⚠️ Tokenizer error: {e}")


# -------------------------------------------------------------------------
# Stage 4: Async Result Uploader
# -------------------------------------------------------------------------
class AsyncUploader(threading.Thread):
    def __init__(self, server_url: str, worker_id: str, upload_queue: queue.Queue, stop_event: threading.Event, proxy_url: Optional[str] = None):
        super().__init__(daemon=True)
        self.server_url = server_url
        self.worker_id = worker_id
        self.upload_queue = upload_queue
        self.stop_event = stop_event
        self.session = create_http_session(proxy_url)

    def run(self):
        url = f"{self.server_url}/submit"
        while not self.stop_event.is_set():
            try:
                item = self.upload_queue.get(timeout=1.0)
                if item is None:
                    break
                chunk_id, raw_bytes, stats_str = item
                headers = {
                    "Content-Type": "application/octet-stream",
                    "X-Worker-ID": self.worker_id,
                    "X-Chunk-ID": str(chunk_id),
                    "X-Stats": stats_str
                }
                if self.session:
                    self.session.post(url, data=raw_bytes, headers=headers, timeout=20)
                else:
                    req = urllib.request.Request(url, data=raw_bytes, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=20): pass
            except queue.Empty:
                continue
            except Exception as e:
                if not self.stop_event.is_set():
                    time.sleep(1)


# -------------------------------------------------------------------------
# Main GPU Pipeline Loop
# -------------------------------------------------------------------------
def worker_loop(
    server_url: str,
    worker_id: str,
    device: str = "cuda",
    batch_size: int = 2500,
    max_length: int = 96,
    so_path: str = "./libfast_tokenizer.so",
    model_name: str = "intfloat/multilingual-e5-small"
):
    print("=" * 70)
    print(f"🚀 TeleZip V4 Extreme-Throughput Worker [{worker_id}] Starting...")
    print(f"  Target Server:        {server_url}")
    print(f"  Compute Device:       {device} | Sub-batch: {batch_size}")
    print(f"  Rust Accelerator:     {so_path}")
    print("=" * 70)

    proxy_url = get_proxy_url()
    centroids, pq_codebooks = download_codebooks(server_url)
    quantizer = GPUQuantizer(centroids, pq_codebooks, device=device)

    if "cuda" in device and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"✓ GPU Hardware Detected: {gpu_name} ({gpu_mem:.1f} GB VRAM) | TF32 & SDPA enabled")

    print(f"⚡ Loading model '{model_name}' on {device} (SDPA Flash Attention)...")
    model_dtype = torch.float16 if ("cuda" in device or "mps" in device) else torch.float32
    try:
        model = AutoModel.from_pretrained(model_name, torch_dtype=model_dtype, attn_implementation="sdpa").to(device)
    except Exception:
        model = AutoModel.from_pretrained(model_name, torch_dtype=model_dtype).to(device)
    model.eval()

    # Ensure tokenizer.json is cached
    print(f"📥 Ensuring tokenizer.json is cached from '{model_name}'...")
    try:
        from huggingface_hub import hf_hub_download
        tok_json = hf_hub_download(repo_id=model_name, filename="tokenizer.json")
    except Exception as e:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(model_name)
        tok_cache = os.path.expanduser("~/.cache/huggingface/hub/models--intfloat--multilingual-e5-small/snapshots")
        subdirs = [os.path.join(tok_cache, d) for d in os.listdir(tok_cache) if os.path.isdir(os.path.join(tok_cache, d))]
        tok_json = os.path.join(subdirs[0], "tokenizer.json") if subdirs else "tokenizer.json"

    print(f"🦀 Loading native Rust tokenizer from {tok_json}...")
    bridge = FastTokenizerBridge(so_path, tok_json, max_seq_len=max_length)
    print("✓ Rust fast tokenizer initialized.")

    download_queue = queue.Queue(maxsize=64)
    ready_queue = queue.Queue(maxsize=32)
    upload_queue = queue.Queue(maxsize=32)
    stop_event = threading.Event()

    # 16 pure network fetchers stream raw bytes into RAM queue
    fetchers = []
    for f_idx in range(16):
        f = PureNetworkFetcher(server_url, worker_id, download_queue, stop_event, proxy_url=proxy_url, fetcher_idx=f_idx)
        f.start()
        fetchers.append(f)

    # 1 dedicated tokenizer worker calls Rust Rayon with ZERO context switching
    tok_worker = DedicatedTokenizerWorker(bridge, download_queue, ready_queue, stop_event)
    tok_worker.start()

    uploader = AsyncUploader(server_url, worker_id, upload_queue, stop_event, proxy_url=proxy_url)
    uploader.start()

    total_processed = 0
    t_start = time.perf_counter()

    while not stop_event.is_set():
        item = ready_queue.get()
        if item is None:
            break

        chunk_id, start_row, input_ids_all, attention_mask_all, t_fetch, t_tok, wire_kb, encoding = item
        chunk_size = len(input_ids_all)
        t_compute_start = time.perf_counter()
        t_pq_total = 0.0

        result_arr = np.empty(chunk_size, dtype=RESULT_DTYPE)
        result_arr['row_idx'] = np.arange(start_row, start_row + chunk_size, dtype=np.uint32)

        gpu_centroid_ids = torch.empty(chunk_size, dtype=torch.int64, device=device)
        gpu_pq_codes = torch.empty((chunk_size, 48), dtype=torch.uint8, device=device)

        # 1. DMA Transfer full chunk to GPU VRAM (< 1 ms over PCIe)
        gpu_ids = input_ids_all.to(device, non_blocking=True)
        gpu_mask = attention_mask_all.to(device, non_blocking=True)

        # 2. Ultra-fast GPU sorting and indexing at 1,008 GB/s VRAM bandwidth (< 0.2 ms)
        seq_lengths = gpu_mask.sum(dim=1)
        sorted_indices = torch.argsort(seq_lengths)
        gpu_ids_sorted = gpu_ids[sorted_indices]
        gpu_mask_sorted = gpu_mask[sorted_indices]

        # 3. Process in length-bucketed sub-batches (2,500 each)
        sub_batch_size = 2500
        t_gpu_start = time.perf_counter()

        for i in range(0, chunk_size, sub_batch_size):
            end_idx = min(i + sub_batch_size, chunk_size)
            orig_idx_slice = sorted_indices[i:end_idx]

            sub_mask = gpu_mask_sorted[i:end_idx]
            sub_ids = gpu_ids_sorted[i:end_idx]

            max_sub_len = int(sub_mask.sum(dim=1).max().item())
            max_sub_len = max(max_sub_len, 8)

            input_ids = sub_ids[:, :max_sub_len]
            attention_mask = sub_mask[:, :max_sub_len]

            with torch.inference_mode():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                mask = attention_mask.unsqueeze(-1)
                sum_embeddings = (outputs.last_hidden_state * mask).sum(dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = sum_embeddings / sum_mask
                dense_normed = torch.nn.functional.normalize(pooled, p=2, dim=1).to(quantizer.dtype)

                t_q0 = time.perf_counter()
                centroid_ids, pq_codes = quantizer.quantize_batch(dense_normed)
                t_pq_total += (time.perf_counter() - t_q0)

            gpu_centroid_ids[orig_idx_slice] = centroid_ids.to(torch.int64)
            gpu_pq_codes[orig_idx_slice] = pq_codes

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_gpu_total = time.perf_counter() - t_gpu_start

        # Single bulk DMA transfer back to host
        result_arr['centroid_id'] = gpu_centroid_ids.cpu().numpy().astype(np.uint32)
        result_arr['pq48'] = gpu_pq_codes.cpu().numpy()

        t_compute = time.perf_counter() - t_compute_start
        speed = chunk_size / t_compute if t_compute > 0 else 0
        total_processed += chunk_size
        fleet_speed = total_processed / (time.perf_counter() - t_start)

        stats_str = f"wire={wire_kb:.0f}KB({encoding})|fetch={t_fetch*1000:.0f}ms|rust_tok={t_tok*1000:.0f}ms|gpu={t_gpu_total*1000:.0f}ms|tot={t_compute*1000:.0f}ms|spd={speed:.0f}msg/s"

        print(
            f"⚡ Chunk #{chunk_id:05d} ({chunk_size:,} msgs) in {t_compute*1000:.0f}ms [{speed:,.0f} msg/s] | "
            f"wire={wire_kb:.0f}KB | RustTok={t_tok*1000:.0f}ms | GPU={t_gpu_total*1000:.0f}ms (PQ={t_pq_total*1000:.0f}ms) | Avg: {fleet_speed:,.0f} msg/s"
        )

        upload_queue.put((chunk_id, result_arr.tobytes(), stats_str))

    stop_event.set()
    upload_queue.put(None)
    tok_worker.join(timeout=5)
    uploader.join(timeout=10)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="TeleZip V4 GPU Worker")
    parser.add_argument("--server", type=str, default="http://127.0.0.1:8005", help="Master server URL")
    parser.add_argument("--worker-id", type=str, default=f"pod-{socket.gethostname()[:8]}", help="Worker identifier")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device")
    parser.add_argument("--batch-size", type=int, default=2500, help="GPU forward batch size")
    parser.add_argument("--max-length", type=int, default=96, help="Max sequence length")
    parser.add_argument("--so-path", type=str, default="./libfast_tokenizer.so", help="Path to libfast_tokenizer.so")
    args = parser.parse_args()

    worker_loop(
        server_url=args.server,
        worker_id=args.worker_id,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        so_path=args.so_path
    )
