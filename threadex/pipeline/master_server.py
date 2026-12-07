#!/usr/bin/env python3
"""TeleZip V3 Ingestion Master Server.

Coordinates distributed GPU workers (e.g. RunPod instances) for high-throughput
parallel re-embedding and in-place Residual PQ48 index population.

Features:
- Dynamic Chunk Leasing (50,000 records per chunk) with auto-timeout reclamation.
- Direct zero-copy mmap in-place writes to `records_96.bin`.
- Checkpointing: resumes automatically without re-processing completed chunks.
- Live Telemetry Dashboard and HTTP API for monitoring GPU fleet throughput.
"""

import os
import sys
import time
import mmap
import json
import gzip
import struct
import argparse
import threading
import collections
from typing import Dict, List, Optional, Tuple
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

try:
    import zstandard as zstd
    ZSTD_AVAILABLE = True
except ImportError:
    ZSTD_AVAILABLE = False

RECORD_SIZE = 96
RECORD_STRUCT = struct.Struct('<QqQI i 48s Q I I')
RESULT_STRUCT = struct.Struct('<I I 48s')  # row_idx (uint32), centroid_id (uint32), pq48 (48 bytes) = 56 bytes


class IngestionState:
    def __init__(
        self,
        records_path: str,
        csv_path: str,
        centroids_path: str,
        pq_path: str,
        checkpoint_path: str,
        chunk_size: int = 50_000
    ):
        self.records_path = records_path
        self.csv_path = csv_path
        self.centroids_path = centroids_path
        self.pq_path = pq_path
        self.checkpoint_path = checkpoint_path
        self.chunk_size = chunk_size

        self.f_rec = open(records_path, 'r+b')
        self.rec_mmap = mmap.mmap(self.f_rec.fileno(), 0)
        self.total_records = len(self.rec_mmap) // RECORD_SIZE
        self.total_chunks = (self.total_records + chunk_size - 1) // chunk_size

        self.f_csv = open(csv_path, 'rb')
        self.csv_lock = threading.Lock()

        self.lock = threading.Lock()
        self.completed_chunks = set()
        self.leased_chunks: Dict[int, float] = {}  # chunk_id -> lease_timestamp
        self.active_workers: Dict[str, Dict] = {}   # worker_id -> info
        self.total_processed_messages = 0
        self.start_time = time.perf_counter()

        self.prefetch_cache: Dict[Tuple[int, str], bytes] = {}  # (cid, enc) -> data
        self.prefetch_lock = threading.Lock()
        self.stop_prefetch = threading.Event()
        if ZSTD_AVAILABLE:
            self.zstd_local = threading.local()
        else:
            self.zstd_local = None

        self.last_checkpoint_save = time.time()
        self.chunks_since_save = 0
        self.recent_completions = collections.deque(maxlen=2000)  # (timestamp, count)

        self._load_checkpoint()

        self.prefetch_thread = threading.Thread(target=self._prefetch_loop, daemon=True, name="Prefetcher")
        self.prefetch_thread.start()

    def get_active_worker_count(self, window_sec: float = 30.0) -> int:
        cutoff = time.time() - window_sec
        return sum(1 for w in self.active_workers.values() if w.get("last_seen", 0) >= cutoff)

    def get_grouped_active_workers(self, window_sec: float = 30.0) -> dict:
        cutoff = time.time() - window_sec
        groups = {}
        for wid, w in self.active_workers.items():
            if w.get("last_seen", 0) >= cutoff:
                pod_id = wid.split("_fetch")[0]
                groups[pod_id] = groups.get(pod_id, 0) + 1
        return groups

    def get_active_worker_ids(self, window_sec: float = 30.0) -> list:
        cutoff = time.time() - window_sec
        return [wid for wid, w in self.active_workers.items() if w.get("last_seen", 0) >= cutoff]

    def _load_checkpoint(self):
        if os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, 'r') as f:
                    data = json.load(f)
                    self.completed_chunks = set(data.get("completed_chunks", []))
                    self.total_processed_messages = len(self.completed_chunks) * self.chunk_size
                print(f"🔄 Resumed from checkpoint: {len(self.completed_chunks):,}/{self.total_chunks:,} chunks already completed.")
            except Exception as e:
                print(f"⚠️ Error loading checkpoint: {e}")

    def save_checkpoint(self, force: bool = False):
        now = time.time()
        with self.lock:
            if not force and self.chunks_since_save < 50 and (now - self.last_checkpoint_save) < 10.0:
                return
            chunks_list = list(self.completed_chunks)
            self.chunks_since_save = 0
            self.last_checkpoint_save = now

        try:
            temp_path = self.checkpoint_path + ".tmp"
            with open(temp_path, 'w') as f:
                json.dump({
                    "completed_chunks": chunks_list,
                    "total_completed": len(chunks_list),
                    "total_chunks": self.total_chunks,
                    "updated_at": now
                }, f)
            os.replace(temp_path, self.checkpoint_path)
        except Exception as e:
            print(f"⚠️ Error saving checkpoint: {e}")

    def acquire_chunk(self, worker_id: str) -> Optional[int]:
        now = time.time()
        with self.lock:
            # Reclaim timed-out leases (> 15 seconds)
            expired = [cid for cid, t in self.leased_chunks.items() if now - t > 15]
            for cid in expired:
                del self.leased_chunks[cid]

            # Find next uncompleted and unleased chunk
            for cid in range(self.total_chunks):
                if cid not in self.completed_chunks and cid not in self.leased_chunks:
                    self.leased_chunks[cid] = now
                    self.active_workers[worker_id] = {
                        "last_seen": now,
                        "current_chunk": cid
                    }
                    return cid

            return None

    def _build_raw_chunk(self, chunk_id: int) -> bytes:
        start_row = chunk_id * self.chunk_size
        end_row = min(start_row + self.chunk_size, self.total_records)

        texts = []
        with self.csv_lock:
            for row_idx in range(start_row, end_row):
                base = row_idx * RECORD_SIZE
                mid, cid, msg_id, ts, _, _, csv_off, csv_len, _ = RECORD_STRUCT.unpack(
                    self.rec_mmap[base : base + RECORD_SIZE]
                )
                if csv_len > 0:
                    self.f_csv.seek(csv_off)
                    raw_bytes = self.f_csv.read(csv_len)
                    raw_str = raw_bytes.decode('utf-8', errors='ignore')
                    parts = raw_str.split(',', 10)
                    text = parts[9].strip('"\r\n ') if len(parts) > 9 else ""
                    texts.append(f"passage: {text}" if text else "passage: ")
                else:
                    texts.append("passage: ")

        hdr = struct.pack('<II', chunk_id, start_row)
        body = ('\0'.join(texts)).encode('utf-8', errors='ignore')
        return hdr + body

    def _compress_zstd(self, data: bytes) -> bytes:
        if not hasattr(self.zstd_local, 'cctx'):
            self.zstd_local.cctx = zstd.ZstdCompressor(level=3)
        return self.zstd_local.cctx.compress(data)

    def _prefetch_loop(self):
        """Continuously reads ahead and pre-compresses upcoming chunks into RAM."""
        while not self.stop_prefetch.is_set():
            with self.prefetch_lock:
                cache_count = len(self.prefetch_cache)

            if cache_count >= 120:
                time.sleep(0.02)
                continue

            target_cid = None
            with self.lock:
                now = time.time()
                for cid in range(self.total_chunks):
                    if cid not in self.completed_chunks and (cid not in self.leased_chunks or now - self.leased_chunks[cid] > 600):
                        with self.prefetch_lock:
                            if (cid, "gzip") not in self.prefetch_cache and (cid, "zstd") not in self.prefetch_cache:
                                target_cid = cid
                                break

            if target_cid is None:
                time.sleep(0.1)
                continue

            try:
                raw = self._build_raw_chunk(target_cid)
                if ZSTD_AVAILABLE:
                    zstd_data = self._compress_zstd(raw)
                    with self.prefetch_lock:
                        self.prefetch_cache[(target_cid, "zstd")] = zstd_data
                else:
                    gz_data = gzip.compress(raw, compresslevel=3)
                    with self.prefetch_lock:
                        self.prefetch_cache[(target_cid, "gzip")] = gz_data
            except Exception as e:
                time.sleep(0.1)

    def get_chunk_payload(self, chunk_id: int, req_encoding: str) -> Tuple[bytes, str]:
        with self.prefetch_lock:
            if (chunk_id, req_encoding) in self.prefetch_cache:
                data = self.prefetch_cache.pop((chunk_id, req_encoding))
                return data, req_encoding

            alt = "gzip" if req_encoding == "zstd" else "zstd"
            if (chunk_id, alt) in self.prefetch_cache:
                data = self.prefetch_cache.pop((chunk_id, alt))
                return data, alt

        # Fallback to on-demand read and compress
        raw = self._build_raw_chunk(chunk_id)
        if req_encoding == "zstd" and ZSTD_AVAILABLE:
            return self._compress_zstd(raw), "zstd"
        else:
            return gzip.compress(raw, compresslevel=3), "gzip"

    def read_chunk_texts(self, chunk_id: int) -> bytes:
        payload, _ = self.get_chunk_payload(chunk_id, "gzip")
        return payload

    def write_results(self, chunk_id: int, binary_data: bytes, worker_id: str) -> int:
        entry_size = RESULT_STRUCT.size  # 56 bytes
        num_entries = len(binary_data) // entry_size

        with self.lock:
            for i in range(num_entries):
                off = i * entry_size
                row_idx, centroid_id, pq48 = RESULT_STRUCT.unpack_from(binary_data, off)
                if row_idx < self.total_records:
                    base = row_idx * RECORD_SIZE
                    # Write centroid_id (4 bytes at offset 28)
                    struct.pack_into('<I', self.rec_mmap, base + 28, centroid_id)
                    # Write pq48 (48 bytes at offset 32)
                    self.rec_mmap[base + 32 : base + 80] = pq48

            self.completed_chunks.add(chunk_id)
            if chunk_id in self.leased_chunks:
                del self.leased_chunks[chunk_id]

            self.total_processed_messages += num_entries
            self.chunks_since_save += 1
            now = time.time()
            self.recent_completions.append((now, num_entries))

            if worker_id in self.active_workers:
                self.active_workers[worker_id]["last_seen"] = now
                self.active_workers[worker_id]["processed_chunks"] = self.active_workers[worker_id].get("processed_chunks", 0) + 1

        # Checkpoint if interval elapsed (outside critical lock!)
        self.save_checkpoint(force=False)
        return num_entries


state: Optional[IngestionState] = None


class MasterHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Suppress default request logging to avoid terminal spam

    def do_GET(self):
        global state
        parsed = urlparse(self.path)

        if parsed.path == "/config":
            data = {
                "total_records": state.total_records,
                "total_chunks": state.total_chunks,
                "chunk_size": state.chunk_size,
                "completed_chunks": len(state.completed_chunks),
                "progress_pct": round(len(state.completed_chunks) / max(1, state.total_chunks) * 100, 2)
            }
            body = json.dumps(data).encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path in ("/v4/worker", "/v4/worker.py"):
            worker_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_worker.py")
            if os.path.exists(worker_file):
                with open(worker_file, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/x-python; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404, "V4 Worker script not found")

        elif parsed.path == "/v4/libfast_tokenizer.so":
            so_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../rust/rust_tokenizer/target/release/libfast_tokenizer.so"))
            if os.path.exists(so_file):
                with open(so_file, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404, "libfast_tokenizer.so not found")

        elif parsed.path in ("/v4/run-runpod.sh", "/v4/runpod.sh"):
            script_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runpod_worker_start.sh")
            if os.path.exists(script_file):
                with open(script_file, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/x-shellscript; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404, "V4 RunPod startup script not found")

        elif parsed.path in ("/worker", "/worker.py"):
            worker_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_worker.py")
            if os.path.exists(worker_file):
                with open(worker_file, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/x-python; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404, "Worker script not found")

        elif parsed.path in ("/run-runpod.sh", "/runpod.sh"):
            script_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runpod_worker_start.sh")
            if os.path.exists(script_file):
                with open(script_file, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/x-shellscript; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404, "RunPod startup script not found")

        elif parsed.path == "/download/codebooks":
            if not os.path.exists(state.centroids_path) or not os.path.exists(state.pq_path):
                self.send_error(404, "Codebooks not found on master server")
                return

            with open(state.centroids_path, 'rb') as f_c, open(state.pq_path, 'rb') as f_pq:
                c_data = f_c.read()
                pq_data = f_pq.read()

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-Centroids-Len", str(len(c_data)))
            self.send_header("X-PQ-Len", str(len(pq_data)))
            self.end_headers()
            self.wfile.write(struct.pack('<I', len(c_data)))
            self.wfile.write(c_data)
            self.wfile.write(struct.pack('<I', len(pq_data)))
            self.wfile.write(pq_data)

        elif parsed.path == "/restart-workers":
            state.restart_until = time.time() + 15
            body = b'{"status": "restart_window_active_for_15s"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/batch":
            params = parse_qs(parsed.query)
            worker_id = params.get("worker", ["unknown"])[0]

            if time.time() < getattr(state, "restart_until", 0):
                print(f"🔄 Signalling worker {worker_id} to reload new binary code...")
                self.send_response(204)  # Worker breaks loop, exits, and bash script pulls latest worker.py
                self.send_header("X-Action", "restart")
                self.end_headers()
                return

            chunk_id = state.acquire_chunk(worker_id)
            if chunk_id is None:
                with state.lock:
                    all_done = (len(state.completed_chunks) >= state.total_chunks)
                if all_done:
                    self.send_response(200)
                    self.send_header("X-Done", "1")
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"status": "complete"}')
                else:
                    self.send_response(204)  # No chunk right now (leased / in-flight)
                    self.end_headers()
                return

            accept_enc = self.headers.get("Accept-Encoding", "")
            req_enc = "zstd" if ("zstd" in accept_enc and ZSTD_AVAILABLE) else "gzip"

            compressed_payload, enc = state.get_chunk_payload(chunk_id, req_enc)
            content_type = "application/zstd" if enc == "zstd" else "application/gzip"

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Encoding", enc)
            self.send_header("Content-Length", str(len(compressed_payload)))
            self.send_header("X-Chunk-ID", str(chunk_id))
            self.send_header("X-Protocol", "v2")
            self.end_headers()
            self.wfile.write(compressed_payload)

        elif parsed.path == "/status":
            done = len(state.completed_chunks) * state.chunk_size
            now = time.time()
            with state.lock:
                while state.recent_completions and now - state.recent_completions[0][0] > 30.0:
                    state.recent_completions.popleft()
                if len(state.recent_completions) >= 2:
                    dt = state.recent_completions[-1][0] - state.recent_completions[0][0]
                    total_msgs = sum(e[1] for e in state.recent_completions)
                    throughput = total_msgs / dt if dt > 0 else 0
                else:
                    throughput = 0

            eta_sec = (state.total_records - done) / throughput if throughput > 0 else 0
            grouped_pods = state.get_grouped_active_workers(30.0)
            total_threads = sum(grouped_pods.values())
            with state.prefetch_lock:
                cached_cnt = len(state.prefetch_cache)

            data = {
                "total_records": state.total_records,
                "completed_records": done,
                "progress_pct": round(done / max(1, state.total_records) * 100, 2),
                "throughput_msg_per_sec": round(throughput, 1),
                "eta_hours": round(eta_sec / 3600, 2),
                "active_pods": len(grouped_pods),
                "active_pod_breakdown": grouped_pods,
                "total_worker_threads": total_threads,
                "active_workers": len(grouped_pods),
                "ram_cached_chunks": cached_cnt,
                "zstd_supported": ZSTD_AVAILABLE
            }
            body = json.dumps(data, indent=2).encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        else:
            self.send_error(404)

    def do_POST(self):
        global state
        parsed = urlparse(self.path)

        if parsed.path in ("/submit", "/submit_batch"):
            chunk_id = int(self.headers.get("X-Chunk-ID", "-1"))
            worker_id = self.headers.get("X-Worker-ID", "unknown")
            stats = self.headers.get("X-Stats", "")
            content_length = int(self.headers.get("Content-Length", 0))

            if chunk_id < 0 or content_length == 0:
                self.send_error(400, "Invalid submit headers")
                return

            binary_data = self.rfile.read(content_length)
            written = state.write_results(chunk_id, binary_data, worker_id)

            if stats:
                print(f"⚡ [Worker {worker_id}] Chunk #{chunk_id:05d} ({written:,} msgs) | {stats}")

            body = json.dumps({"status": "ok", "written": written}).encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)


def monitor_loop():
    """Prints live console status every 10 seconds."""
    while True:
        time.sleep(10)
        if state is not None:
            state.save_checkpoint(force=False)
            done = len(state.completed_chunks) * state.chunk_size
            pct = done / max(1, state.total_records) * 100

            # Live sliding-window throughput over the last 30 seconds
            now = time.time()
            with state.lock:
                while state.recent_completions and now - state.recent_completions[0][0] > 30.0:
                    state.recent_completions.popleft()
                if len(state.recent_completions) >= 2:
                    dt = state.recent_completions[-1][0] - state.recent_completions[0][0]
                    total_msgs = sum(e[1] for e in state.recent_completions)
                    live_speed = total_msgs / dt if dt > 0 else 0
                else:
                    live_speed = 0

            eta_h = ((state.total_records - done) / live_speed) / 3600 if live_speed > 0 else 0
            with state.prefetch_lock:
                buf_size = len(state.prefetch_cache)
            grouped_pods = state.get_grouped_active_workers(30.0)
            pods_summary = ", ".join(f"{p}:{cnt}th" for p, cnt in grouped_pods.items()) if grouped_pods else "None"
            print(f"📊 [Master] Progress: {done:,}/{state.total_records:,} ({pct:.2f}%) | Live Speed: {live_speed:,.0f} msg/s | Buffer: {buf_size} chunks | ETA: {eta_h:.1f}h | Active Pods ({len(grouped_pods)}): [{pods_summary}]")


def main():
    global state
    parser = argparse.ArgumentParser(description="TeleZip V3: Ingestion Master Server")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--records", default="./index_data/records_96.bin")
    parser.add_argument("--csv", default="./data/messages.csv")
    parser.add_argument("--centroids", default="./index_data/centroids_4096_f32.bin")
    parser.add_argument("--pq", default="./index_data/pq48_codebooks_f32.bin")
    parser.add_argument("--checkpoint", default="./index_data/progress_checkpoint.json")
    parser.add_argument("--chunk-size", type=int, default=10_000)
    args = parser.parse_args()

    print("=" * 70)
    print("🚀 TeleZip V3: Ingestion Master Server Starting...")
    print(f"  Listening on http://{args.host}:{args.port}")
    print(f"  Records: {args.records}")
    print("=" * 70)

    state = IngestionState(
        records_path=args.records,
        csv_path=args.csv,
        centroids_path=args.centroids,
        pq_path=args.pq,
        checkpoint_path=args.checkpoint,
        chunk_size=args.chunk_size
    )

    t_mon = threading.Thread(target=monitor_loop, daemon=True)
    t_mon.start()

    server = ThreadingHTTPServer((args.host, args.port), MasterHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down Ingestion Master Server...")
        state.save_checkpoint(force=True)
        state.rec_mmap.close()
        state.f_rec.close()
        state.f_csv.close()


if __name__ == "__main__":
    main()
