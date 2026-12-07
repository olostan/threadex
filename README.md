# Threadex

**Sub-millisecond hybrid semantic & lexical search engine over compressed streams of grouped messages.**

Licensed under **Apache License 2.0**.

---

## Core Features

- **Hybrid Search (`hybrid`, `exact`, `semantic`)**: Combines Residual Product Quantization (**PQ48**, 48 bytes per 384-d vector) + Voronoi **IVF** clustering with a zero-copy memory-mapped **Lexical Inverted Index**.
- **Provider-Agnostic Storage**: Decoupled via `MessageProvider` (`jsonl`, `sqlite`, `csv_offset`, or any custom Python class). Compatible with existing 96-byte `records_96.bin` binary indexes.
- **Boolean Syntax & Query Rewriting**: Supports `"exact phrase"`, `-excluded`, `-"excluded phrase"`, corpus-driven Bayesian spellcheck, and Viterbi compound splitting.
- **Multi-Lingual Web UI (`EN` / `UK`)**: Auto-detects browser language, supports `?lang=en|uk`, and includes an instant navbar toggle.
- **Built-in Diagnostics & Setup**: `threadex init`, `threadex doctor`, `/api/doctor`, `/api/config`, and optional passcode authentication.
- **Distributed GPU Ingestion**: Includes Rust-accelerated tokenization (`rust/rust_tokenizer`), Rust index builders (`rust/threadex_core`), Zstd chunk streaming (`master_server.py`, `gpu_worker.py`), and RunPod fleet automation (`runpod_manager.py`).

---

## Quickstart

```bash
cd ~/code/threadex
pip install -e ".[ml]"

# 1. Create starter threadex.toml
threadex init

# 2. Verify environment, ML runtime, provider & indexes
threadex doctor

# 3. Ingest the included sample dataset & build PQ48 + IVF + Lexical indexes
threadex ingest

# 4. Run a CLI search or start the Web UI & REST API
threadex search "PQ48 compression"
threadex serve
```

Open `http://127.0.0.1:8080` (or `http://127.0.0.1:8080/?lang=uk`).

---

## Connecting Your Existing Storage / Custom Provider

### Option A: Existing `records_96.bin` + CSV Archive
Point `threadex.toml` to your existing index directory and CSV file:

```toml
[index]
dir = "/path/to/production_index"

[provider]
type = "csv_offset"
path = "/path/to/archive.csv"
csv_col_group_id = 0
csv_col_group_name = 2
csv_col_source_url = 4
csv_col_date = 7
csv_col_content = 9
```

### Option B: Custom Python `MessageProvider`
Implement `threadex.providers.base.MessageProvider` (see `examples/custom_provider_example.py`) and set:

```toml
[provider]
type = "custom"
custom_class = "my_module:MyProvider"
```

---

## Documentation

- **[Step-by-Step Guide: From Raw CSV to Live Search UI](docs/GETTING_STARTED_CSV_TO_UI.md)** — Complete 6-step walkthrough: CSV column mapping, `threadex doctor`, codebook training, ingestion, Rust IVF/lexical builders, and serving the UI.
- **[Distributed GPU Workers Guide](docs/GPU_WORKERS_SETUP.md)** — How to configure and run GPU workers on **RunPod**, **Linux**, **Windows**, and **macOS (Apple Silicon MPS)**.

---

## Configuration & API Routes

- `GET /api/config` — Public UI & setup configuration
- `GET /api/doctor` — Live diagnostics report
- `GET /api/health` — Liveness & index readiness probe
- `GET /api/stats` — Corpus & memory telemetry
- `GET /api/search?q=...&mode=hybrid&top_k=10&offset=0&group_id=...` — Hybrid search
- `POST /api/auth/challenge` — Optional passcode login (enabled when `server.auth_passcode` is non-empty)
