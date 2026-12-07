# Step-by-Step Guide: From Raw CSV to Live Search UI

This guide walks through the complete workflow from a raw CSV dataset to a live, sub-millisecond multi-lingual search UI.

---

## Step 1: Prepare Your CSV & Configure `threadex.toml`

Threadex reads any CSV layout using configurable 0-based column indices.

For example, suppose your `messages.csv` has columns:
```
0: group_id, 1: ..., 2: group_name, 3: ..., 4: source_url, 5: ..., 6: ..., 7: date, 8: ..., 9: content
```

1. Generate a starter configuration:
   ```bash
   threadex init
   ```
2. Edit `threadex.toml` to point to your CSV and index directory:
   ```toml
   [index]
   dir = "./index_data"
   model_name = "intfloat/multilingual-e5-small"
   device = "auto"          # "auto" | "cuda" | "mps" | "cpu"
   num_centroids = 4096
   max_seq_len = 96

   [provider]
   type = "csv_offset"
   path = "./data/messages.csv"
   csv_col_group_id = 0
   csv_col_group_name = 2
   csv_col_source_url = 4
   csv_col_date = 7
   csv_col_content = 9

   [server]
   host = "0.0.0.0"
   port = 8080
   auth_passcode = ""       # Optional: set a passcode to lock UI & API
   default_lang = "auto"    # "auto" (browser detect) | "en" | "uk"
   ```

> **Tip:** You can also use `type = "jsonl"`, `type = "sqlite"`, or `type = "custom"` (`custom_class = "my_mod:MyProvider"`).

---

## Step 2: Run Diagnostics (`threadex doctor`)

Verify Python, PyTorch (CUDA/MPS/CPU), and that your CSV provider is readable:

```bash
threadex doctor
```

You should see `[OK]` for `config`, `pytorch`, `transformers`, and `provider:csv_offset`.

---

## Step 3: Train Coarse Centroids & PQ48 Codebooks

Before embedding the full dataset, sample representative messages across your groups to train:
- **4,096 coarse Voronoi centroids** (`centroids_4096_f32.bin`, ~6.3 MB)
- **48 Residual Product Quantization codebooks** (`pq48_codebooks_f32.bin`, ~393 KB)

```bash
threadex train-codebooks --samples 200000 --centroids 4096
```

*(For small datasets under 50k rows, `--samples 50000` is plenty; `K` automatically caps at the number of available messages.)*

---

## Step 4: Embed & Quantize Messages (`records_96.bin`)

Choose **Option A** (single machine) for datasets up to ~10M messages, or **Option B** (distributed GPU workers) for 10M–1B+ messages.

### Option A: Single-Machine Ingestion
Streams your provider, computes 384-d embeddings, quantizes them to 48-byte PQ48 codes, and writes `records_96.bin`, `group_catalog.bin`, IVF, and lexical indexes in one command:

```bash
threadex ingest --batch-size 512
```

### Option B: Distributed GPU Worker Fleet (10M – 1B+ Scale)
1. First, pre-allocate `records_96.bin` with metadata & byte offsets (zeroed `centroid_id` and `pq48` slots).
2. Start the Master Coordinator:
   ```bash
   python -m threadex.pipeline.master_server \
       --host 0.0.0.0 \
       --port 8005 \
       --records ./index_data/records_96.bin \
       --csv ./data/messages.csv \
       --centroids ./index_data/centroids_4096_f32.bin \
       --pq ./index_data/pq48_codebooks_f32.bin \
       --chunk-size 50000
   ```
3. Attach GPU workers from **RunPod, Linux, Windows, or macOS** — see [GPU_WORKERS_SETUP.md](GPU_WORKERS_SETUP.md).

---

## Step 5: Build IVF & Lexical Inverted Indexes

If you used **Option A** (`threadex ingest`), this step already ran automatically.
If you used **Option B** (distributed GPU workers), build the search indexes once the workers finish:

### Pure Python (up to ~10M messages)
```bash
threadex build-ivf
threadex build-lexical
```

### Native Rust Builders (Recommended for 10M – 1B+ messages)
```bash
cd rust/threadex_core
cargo build --release

./target/release/build_ivf \
    --records ../../index_data/records_96.bin \
    --output-dir ../../index_data

./target/release/build_lexical \
    --records ../../index_data/records_96.bin \
    --csv ../../data/messages.csv \
    --output-dir ../../index_data
```

---

## Step 6: Verify & Serve the Web UI

1. Confirm every index artifact is healthy:
   ```bash
   threadex doctor
   ```
2. Test a quick CLI query:
   ```bash
   threadex search "your search query" --mode hybrid --top-k 10
   ```
3. Launch the FastAPI daemon & Web UI:
   ```bash
   threadex serve --host 0.0.0.0 --port 8080
   ```
4. Open in your browser:
   - Auto-detected language: `http://127.0.0.1:8080/`
   - Force English: `http://127.0.0.1:8080/?lang=en`
   - Force Ukrainian: `http://127.0.0.1:8080/?lang=uk`
   - OpenAPI Docs: `http://127.0.0.1:8080/docs`
   - Live Diagnostics: `http://127.0.0.1:8080/api/doctor`
