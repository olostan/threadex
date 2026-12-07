"""End-to-end ingestion & index rebuild pipeline from any MessageProvider."""

from __future__ import annotations

import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from threadex.config import ThreadexConfig
from threadex.engine.search import RECORD_SIZE, RECORD_STRUCT
from threadex.pipeline.build_ivf import build_ivf
from threadex.pipeline.build_lexical import build_lexical
from threadex.pipeline.train_codebooks import train_codebooks
from threadex.providers import MessageRecord, load_provider


def ingest_from_provider(
    config: Optional[ThreadexConfig] = None,
    rebuild_codebooks: bool = False,
    batch_size: Optional[int] = None,
) -> None:
    cfg = config or ThreadexConfig.load()
    idx_cfg = cfg.index
    out_dir = Path(idx_cfg.dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records_path = idx_cfg.resolve(idx_cfg.records_file)
    catalog_path = idx_cfg.resolve(idx_cfg.group_catalog_file)
    centroids_path = idx_cfg.resolve(idx_cfg.centroids_file)
    pq_path = idx_cfg.resolve(idx_cfg.pq_codebooks_file)

    t0 = time.perf_counter()

    # 1. Train codebooks if missing or requested
    if rebuild_codebooks or not (os.path.exists(centroids_path) and os.path.exists(pq_path)):
        train_codebooks(cfg)

    centroids = np.fromfile(centroids_path, dtype=np.float32).reshape(-1, 384)
    pq_codebooks = np.fromfile(pq_path, dtype=np.float32).reshape(48, 256, 8)

    device = torch.device(
        "cuda"
        if (idx_cfg.device == "auto" and torch.cuda.is_available())
        else ("mps" if (idx_cfg.device == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
        if idx_cfg.device == "auto"
        else idx_cfg.device
    )

    t_centroids = torch.from_numpy(centroids).to(device)
    t_codebooks = torch.from_numpy(pq_codebooks).to(device)
    cb_sq_norms = (t_codebooks ** 2).sum(dim=2)

    tokenizer = AutoTokenizer.from_pretrained(idx_cfg.model_name)
    model = AutoModel.from_pretrained(idx_cfg.model_name).to(device)
    model.eval()

    # 2. Stream messages from provider, embed + quantize in batches, write records_96.bin
    provider = load_provider(cfg.provider)
    bs = batch_size or min(cfg.ingestion.batch_size, 512)
    buffer: List[MessageRecord] = []
    group_stats: Dict[int, List[int]] = {}  # gid -> [first_idx, latest_idx, count]
    total_written = 0

    def _flush(buf: List[MessageRecord], f_out) -> int:
        if not buf:
            return 0
        texts = [f"passage: {m.content}" for m in buf]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=idx_cfg.max_seq_len,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1)
            pooled = (out.last_hidden_state * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            dense = torch.nn.functional.normalize(pooled, p=2, dim=1)

            sims = torch.matmul(dense, t_centroids.T)
            c_ids = torch.argmax(sims, dim=1)
            residuals = dense - t_centroids[c_ids]

            b = len(buf)
            r_sub = residuals.view(b, 48, 8).permute(1, 0, 2)
            r_dots = torch.bmm(r_sub, t_codebooks.permute(0, 2, 1))
            r_sq = (r_sub ** 2).sum(dim=2, keepdim=True)
            dists = r_sq - (2.0 * r_dots) + cb_sq_norms.unsqueeze(1)
            pq_codes = torch.argmin(dists, dim=2).to(torch.uint8).permute(1, 0).cpu().numpy()
            c_ids_np = c_ids.cpu().numpy()

        nonlocal total_written
        prev_by_group: Dict[int, int] = {}
        for i, m in enumerate(buf):
            row_idx = total_written + i
            gid = m.group_id
            if gid not in group_stats:
                group_stats[gid] = [row_idx, row_idx, 1]
                prev_idx = 0
            else:
                prev_idx = group_stats[gid][1]
                group_stats[gid][1] = row_idx
                group_stats[gid][2] += 1

            rec_bytes = RECORD_STRUCT.pack(
                m.mid,
                gid,
                m.message_id,
                m.timestamp,
                int(c_ids_np[i]),
                pq_codes[i].tobytes(),
                m.storage_offset,
                m.storage_length,
                prev_idx,
            )
            f_out.write(rec_bytes)
        total_written += len(buf)
        return len(buf)

    print(f"Ingesting messages from provider '{provider.provider_name}' into {records_path}...")
    with open(records_path, "wb") as f_rec:
        for msg in provider.iter_messages():
            buffer.append(msg)
            if len(buffer) >= bs:
                _flush(buffer, f_rec)
                buffer.clear()
        if buffer:
            _flush(buffer, f_rec)
            buffer.clear()
    provider.close()

    # Write group catalog
    cat_dt = np.dtype(
        [
            ("group_id", "<i8"),
            ("latest_msg_idx", "<u4"),
            ("first_msg_idx", "<u4"),
            ("message_count", "<u4"),
            ("reserved", "<u4"),
        ]
    )
    cat_arr = np.zeros(len(group_stats), dtype=cat_dt)
    for idx_g, (gid, (first_i, latest_i, cnt)) in enumerate(group_stats.items()):
        cat_arr[idx_g] = (gid, latest_i, first_i, cnt, 0)
    cat_arr.tofile(catalog_path)

    print(f"Wrote {total_written:,} packed 96-byte records across {len(group_stats):,} groups.")

    # 3. Build IVF + Lexical indexes
    build_ivf(cfg)
    build_lexical(cfg)
    print(f"Full ingestion complete in {time.perf_counter() - t0:.2f}s!")
