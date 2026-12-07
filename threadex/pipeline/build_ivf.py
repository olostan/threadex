"""IVF Voronoi Posting List Builder from records_96.bin."""

from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np

from threadex.config import ThreadexConfig

RECORD_SIZE = 96


def build_ivf(config: Optional[ThreadexConfig] = None) -> None:
    cfg = config or ThreadexConfig.load()
    idx_cfg = cfg.index

    records_path = idx_cfg.resolve(idx_cfg.records_file)
    centroids_path = idx_cfg.resolve(idx_cfg.centroids_file)
    ivf_offsets_path = idx_cfg.resolve(idx_cfg.ivf_offsets_file)
    ivf_postings_path = idx_cfg.resolve(idx_cfg.ivf_postings_file)

    if not os.path.exists(records_path):
        raise FileNotFoundError(f"records_96.bin not found at {records_path}")

    num_centroids = idx_cfg.num_centroids
    if os.path.exists(centroids_path):
        num_centroids = os.path.getsize(centroids_path) // (384 * 4)

    t0 = time.perf_counter()
    rec_dt = np.dtype([("prefix", "V28"), ("centroid_id", "<i4"), ("suffix", "V64")])
    mm = np.memmap(records_path, dtype=rec_dt, mode="r")
    total_records = len(mm)
    print(f"Building IVF postings for {total_records:,} records across {num_centroids:,} centroids...")

    cids = np.clip(mm["centroid_id"], 0, num_centroids - 1).astype(np.int64)
    counts = np.bincount(cids, minlength=num_centroids).astype(np.uint64)
    offsets = np.zeros(num_centroids, dtype=np.uint64)
    if num_centroids > 1:
        offsets[1:] = np.cumsum(counts[:-1])

    order = np.argsort(cids, kind="mergesort").astype(np.uint32)
    order.tofile(ivf_postings_path)

    off_table = np.empty(num_centroids, dtype=[("offset", "<u8"), ("count", "<u8")])
    off_table["offset"] = offsets
    off_table["count"] = counts
    off_table.tofile(ivf_offsets_path)

    print(f"IVF index built in {time.perf_counter() - t0:.2f}s -> {ivf_postings_path}")
