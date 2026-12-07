"""Lexical Inverted Index Builder from records_96.bin + MessageProvider."""

from __future__ import annotations

import mmap
import os
import struct
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from threadex.config import ThreadexConfig
from threadex.engine.search import LEXICON_STRUCT, RECORD_SIZE, RECORD_STRUCT, extract_stems
from threadex.providers import load_provider


def build_lexical(config: Optional[ThreadexConfig] = None, max_records: Optional[int] = None) -> None:
    cfg = config or ThreadexConfig.load()
    idx_cfg = cfg.index

    records_path = idx_cfg.resolve(idx_cfg.records_file)
    lexicon_path = idx_cfg.resolve(idx_cfg.lexicon_file)
    postings_path = idx_cfg.resolve(idx_cfg.postings_file)

    if not os.path.exists(records_path):
        raise FileNotFoundError(f"records_96.bin not found at {records_path}")

    t0 = time.perf_counter()
    provider = load_provider(cfg.provider)

    f_rec = open(records_path, "rb")
    mm = mmap.mmap(f_rec.fileno(), 0, access=mmap.ACCESS_READ)
    total = len(mm) // RECORD_SIZE
    if max_records:
        total = min(total, max_records)

    print(f"Building lexical inverted index over {total:,} records...")
    postings: Dict[str, List[int]] = defaultdict(list)

    for start in range(0, total, 1000):
        end = min(start + 1000, total)
        mids = []
        hints = []
        row_ids = []
        for row_idx in range(start, end):
            base = row_idx * RECORD_SIZE
            mid, _, _, _, _, _, storage_off, storage_len, _ = RECORD_STRUCT.unpack(mm[base : base + RECORD_SIZE])
            mids.append(mid)
            hints.append((storage_off, storage_len))
            row_ids.append(row_idx)
        msgs = provider.get_messages_with_hints(mids, hints)
        for row_idx, msg in zip(row_ids, msgs):
            if msg is None or not msg.content:
                continue
            seen_stems = set(extract_stems(msg.content))
            for st in seen_stems:
                postings[st].append(row_idx)

    mm.close()
    f_rec.close()
    provider.close()

    sorted_terms = sorted(postings.keys())
    with open(lexicon_path, "wb") as f_lex, open(postings_path, "wb") as f_post:
        cur_off = 0
        for term in sorted_terms:
            arr = np.array(postings[term], dtype=np.uint32)
            cnt = len(arr)
            f_post.write(arr.tobytes())
            t_bytes = term.encode("utf-8")[:20].ljust(20, b"\x00")
            f_lex.write(LEXICON_STRUCT.pack(t_bytes, cur_off, cnt))
            cur_off += cnt

    print(
        f"Lexical index built in {time.perf_counter() - t0:.2f}s: "
        f"{len(sorted_terms):,} unique stems -> {lexicon_path}"
    )
