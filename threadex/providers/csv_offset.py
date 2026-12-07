"""Configurable CSV byte-offset MessageProvider."""

from __future__ import annotations

import csv
import io
import os
from typing import Iterator, List, Optional, Tuple

from threadex.providers.base import MessageProvider, MessageRecord


class CsvOffsetProvider(MessageProvider):
    """Reads records from a CSV file using O(1) byte offsets."""

    provider_name = "csv_offset"

    def __init__(
        self,
        csv_path: str,
        col_group_id: int = 0,
        col_group_name: int = 2,
        col_source_url: int = 4,
        col_date: int = 7,
        col_content: int = 9,
    ):
        self.csv_path = csv_path
        self.col_group_id = col_group_id
        self.col_group_name = col_group_name
        self.col_source_url = col_source_url
        self.col_date = col_date
        self.col_content = col_content
        self._fp = open(self.csv_path, "rb") if os.path.exists(self.csv_path) else None

    def _parse_raw_line(self, raw_bytes: bytes, offset: int, mid: int = 0) -> Optional[MessageRecord]:
        raw = raw_bytes.decode("utf-8", errors="ignore")
        if not raw.strip():
            return None
        try:
            row = next(csv.reader(io.StringIO(raw)))
        except Exception:
            row = raw.split(",", 10)

        def _col(idx: int, default: str = "") -> str:
            return row[idx].strip() if 0 <= idx < len(row) else default

        content = _col(self.col_content) or (row[0].strip() if row else "")
        group_name = _col(self.col_group_name)
        source_url = _col(self.col_source_url)
        date_val = _col(self.col_date)
        gid_str = _col(self.col_group_id, "0")
        try:
            group_id = int(gid_str)
        except ValueError:
            group_id = 0

        return MessageRecord(
            mid=mid,
            group_id=group_id,
            group_name=group_name,
            message_id=mid,
            timestamp=0,
            content=content,
            source_url=source_url,
            date_str=date_val,
            storage_offset=offset,
            storage_length=len(raw_bytes),
        )

    def iter_messages(self, batch_size: int = 10_000) -> Iterator[MessageRecord]:
        with open(self.csv_path, "rb") as f:
            idx = 0
            while True:
                offset = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break
                if idx == 0 and b"content" in raw_line.lower() and b"," in raw_line:
                    idx += 1
                    continue
                rec = self._parse_raw_line(raw_line, offset, mid=idx)
                if rec is not None and rec.content:
                    yield rec
                idx += 1

    def fetch_batch(self, after_mid: int = 0, limit: int = 10_000) -> List[MessageRecord]:
        out: List[MessageRecord] = []
        for rec in self.iter_messages():
            if rec.mid > after_mid:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    def get_messages(self, mids: List[int]) -> List[Optional[MessageRecord]]:
        if not mids or not os.path.exists(self.csv_path):
            return [None] * len(mids)
        wanted = set(mids)
        found = {}
        for rec in self.iter_messages():
            if rec.mid in wanted:
                found[rec.mid] = rec
                if len(found) == len(wanted):
                    break
        return [found.get(m) for m in mids]

    def get_messages_with_hints(
        self,
        mids: List[int],
        hints: Optional[List[Tuple[int, int]]] = None,
    ) -> List[Optional[MessageRecord]]:
        if self._fp is None or not hints or len(hints) != len(mids):
            return self.get_messages(mids)
        out: List[Optional[MessageRecord]] = []
        for mid, (offset, length) in zip(mids, hints):
            if length <= 0:
                out.append(None)
                continue
            self._fp.seek(offset)
            raw_bytes = self._fp.read(length)
            out.append(self._parse_raw_line(raw_bytes, offset, mid=mid))
        return out

    def health_check(self) -> Tuple[bool, str]:
        if not os.path.exists(self.csv_path):
            return False, f"CSV file not found: {self.csv_path}"
        size_gb = os.path.getsize(self.csv_path) / (1024 ** 3)
        return True, f"CSV readable ({self.csv_path}, {size_gb:.2f} GB)"

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None
