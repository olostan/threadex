"""Generic SQLite MessageProvider with batch lookup and keyset pagination."""

from __future__ import annotations

import os
import sqlite3
from typing import List, Optional, Tuple

from threadex.providers.base import MessageProvider, MessageRecord


class SqliteProvider(MessageProvider):
    """Reads messages from a SQLite database table using `mid` primary key."""

    provider_name = "sqlite"

    def __init__(self, db_path: str, table: str = "messages"):
        self.db_path = db_path
        self.table = table
        self._conn = sqlite3.connect(db_path, check_same_thread=False) if os.path.exists(db_path) else None

    @staticmethod
    def _row_to_record(row) -> MessageRecord:
        r_mid, gid, gname, msg_id, ts, content, url = row
        text = str(content or "").strip()
        return MessageRecord(
            mid=int(r_mid),
            group_id=int(gid or 0),
            group_name=str(gname or f"Group {gid}"),
            message_id=int(msg_id or r_mid),
            timestamp=int(ts or 0),
            content=text,
            source_url=str(url or ""),
        )

    def fetch_batch(self, after_mid: int = 0, limit: int = 10_000) -> List[MessageRecord]:
        if self._conn is None:
            return []
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT mid, group_id, group_name, message_id, timestamp, content, source_url "
            f"FROM {self.table} WHERE mid > ? ORDER BY mid LIMIT ?",
            (after_mid, limit),
        )
        out = []
        for row in cur.fetchall():
            rec = self._row_to_record(row)
            if rec.content:
                out.append(rec)
        return out

    def get_messages(self, mids: List[int]) -> List[Optional[MessageRecord]]:
        if self._conn is None or not mids:
            return [None] * len(mids)
        placeholders = ",".join("?" for _ in mids)
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT mid, group_id, group_name, message_id, timestamp, content, source_url "
            f"FROM {self.table} WHERE mid IN ({placeholders})",
            mids,
        )
        by_mid = {int(row[0]): self._row_to_record(row) for row in cur.fetchall()}
        return [by_mid.get(m) for m in mids]

    def count(self) -> Optional[int]:
        if self._conn is None:
            return None
        cur = self._conn.cursor()
        cur.execute(f"SELECT COUNT(*) FROM {self.table}")
        return int(cur.fetchone()[0])

    def health_check(self) -> Tuple[bool, str]:
        if not os.path.exists(self.db_path):
            return False, f"SQLite DB not found: {self.db_path}"
        try:
            cnt = self.count()
            return True, f"SQLite readable ({self.db_path}, {cnt:,} rows)"
        except Exception as e:
            return False, f"SQLite error: {e}"

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
