"""Generic SQLite MessageProvider with batch lookup support."""

from __future__ import annotations

import os
import sqlite3
from typing import Iterator, List, Optional, Tuple

from threadex.providers.base import MessageProvider, MessageRecord


class SqliteProvider(MessageProvider):
    """Reads messages from a SQLite database table.

    Default schema:
      CREATE TABLE messages (
          mid INTEGER PRIMARY KEY,
          group_id INTEGER NOT NULL DEFAULT 0,
          group_name TEXT NOT NULL DEFAULT '',
          message_id INTEGER NOT NULL DEFAULT 0,
          timestamp INTEGER NOT NULL DEFAULT 0,
          content TEXT NOT NULL,
          source_url TEXT NOT NULL DEFAULT ''
      );
    """

    provider_name = "sqlite"

    def __init__(self, db_path: str, table: str = "messages"):
        self.db_path = db_path
        self.table = table
        self._conn = sqlite3.connect(db_path, check_same_thread=False) if os.path.exists(db_path) else None

    def iter_messages(self) -> Iterator[MessageRecord]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            f"SELECT mid, group_id, group_name, message_id, timestamp, content, source_url FROM {self.table} ORDER BY mid"
        )
        for row in cur:
            mid, gid, gname, msg_id, ts, content, url = row
            if not content or not str(content).strip():
                continue
            yield MessageRecord(
                mid=int(mid),
                group_id=int(gid or 0),
                group_name=str(gname or f"Group {gid}"),
                message_id=int(msg_id or mid),
                timestamp=int(ts or 0),
                content=str(content).strip(),
                source_url=str(url or ""),
                storage_offset=int(mid),
                storage_length=len(str(content)),
            )
        conn.close()

    def get_message(self, offset: int, length: int, mid: int = 0) -> Optional[MessageRecord]:
        if self._conn is None:
            return None
        key = mid if mid > 0 else offset
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT mid, group_id, group_name, message_id, timestamp, content, source_url FROM {self.table} WHERE mid = ?",
            (key,),
        )
        row = cur.fetchone()
        if not row:
            return None
        r_mid, gid, gname, msg_id, ts, content, url = row
        return MessageRecord(
            mid=int(r_mid),
            group_id=int(gid or 0),
            group_name=str(gname or f"Group {gid}"),
            message_id=int(msg_id or r_mid),
            timestamp=int(ts or 0),
            content=str(content or ""),
            source_url=str(url or ""),
            storage_offset=int(r_mid),
            storage_length=len(str(content or "")),
        )

    def get_messages_batch(
        self, refs: List[Tuple[int, int, int]]
    ) -> List[Optional[MessageRecord]]:
        if self._conn is None or not refs:
            return [None] * len(refs)
        keys = [mid if mid > 0 else off for off, _, mid in refs]
        placeholders = ",".join("?" for _ in keys)
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT mid, group_id, group_name, message_id, timestamp, content, source_url FROM {self.table} WHERE mid IN ({placeholders})",
            keys,
        )
        by_mid = {}
        for row in cur.fetchall():
            r_mid, gid, gname, msg_id, ts, content, url = row
            by_mid[int(r_mid)] = MessageRecord(
                mid=int(r_mid),
                group_id=int(gid or 0),
                group_name=str(gname or f"Group {gid}"),
                message_id=int(msg_id or r_mid),
                timestamp=int(ts or 0),
                content=str(content or ""),
                source_url=str(url or ""),
                storage_offset=int(r_mid),
                storage_length=len(str(content or "")),
            )
        return [by_mid.get(k) for k in keys]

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
