"""Generic JSONL MessageProvider with O(1) byte-offset hydration."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Iterator, Optional, Tuple

from threadex.providers.base import MessageProvider, MessageRecord


def _parse_ts(val) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            return int(float(s))
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                return int(datetime.strptime(s[:19], fmt).timestamp())
            except ValueError:
                continue
    return 0


class JsonlProvider(MessageProvider):
    """Reads messages from a JSON Lines (.jsonl) file.

    Expected JSON fields per line (all optional except `content`/`text`):
      - `mid` / `id`: integer message ID (defaults to line index)
      - `group_id` / `channel_id`: integer group/stream ID (defaults to 0)
      - `group_name` / `channel_name`: display name of the group/channel
      - `message_id`: integer message sequence within group
      - `timestamp` / `date`: unix timestamp or ISO date string
      - `content` / `text`: message body
      - `source_url` / `url`: optional link back to the original message
    """

    provider_name = "jsonl"

    def __init__(self, path: str):
        self.path = path
        self._fp = open(self.path, "rb") if os.path.exists(self.path) else None

    def _row_to_record(self, raw_line: bytes, offset: int, fallback_id: int = 0) -> Optional[MessageRecord]:
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line:
            return None
        obj = json.loads(line)
        content = (obj.get("content") or obj.get("text") or "").strip()
        mid = int(obj.get("mid") or obj.get("id") or fallback_id)
        group_id = int(obj.get("group_id") if obj.get("group_id") is not None else (obj.get("channel_id") or 0))
        group_name = str(obj.get("group_name") or obj.get("channel_name") or f"Group {group_id}")
        message_id = int(obj.get("message_id") or mid)
        raw_ts = obj.get("timestamp") if obj.get("timestamp") is not None else obj.get("date", 0)
        ts = _parse_ts(raw_ts)
        date_str = str(obj.get("date") or "")
        source_url = str(obj.get("source_url") or obj.get("url") or "")
        return MessageRecord(
            mid=mid,
            group_id=group_id,
            group_name=group_name,
            message_id=message_id,
            timestamp=ts,
            content=content,
            source_url=source_url,
            date_str=date_str,
            storage_offset=offset,
            storage_length=len(raw_line),
        )

    def iter_messages(self) -> Iterator[MessageRecord]:
        with open(self.path, "rb") as f:
            idx = 0
            while True:
                offset = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break
                rec = self._row_to_record(raw_line, offset, fallback_id=idx + 1)
                if rec is not None and rec.content:
                    yield rec
                idx += 1

    def get_message(self, offset: int, length: int, mid: int = 0) -> Optional[MessageRecord]:
        if self._fp is None or length <= 0:
            return None
        self._fp.seek(offset)
        raw = self._fp.read(length)
        return self._row_to_record(raw, offset, fallback_id=mid)

    def health_check(self) -> Tuple[bool, str]:
        if not os.path.exists(self.path):
            return False, f"JSONL file not found: {self.path}"
        size_mb = os.path.getsize(self.path) / (1024 * 1024)
        return True, f"JSONL readable ({self.path}, {size_mb:.2f} MB)"

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None
