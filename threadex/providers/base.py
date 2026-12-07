"""Abstract MessageProvider interface for Threadex.

Any data source (SQL, Postgres, ClickHouse, HTTP API, JSONL, SQLite, CSV)
can implement MessageProvider to plug into Threadex's ingestion and search engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, List, Optional, Tuple


@dataclass
class MessageRecord:
    """Generic representation of a single message inside a group/channel/thread."""

    mid: int
    group_id: int
    group_name: str
    message_id: int
    timestamp: int
    content: str
    source_url: str = ""
    date_str: str = ""
    storage_offset: int = 0
    storage_length: int = 0

    def formatted_date(self) -> str:
        if self.date_str:
            return self.date_str
        if self.timestamp > 0:
            return datetime.fromtimestamp(self.timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        return ""


class MessageProvider(ABC):
    """Pluggable backend interface for reading messages during ingestion and search.

    External database/HTTP providers only need to implement:
      - `get_messages(mids)`: fetch a batch of messages by global `mid` list
      - `fetch_batch(after_mid, limit)`: keyset-paginated batch stream for indexing
    """

    provider_name: str = "base"

    @abstractmethod
    def get_messages(self, mids: List[int]) -> List[Optional[MessageRecord]]:
        """Fetches messages corresponding to the given list of `mid`s (in the same order)."""
        raise NotImplementedError

    def get_message(self, mid: int) -> Optional[MessageRecord]:
        """Convenience single-message lookup by `mid`."""
        res = self.get_messages([mid])
        return res[0] if res else None

    def get_messages_with_hints(
        self,
        mids: List[int],
        hints: Optional[List[Tuple[int, int]]] = None,
    ) -> List[Optional[MessageRecord]]:
        """Fetches messages by `mid`, optionally using (offset, length) storage hints.

        Database/HTTP providers ignore `hints` and simply delegate to `get_messages(mids)`.
        Flat-file providers (CSV/JSONL) can override this for O(1) seek without a RAM map.
        """
        return self.get_messages(mids)

    def fetch_batch(self, after_mid: int = 0, limit: int = 10_000) -> List[MessageRecord]:
        """Keyset-paginated batch fetch (`mid > after_mid ORDER BY mid LIMIT limit`)."""
        raise NotImplementedError

    def iter_messages(self, batch_size: int = 10_000) -> Iterator[MessageRecord]:
        """Streams all messages by paging through `fetch_batch`."""
        after_mid = 0
        while True:
            batch = self.fetch_batch(after_mid=after_mid, limit=batch_size)
            if not batch:
                break
            for rec in batch:
                yield rec
            after_mid = batch[-1].mid

    def count(self) -> Optional[int]:
        """Returns total number of messages if known cheaply, else None."""
        return None

    def health_check(self) -> Tuple[bool, str]:
        """Validates provider connectivity and readability for `threadex doctor`."""
        return True, f"{self.provider_name} ready"

    def close(self) -> None:
        """Releases any open file handles or database connections."""
        pass
