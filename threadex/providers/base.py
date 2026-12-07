"""Abstract MessageProvider interface for Threadex.

Any data source (JSONL, SQLite, CSV, Postgres, HTTP API, or an existing binary archive)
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
    """Pluggable backend interface for reading messages during ingestion and search."""

    provider_name: str = "base"

    @abstractmethod
    def iter_messages(self) -> Iterator[MessageRecord]:
        """Streams all messages in chronological or storage order for indexing/rebuilding."""
        raise NotImplementedError

    @abstractmethod
    def get_message(self, offset: int, length: int, mid: int = 0) -> Optional[MessageRecord]:
        """Fetches a single message by its storage reference (offset/length or primary mid)."""
        raise NotImplementedError

    def get_messages_batch(
        self, refs: List[Tuple[int, int, int]]
    ) -> List[Optional[MessageRecord]]:
        """Batch-fetches messages given [(offset, length, mid), ...].

        Providers backed by SQL or HTTP can override this for a single round-trip.
        """
        return [self.get_message(off, length, mid) for off, length, mid in refs]

    def count(self) -> Optional[int]:
        """Returns total number of messages if known cheaply, else None."""
        return None

    def health_check(self) -> Tuple[bool, str]:
        """Validates provider connectivity and readability for `threadex doctor`."""
        return True, f"{self.provider_name} ready"

    def close(self) -> None:
        """Releases any open file handles or database connections."""
        pass
