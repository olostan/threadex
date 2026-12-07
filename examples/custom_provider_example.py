"""Example custom MessageProvider implementation for Threadex.

Configure in threadex.toml:
  [provider]
  type = "custom"
  custom_class = "examples.custom_provider_example:InMemoryDemoProvider"
"""

from typing import List, Optional
from threadex.config import ProviderConfig
from threadex.providers.base import MessageProvider, MessageRecord


class InMemoryDemoProvider(MessageProvider):
    provider_name = "in_memory_demo"

    def __init__(self, cfg: ProviderConfig):
        self._records = {
            1: MessageRecord(
                mid=1,
                group_id=10,
                group_name="Demo Group",
                message_id=1,
                timestamp=1736000000,
                content="Hello from a custom Threadex MessageProvider!",
                source_url="https://example.com/demo/1",
            )
        }

    def fetch_batch(self, after_mid: int = 0, limit: int = 10_000) -> List[MessageRecord]:
        return [r for mid, r in sorted(self._records.items()) if mid > after_mid][:limit]

    def get_messages(self, mids: List[int]) -> List[Optional[MessageRecord]]:
        return [self._records.get(m) for m in mids]
