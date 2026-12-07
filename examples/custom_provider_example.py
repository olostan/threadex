"""Example custom MessageProvider implementation for Threadex.

Configure in threadex.toml:
  [provider]
  type = "custom"
  custom_class = "examples.custom_provider_example:InMemoryDemoProvider"
"""

from typing import Iterator, Optional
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
                storage_offset=1,
                storage_length=48,
            )
        }

    def iter_messages(self) -> Iterator[MessageRecord]:
        return iter(self._records.values())

    def get_message(self, offset: int, length: int, mid: int = 0) -> Optional[MessageRecord]:
        return self._records.get(mid or offset)
