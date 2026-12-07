"""Provider registry & dynamic custom provider loader."""

from __future__ import annotations

import importlib
from threadex.config import ProviderConfig
from threadex.providers.base import MessageProvider, MessageRecord
from threadex.providers.jsonl import JsonlProvider
from threadex.providers.sqlite import SqliteProvider
from threadex.providers.csv_offset import CsvOffsetProvider

__all__ = [
    "MessageProvider",
    "MessageRecord",
    "JsonlProvider",
    "SqliteProvider",
    "CsvOffsetProvider",
    "load_provider",
]


def load_provider(cfg: ProviderConfig) -> MessageProvider:
    """Instantiates the configured MessageProvider."""
    ptype = cfg.type.lower().strip()
    if ptype == "jsonl":
        return JsonlProvider(cfg.path)
    if ptype == "sqlite":
        return SqliteProvider(cfg.path, table=cfg.sqlite_table)
    if ptype == "csv_offset":
        return CsvOffsetProvider(
            csv_path=cfg.path,
            col_group_id=cfg.csv_col_group_id,
            col_group_name=cfg.csv_col_group_name,
            col_source_url=cfg.csv_col_source_url,
            col_date=cfg.csv_col_date,
            col_content=cfg.csv_col_content,
        )
    if ptype == "custom":
        if not cfg.custom_class or ":" not in cfg.custom_class:
            raise ValueError("provider.custom_class must be set to 'module.path:ClassName'")
        mod_name, cls_name = cfg.custom_class.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        return cls(cfg)
    raise ValueError(f"Unknown provider type: {cfg.type}")
