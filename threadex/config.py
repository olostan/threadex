"""Unified configuration loader for Threadex (threadex.toml + env overrides)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Optional, Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _dump_toml(data: Dict[str, Any]) -> str:
    lines = []
    for section, values in data.items():
        lines.append(f"[{section}]")
        for k, v in values.items():
            if isinstance(v, bool):
                lines.append(f"{k} = {'true' if v else 'false'}")
            elif isinstance(v, int):
                lines.append(f"{k} = {v}")
            elif isinstance(v, float):
                lines.append(f"{k} = {v}")
            else:
                escaped = str(v).replace("\\", "\\\\").replace('"', '\\"')
                lines.append(f'{k} = "{escaped}"')
        lines.append("")
    return "\n".join(lines)


DEFAULT_CONFIG_FILENAME = "threadex.toml"


@dataclass
class IndexConfig:
    dir: str = "./index_data"
    records_file: str = "records_96.bin"
    centroids_file: str = "centroids_4096_f32.bin"
    pq_codebooks_file: str = "pq48_codebooks_f32.bin"
    lexicon_file: str = "lexical_lexicon.bin"
    postings_file: str = "lexical_postings.bin"
    ivf_offsets_file: str = "ivf_offsets.bin"
    ivf_postings_file: str = "ivf_postings.bin"
    group_catalog_file: str = "group_catalog.bin"
    model_name: str = "intfloat/multilingual-e5-small"
    device: str = "auto"
    num_centroids: int = 4096
    max_seq_len: int = 96

    def resolve(self, filename: str) -> str:
        p = Path(filename)
        if p.is_absolute():
            return str(p)
        return str(Path(self.dir).expanduser().resolve() / filename)


@dataclass
class ProviderConfig:
    """Configuration for the pluggable message data source."""
    type: str = "jsonl"  # "jsonl" | "sqlite" | "csv_offset" | "custom"
    path: str = "./examples/sample_messages.jsonl"
    custom_class: str = ""  # e.g. "my_package.providers:MyCustomProvider"
    # Column mapping for csv_offset provider (0-based indices)
    csv_col_group_id: int = 0
    csv_col_group_name: int = 2
    csv_col_source_url: int = 4
    csv_col_date: int = 7
    csv_col_content: int = 9
    # SQLite table/column mapping
    sqlite_table: str = "messages"


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    auth_passcode: str = ""  # Empty = open access; set a passcode to enable auth gate
    tokens_file: str = "auth_tokens.json"
    default_lang: str = "auto"  # "auto" | "en" | "uk"
    ui_title: str = "Threadex"
    ui_subtitle: str = "Hybrid Semantic Search"


@dataclass
class IngestionConfig:
    chunk_size: int = 50_000
    batch_size: int = 2048
    dedup: bool = True
    rust_tokenizer_so: str = ""


@dataclass
class ThreadexConfig:
    index: IndexConfig = field(default_factory=IndexConfig)
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    config_path: Optional[str] = None

    @classmethod
    def load(cls, path: Optional[str] = None) -> "ThreadexConfig":
        cfg = cls()
        candidate = path or os.environ.get("THREADEX_CONFIG") or DEFAULT_CONFIG_FILENAME
        p = Path(candidate).expanduser()
        if p.exists():
            with open(p, "rb") as f:
                raw = tomllib.load(f)
            cfg = cls.from_dict(raw)
            cfg.config_path = str(p.resolve())

        # Apply environment variable overrides
        if v := os.environ.get("THREADEX_INDEX_DIR"):
            cfg.index.dir = v
        if v := os.environ.get("THREADEX_MODEL_NAME"):
            cfg.index.model_name = v
        if v := os.environ.get("THREADEX_DEVICE"):
            cfg.index.device = v
        if v := os.environ.get("THREADEX_PROVIDER_TYPE"):
            cfg.provider.type = v
        if v := os.environ.get("THREADEX_PROVIDER_PATH"):
            cfg.provider.path = v
        if v := os.environ.get("THREADEX_PROVIDER_CLASS"):
            cfg.provider.custom_class = v
        if v := os.environ.get("THREADEX_HOST"):
            cfg.server.host = v
        if v := os.environ.get("THREADEX_PORT"):
            cfg.server.port = int(v)
        if "THREADEX_AUTH_PASSCODE" in os.environ:
            cfg.server.auth_passcode = os.environ["THREADEX_AUTH_PASSCODE"]
        if v := os.environ.get("THREADEX_DEFAULT_LANG"):
            cfg.server.default_lang = v
        return cfg

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ThreadexConfig":
        idx_d = data.get("index", {})
        prov_d = data.get("provider", {})
        srv_d = data.get("server", {})
        ing_d = data.get("ingestion", {})
        return cls(
            index=IndexConfig(**{k: v for k, v in idx_d.items() if k in IndexConfig.__dataclass_fields__}),
            provider=ProviderConfig(**{k: v for k, v in prov_d.items() if k in ProviderConfig.__dataclass_fields__}),
            server=ServerConfig(**{k: v for k, v in srv_d.items() if k in ServerConfig.__dataclass_fields__}),
            ingestion=IngestionConfig(**{k: v for k, v in ing_d.items() if k in IngestionConfig.__dataclass_fields__}),
        )

    def to_dict(self, redact_secrets: bool = True) -> Dict[str, Any]:
        d = {
            "index": asdict(self.index),
            "provider": asdict(self.provider),
            "server": asdict(self.server),
            "ingestion": asdict(self.ingestion),
        }
        if redact_secrets and d["server"].get("auth_passcode"):
            d["server"]["auth_passcode"] = "***"
        return d

    def save(self, path: str = DEFAULT_CONFIG_FILENAME) -> str:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(_dump_toml(self.to_dict(redact_secrets=False)))
        self.config_path = str(p.resolve())
        return self.config_path
