"""Diagnostics (`threadex doctor` & `/api/doctor`) for Threadex."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from threadex.config import ThreadexConfig
from threadex.providers import load_provider


@dataclass
class CheckResult:
    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str


def run_doctor(config: Optional[ThreadexConfig] = None) -> Dict[str, Any]:
    cfg = config or ThreadexConfig.load()
    checks: List[CheckResult] = []

    # 1. Config
    if cfg.config_path:
        checks.append(CheckResult("config", "ok", f"Loaded {cfg.config_path}"))
    else:
        checks.append(CheckResult("config", "warn", "Using built-in defaults (run `threadex init` to create threadex.toml)"))

    # 2. Python & ML dependencies
    checks.append(CheckResult("python", "ok", f"{sys.version.split()[0]} ({sys.executable})"))
    try:
        import torch

        if torch.cuda.is_available():
            dev = f"CUDA ({torch.cuda.get_device_name(0)})"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = "Apple MPS"
        else:
            dev = "CPU"
        checks.append(CheckResult("pytorch", "ok", f"torch {torch.__version__} — device: {dev}"))
    except ImportError:
        checks.append(CheckResult("pytorch", "warn", "torch not installed (install `pip install threadex[ml]` for semantic embedding)"))

    try:
        import transformers

        checks.append(CheckResult("transformers", "ok", f"transformers {transformers.__version__}"))
    except ImportError:
        checks.append(CheckResult("transformers", "warn", "transformers not installed"))

    # 3. Index directory & binary files
    idx_dir = Path(cfg.index.dir).expanduser().resolve()
    if idx_dir.exists():
        checks.append(CheckResult("index_dir", "ok", f"{idx_dir}"))
    else:
        checks.append(CheckResult("index_dir", "warn", f"Directory does not exist yet: {idx_dir} (run `threadex ingest`)"))

    rec_path = Path(cfg.index.resolve(cfg.index.records_file))
    if rec_path.exists():
        sz = rec_path.stat().st_size
        if sz % 96 == 0 and sz > 0:
            checks.append(CheckResult("records_96", "ok", f"{sz // 96:,} records ({sz / (1024**2):.2f} MB)"))
        elif sz == 0:
            checks.append(CheckResult("records_96", "warn", f"Empty file: {rec_path}"))
        else:
            checks.append(CheckResult("records_96", "fail", f"Misaligned size ({sz} bytes, not divisible by 96)"))
    else:
        checks.append(CheckResult("records_96", "warn", f"Missing {rec_path.name} (run `threadex ingest`)"))

    for label, fname in [
        ("centroids", cfg.index.centroids_file),
        ("pq48_codebooks", cfg.index.pq_codebooks_file),
        ("lexical_lexicon", cfg.index.lexicon_file),
        ("lexical_postings", cfg.index.postings_file),
        ("ivf_offsets", cfg.index.ivf_offsets_file),
        ("ivf_postings", cfg.index.ivf_postings_file),
    ]:
        p = Path(cfg.index.resolve(fname))
        if p.exists() and p.stat().st_size > 0:
            checks.append(CheckResult(label, "ok", f"{p.name} ({p.stat().st_size / (1024**2):.2f} MB)"))
        else:
            checks.append(CheckResult(label, "warn", f"Not built yet ({p.name})"))

    # 4. Provider check
    try:
        prov = load_provider(cfg.provider)
        ok, msg = prov.health_check()
        prov.close()
        checks.append(CheckResult(f"provider:{cfg.provider.type}", "ok" if ok else "fail", msg))
    except Exception as e:
        checks.append(CheckResult(f"provider:{cfg.provider.type}", "fail", str(e)))

    # 5. Rust tooling check
    cargo = shutil.which("cargo")
    if cargo:
        checks.append(CheckResult("rust_cargo", "ok", f"Found {cargo}"))
    else:
        checks.append(CheckResult("rust_cargo", "warn", "cargo not in PATH (optional, only needed to compile Rust accelerators)"))

    has_fail = any(c.status == "fail" for c in checks)
    has_warn = any(c.status == "warn" for c in checks)
    overall = "unhealthy" if has_fail else ("degraded" if has_warn else "healthy")

    return {
        "status": overall,
        "checks": [asdict(c) for c in checks],
    }


def print_doctor_report(report: Dict[str, Any]) -> int:
    icons = {"ok": "[OK]", "warn": "[WARN]", "fail": "[FAIL]"}
    print("=" * 64)
    print(f"Threadex Doctor — Status: {report['status'].upper()}")
    print("=" * 64)
    for c in report["checks"]:
        icon = icons.get(c["status"], "[?]")
        print(f"  {icon:6s} {c['name']:20s} {c['detail']}")
    print("=" * 64)
    return 1 if report["status"] == "unhealthy" else 0
