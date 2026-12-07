"""Tests for ThreadexConfig and `threadex doctor`."""

from threadex.config import ThreadexConfig
from threadex.doctor import run_doctor


def test_config_roundtrip_and_env_override(tmp_path, monkeypatch):
    cfg_path = tmp_path / "threadex.toml"
    cfg = ThreadexConfig()
    cfg.index.dir = str(tmp_path / "idx")
    cfg.server.port = 9090
    cfg.server.auth_passcode = "secret123"
    cfg.save(str(cfg_path))

    loaded = ThreadexConfig.load(str(cfg_path))
    assert loaded.server.port == 9090
    assert loaded.server.auth_passcode == "secret123"
    assert loaded.to_dict(redact_secrets=True)["server"]["auth_passcode"] == "***"

    monkeypatch.setenv("THREADEX_PORT", "7777")
    monkeypatch.setenv("THREADEX_AUTH_PASSCODE", "")
    overridden = ThreadexConfig.load(str(cfg_path))
    assert overridden.server.port == 7777
    assert overridden.server.auth_passcode == ""


def test_doctor_reports_structure(tmp_path):
    cfg = ThreadexConfig()
    cfg.index.dir = str(tmp_path / "missing_idx")
    cfg.provider.type = "jsonl"
    cfg.provider.path = str(tmp_path / "missing.jsonl")

    report = run_doctor(cfg)
    assert report["status"] == "unhealthy"
    names = {c["name"] for c in report["checks"]}
    assert "provider:jsonl" in names
    assert "records_96" in names
