"""Tests for search engine indexing, boolean syntax, PQ48 scoring, and FastAPI endpoints."""

from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from threadex.config import ThreadexConfig
from threadex.engine.search import (
    RECORD_STRUCT,
    ThreadexEngine,
    extract_stems,
    normalize_text_for_dedup,
    parse_query_syntax,
)
from threadex.engine.vector_utils import compute_hamming_distances, hamming_to_similarity
from threadex.pipeline.build_ivf import build_ivf
from threadex.pipeline.build_lexical import build_lexical
from threadex.providers import load_provider
import threadex.server.app as server_app


def test_query_syntax_and_utilities():
    parsed = parse_query_syntax('"exact phrase" hello -"bad phrase" -world')
    assert parsed["pos_phrases"] == ["exact phrase"]
    assert parsed["pos_terms"] == ["hello"]
    assert parsed["neg_phrases"] == ["bad phrase"]
    assert parsed["neg_terms"] == ["world"]

    stems = extract_stems("Прильот дронів у Харкові")
    assert stems == ["прил", "дрон", "харк"]

    fp1 = normalize_text_for_dedup("Breaking news! https://example.com/123   Alert")
    fp2 = normalize_text_for_dedup("breaking news alert")
    assert fp1 == fp2

    q = b"\xff" * 48
    mat = np.zeros((2, 48), dtype=np.uint8)
    mat[1, :] = 0xFF
    dists = compute_hamming_distances(q, mat)
    sims = hamming_to_similarity(dists)
    assert sims[0] == 0.0
    assert sims[1] == 1.0


def _build_synthetic_index(tmp_path: Path) -> ThreadexConfig:
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_messages.jsonl"
    idx_dir = tmp_path / "idx"
    idx_dir.mkdir(parents=True, exist_ok=True)

    cfg = ThreadexConfig()
    cfg.index.dir = str(idx_dir)
    cfg.index.num_centroids = 4
    cfg.provider.type = "jsonl"
    cfg.provider.path = str(sample)

    rng = np.random.default_rng(42)
    centroids = rng.normal(size=(4, 384)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids.tofile(cfg.index.resolve(cfg.index.centroids_file))

    pq_cb = rng.normal(scale=0.05, size=(48, 256, 8)).astype(np.float32)
    pq_cb.tofile(cfg.index.resolve(cfg.index.pq_codebooks_file))

    prov = load_provider(cfg.provider)
    rec_path = cfg.index.resolve(cfg.index.records_file)
    with open(rec_path, "wb") as f:
        for i, m in enumerate(prov.iter_messages()):
            pq_bytes = rng.integers(0, 256, size=48, dtype=np.uint8).tobytes()
            f.write(
                RECORD_STRUCT.pack(
                    m.mid,
                    m.group_id,
                    m.message_id,
                    m.timestamp,
                    i % 4,
                    pq_bytes,
                    m.storage_offset,
                    m.storage_length,
                    0,
                )
            )
    prov.close()

    build_ivf(cfg)
    build_lexical(cfg)
    return cfg


def test_engine_search_modes_and_filters(tmp_path, monkeypatch):
    cfg = _build_synthetic_index(tmp_path)

    # Avoid downloading HuggingFace weights in unit tests
    monkeypatch.setattr("threadex.engine.search.TORCH_AVAILABLE", False)
    eng = ThreadexEngine(config=cfg)
    monkeypatch.setattr(eng, "embed_query", lambda q: np.ones(384, dtype=np.float32) / np.sqrt(384))

    # Exact lexical search
    res_exact = eng.search("PQ48", mode="exact", top_k=10)
    assert len(res_exact) >= 1
    assert any("PQ48" in r.content for r in res_exact)

    # Boolean negation excludes matching message
    res_neg = eng.search("PQ48 -Voronoi", mode="exact", top_k=10)
    assert all("voronoi" not in r.content.lower() for r in res_neg)

    # Group ID filter
    res_group = eng.search("PQ48", mode="exact", group_id=101, top_k=10)
    assert all(r.group_id == 101 for r in res_group)

    # Pagination
    p1 = eng.search("PQ48", mode="exact", top_k=1, offset=0)
    p2 = eng.search("PQ48", mode="exact", top_k=1, offset=1)
    assert len(p1) == 1
    if p2:
        assert p1[0].mid != p2[0].mid

    eng.close()


def test_sqlite_zero_offset_batch_hydration(tmp_path, monkeypatch):
    import sqlite3

    db_path = tmp_path / "ext.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE messages (mid INTEGER PRIMARY KEY, group_id INTEGER, group_name TEXT, message_id INTEGER, timestamp INTEGER, content TEXT, source_url TEXT)"
    )
    conn.execute("INSERT INTO messages VALUES (101, 1, 'Ext', 1, 1736000000, 'External SQL PQ48 record one', '')")
    conn.execute("INSERT INTO messages VALUES (102, 1, 'Ext', 2, 1736000100, 'External SQL PQ48 record two', '')")
    conn.commit()
    conn.close()

    idx_dir = tmp_path / "ext_idx"
    idx_dir.mkdir(parents=True, exist_ok=True)
    cfg = ThreadexConfig()
    cfg.index.dir = str(idx_dir)
    cfg.index.num_centroids = 2
    cfg.provider.type = "sqlite"
    cfg.provider.path = str(db_path)

    prov = load_provider(cfg.provider)
    rec_path = cfg.index.resolve(cfg.index.records_file)
    with open(rec_path, "wb") as f:
        for i, m in enumerate(prov.iter_messages()):
            # Simulate external storage: storage_offset=0, storage_length=0
            f.write(RECORD_STRUCT.pack(m.mid, m.group_id, m.message_id, m.timestamp, i % 2, b"\x00" * 48, 0, 0, 0))
    prov.close()

    build_ivf(cfg)
    build_lexical(cfg)

    monkeypatch.setattr("threadex.engine.search.TORCH_AVAILABLE", False)
    eng = ThreadexEngine(config=cfg)
    calls = []
    orig_get_messages = eng.provider.get_messages

    def tracked_get_messages(mids):
        calls.append(list(mids))
        return orig_get_messages(mids)

    monkeypatch.setattr(eng.provider, "get_messages", tracked_get_messages)
    res = eng.search("PQ48", mode="exact", top_k=10)
    assert len(res) == 2
    assert len(calls) == 1  # Single batch call for both records
    assert set(calls[0]) == {101, 102}
    eng.close()


def test_fastapi_endpoints_and_optional_auth(tmp_path, monkeypatch):
    cfg = _build_synthetic_index(tmp_path)
    cfg.server.auth_passcode = "testpass"
    cfg_file = tmp_path / "threadex.toml"
    cfg.save(str(cfg_file))

    monkeypatch.setenv("THREADEX_CONFIG", str(cfg_file))
    monkeypatch.setattr("threadex.engine.search.TORCH_AVAILABLE", False)

    with TestClient(server_app.app) as client:
        # Public endpoints
        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        assert r_cfg.json()["auth_required"] is True

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["total_records"] == 8

        # Protected endpoints reject without token
        assert client.get("/api/search", params={"q": "PQ48", "mode": "exact"}).status_code == 401
        assert client.get("/api/doctor").status_code == 401

        # Auth challenge
        assert client.post("/api/auth/challenge", json={"passcode": "wrong"}).status_code == 401
        r_auth = client.post("/api/auth/challenge", json={"passcode": "testpass"})
        assert r_auth.status_code == 200
        token = r_auth.json()["token"]

        headers = {"Authorization": f"Bearer {token}"}
        r_search = client.get("/api/search", params={"q": "PQ48", "mode": "exact"}, headers=headers)
        assert r_search.status_code == 200
        assert len(r_search.json()["results"]) >= 1

        r_doc = client.get("/api/doctor", headers=headers)
        assert r_doc.status_code == 200
        assert r_doc.json()["status"] in ("healthy", "degraded")

        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Threadex" in r_ui.text
