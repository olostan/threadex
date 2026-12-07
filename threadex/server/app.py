"""Threadex FastAPI REST API Server & Multi-Lingual Search UI."""

from __future__ import annotations

import json
import os
import resource
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from threadex.config import ThreadexConfig
from threadex.doctor import run_doctor
from threadex.engine.search import ThreadexEngine

cfg: ThreadexConfig = ThreadexConfig.load()
engine: Optional[ThreadexEngine] = None


def _tokens_path() -> Path:
    return Path(cfg.index.resolve(cfg.server.tokens_file))


def load_auth_tokens() -> set:
    p = _tokens_path()
    if p.exists():
        try:
            with open(p, "r") as f:
                return set(json.load(f).get("tokens", []))
        except Exception:
            pass
    return set()


def save_auth_token(token: str) -> None:
    p = _tokens_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tokens = load_auth_tokens()
    tokens.add(token)
    with open(p, "w") as f:
        json.dump({"tokens": list(tokens)}, f, indent=2)


def verify_token(
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None),
) -> str:
    """Enforces passcode token auth when `server.auth_passcode` is configured."""
    if not cfg.server.auth_passcode:
        return "open"
    valid_tokens = load_auth_tokens()
    provided = None
    if authorization and authorization.startswith("Bearer "):
        provided = authorization[7:].strip()
    elif token:
        provided = token.strip()
    if not provided or provided not in valid_tokens:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return provided


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, cfg
    cfg = ThreadexConfig.load()
    print("=" * 64)
    print(f"Initializing Threadex Search Daemon ({cfg.server.ui_title})...")
    t0 = time.perf_counter()
    engine = ThreadexEngine(config=cfg)
    print(f"Threadex ready in {time.perf_counter() - t0:.2f}s ({engine.total_records:,} records).")
    print("=" * 64)
    yield
    if engine is not None:
        engine.close()


app = FastAPI(
    title="Threadex Search Engine API",
    description="Sub-millisecond hybrid semantic & lexical search over grouped message streams.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchResponse(BaseModel):
    query: str
    rewritten_query: Optional[str] = None
    did_you_mean: Optional[str] = None
    split_terms: Optional[List[str]] = None
    latency_ms: float
    routing_mode: str
    total_candidates: int
    total_matches: int = 0
    offset: int = 0
    top_k: int = 10
    has_more: bool = False
    results: List[Dict[str, Any]]


class ChallengeRequest(BaseModel):
    passcode: str


@app.post("/api/auth/challenge")
async def auth_challenge(req: ChallengeRequest):
    if not cfg.server.auth_passcode:
        return {"status": "ok", "token": "open"}
    if req.passcode.strip() == cfg.server.auth_passcode:
        new_token = secrets.token_urlsafe(32)
        save_auth_token(new_token)
        return {"status": "ok", "token": new_token}
    raise HTTPException(status_code=401, detail="Invalid passcode")


@app.get("/api/health")
async def health_check():
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine initializing")
    return {
        "status": "healthy",
        "total_records": engine.total_records,
        "indexed": engine.total_records > 0,
    }


@app.get("/api/config")
async def get_public_config():
    """Public UI & setup configuration (no secrets)."""
    return {
        "ui_title": cfg.server.ui_title,
        "ui_subtitle": cfg.server.ui_subtitle,
        "default_lang": cfg.server.default_lang,
        "auth_required": bool(cfg.server.auth_passcode),
        "provider_type": cfg.provider.type,
        "model_name": cfg.index.model_name,
        "num_centroids": cfg.index.num_centroids,
        "total_records": engine.total_records if engine else 0,
    }


@app.get("/api/doctor")
async def api_doctor(_token: str = Depends(verify_token)):
    """Runs Threadex diagnostics and returns check results."""
    return run_doctor(cfg)


@app.get("/api/stats")
async def get_stats(_token: str = Depends(verify_token)):
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not ready")
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    rss_mb = rusage.ru_maxrss / 1024.0
    return {
        "total_records": engine.total_records,
        "groups_indexed": len(engine.group_map),
        "num_centroids": len(engine.centroids) if engine.pq_ready else 0,
        "pq_ready": engine.pq_ready,
        "lexical_ready": engine.lexical_ready,
        "ivf_ready": engine.ivf_ready,
        "lexical_terms": engine.num_terms,
        "dataset_latest_timestamp": engine.dataset_latest_ts,
        "memory_rss_mb": round(rss_mb, 2),
        "device": str(engine.device),
    }


@app.get("/api/search", response_model=SearchResponse)
async def search(
    q: str = Query(..., description="Search query string"),
    top_k: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    group_id: Optional[int] = Query(None, description="Optional group/channel ID filter"),
    channel_id: Optional[int] = Query(None, description="Alias for group_id"),
    mode: str = Query("hybrid", description="Search mode: hybrid, exact, or semantic"),
    max_candidates: int = Query(50_000, ge=1_000, le=200_000),
    dedup: bool = Query(True),
    w_match: float = Query(0.85),
    w_recency: float = Query(0.10),
    w_context: float = Query(0.05),
    half_life_days: float = Query(14.0),
    _token: str = Depends(verify_token),
):
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not ready")

    eff_group_id = group_id if group_id is not None else channel_id

    if not q.strip():
        return SearchResponse(
            query=q,
            latency_ms=0.0,
            routing_mode="None",
            total_candidates=0,
            total_matches=0,
            offset=offset,
            top_k=top_k,
            has_more=False,
            results=[],
        )

    t0 = time.perf_counter()
    results = engine.search(
        query=q,
        top_k=top_k,
        offset=offset,
        mode=mode,
        group_id=eff_group_id,
        candidate_sample_size=max_candidates,
        dedup=dedup,
        w_match=w_match,
        w_recency=w_recency,
        half_life_days=half_life_days,
    )
    total_time_ms = (time.perf_counter() - t0) * 1000.0
    routing_mode = f"Hybrid ({mode.upper()})" if eff_group_id is None else f"Group #{eff_group_id} ({mode.upper()})"

    return SearchResponse(
        query=q,
        rewritten_query=engine.last_rewritten or q,
        did_you_mean=engine.last_did_you_mean,
        split_terms=engine.last_splits,
        latency_ms=round(total_time_ms, 2),
        routing_mode=routing_mode,
        total_candidates=engine.last_timing.get("cand_count", 0),
        total_matches=engine.last_total_matches,
        offset=offset,
        top_k=top_k,
        has_more=engine.last_has_more,
        results=[asdict(r) for r in results],
    )


static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
