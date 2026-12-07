"""Coarse Centroid & Residual PQ48 Codebook Trainer from any MessageProvider."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from threadex.config import ThreadexConfig
from threadex.providers import load_provider


def _kmeans_numpy(x: np.ndarray, k: int, iters: int = 15, seed: int = 42) -> np.ndarray:
    """Lightweight, dependency-free L2 k-means for centroids and PQ sub-codebooks."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    k = min(k, n)
    idx = rng.choice(n, size=k, replace=False)
    centroids = x[idx].copy()

    for _ in range(iters):
        # Compute squared distances in chunks to avoid huge memory spikes
        dists = np.empty((n, k), dtype=np.float32)
        c_sq = (centroids ** 2).sum(axis=1)
        x_sq = (x ** 2).sum(axis=1, keepdims=True)
        for start in range(0, n, 4096):
            end = min(start + 4096, n)
            dots = x[start:end] @ centroids.T
            dists[start:end] = x_sq[start:end] - 2.0 * dots + c_sq
        labels = np.argmin(dists, axis=1)

        new_centroids = np.zeros_like(centroids)
        counts = np.bincount(labels, minlength=k)
        np.add.at(new_centroids, labels, x)
        nonzero = counts > 0
        new_centroids[nonzero] /= counts[nonzero, None]
        if not np.all(nonzero):
            empty_ids = np.where(~nonzero)[0]
            new_centroids[empty_ids] = x[rng.choice(n, size=len(empty_ids), replace=False)]
        centroids = new_centroids
    return centroids.astype(np.float32)


def train_codebooks(
    config: Optional[ThreadexConfig] = None,
    max_samples: int = 50_000,
    num_centroids: Optional[int] = None,
    batch_size: int = 256,
) -> None:
    cfg = config or ThreadexConfig.load()
    idx_cfg = cfg.index
    out_dir = Path(idx_cfg.dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    k_coarse = num_centroids or idx_cfg.num_centroids
    provider = load_provider(cfg.provider)

    texts: List[str] = []
    for msg in provider.iter_messages():
        if msg.content:
            texts.append(msg.content)
        if len(texts) >= max_samples:
            break
    provider.close()

    if not texts:
        raise RuntimeError("No messages found from provider to train codebooks.")

    print(f"Training codebooks on {len(texts):,} sampled messages (K={min(k_coarse, len(texts))})...")
    device = torch.device(
        "cuda"
        if (idx_cfg.device == "auto" and torch.cuda.is_available())
        else ("mps" if (idx_cfg.device == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
        if idx_cfg.device == "auto"
        else idx_cfg.device
    )

    tokenizer = AutoTokenizer.from_pretrained(idx_cfg.model_name)
    model = AutoModel.from_pretrained(idx_cfg.model_name).to(device)
    model.eval()

    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = [f"passage: {t}" for t in texts[i : i + batch_size]]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=idx_cfg.max_seq_len, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1)
            pooled = (out.last_hidden_state * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embeddings.append(normed.cpu().numpy().astype(np.float32))

    vecs = np.vstack(embeddings)
    k_eff = min(k_coarse, len(vecs))

    # Train coarse centroids (normalized for cosine similarity)
    centroids = _kmeans_numpy(vecs, k=k_eff, iters=15)
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / np.clip(c_norms, 1e-9, None)

    # Compute residuals
    sims = vecs @ centroids.T
    c_ids = np.argmax(sims, axis=1)
    residuals = vecs - centroids[c_ids]

    # Train 48 PQ sub-codebooks (M=48, K*=256, sub_dim=8)
    m_sub, k_sub, sub_dim = 48, 256, 8
    pq_codebooks = np.zeros((m_sub, k_sub, sub_dim), dtype=np.float32)
    for m in range(m_sub):
        sub_vecs = residuals[:, m * sub_dim : (m + 1) * sub_dim]
        trained = _kmeans_numpy(sub_vecs, k=min(k_sub, len(sub_vecs)), iters=12, seed=42 + m)
        pq_codebooks[m, : len(trained)] = trained

    c_path = idx_cfg.resolve(idx_cfg.centroids_file)
    pq_path = idx_cfg.resolve(idx_cfg.pq_codebooks_file)
    centroids.astype(np.float32).tofile(c_path)
    pq_codebooks.astype(np.float32).tofile(pq_path)
    print(f"Saved centroids ({centroids.shape}) -> {c_path}")
    print(f"Saved PQ48 codebooks ({pq_codebooks.shape}) -> {pq_path}")
