"""Threadex Unified Hybrid Search Engine (PQ48 + Lexical Inverted Index + IVF).

Provides sub-millisecond semantic, exact lexical, and hybrid search over streams
of messages grouped into groups/channels, backed by a pluggable MessageProvider.
"""

from __future__ import annotations

import math
import mmap
import os
import re
import struct
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    from transformers import AutoModel, AutoTokenizer

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from threadex.config import ThreadexConfig
from threadex.providers import MessageProvider, load_provider

RECORD_SIZE = 96
RECORD_STRUCT = struct.Struct("<QqQI i 48s Q I I")
LEXICON_STRUCT = struct.Struct("<20s Q I")

TOKEN_REGEX = re.compile(r"\b[a-zA-Zа-яА-ЯёЁіІїЇєЄґҐ0-9]{3,}\b")

GRAMMATICAL_PARTICLES = {
    "na", "на", "в", "у", "до", "по", "під", "від", "над", "за", "з", "із",
    "про", "без", "для", "in", "to", "on", "at", "with", "from", "of", "de",
}


def get_1_edit_candidates(word: str) -> set:
    """Generates all 1-edit distance string variations."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    common_substitutes = "eyiuoaoиіеяюыajk"
    replaces = [L + c + R[1:] for L, R in splits if R for c in common_substitutes]
    return (set(deletes) | set(transposes) | set(replaces)) - {word}


def parse_query_syntax(query: str) -> Dict[str, Any]:
    """Parses boolean search syntax: "exact phrase", -"excluded phrase", -excluded, word."""
    pattern = re.compile(r'(-?"[^"]+"|-?\S+)')
    tokens = pattern.findall(query)

    pos_terms: List[str] = []
    pos_phrases: List[str] = []
    neg_terms: List[str] = []
    neg_phrases: List[str] = []

    for tok in tokens:
        if tok.startswith('-"') and tok.endswith('"') and len(tok) > 3:
            neg_phrases.append(tok[2:-1].lower())
        elif tok.startswith("-") and len(tok) > 1:
            neg_terms.append(tok[1:].lower().strip('"'))
        elif tok.startswith('"') and tok.endswith('"') and len(tok) > 2:
            pos_phrases.append(tok[1:-1].lower())
        else:
            cleaned = tok.lower().strip('",().!?-')
            if cleaned:
                pos_terms.append(cleaned)

    clean_pos = " ".join(pos_phrases + pos_terms)
    return {
        "pos_terms": pos_terms,
        "pos_phrases": pos_phrases,
        "neg_terms": neg_terms,
        "neg_phrases": neg_phrases,
        "clean_pos_text": clean_pos if clean_pos else query,
    }


def normalize_text_for_dedup(text: str) -> str:
    """Strips URLs, punctuation, and collapses whitespace for near-duplicate detection."""
    t = re.sub(r"https?://\S+", "", text.lower())
    t = re.sub(r"[^\w\s]", "", t)
    t = " ".join(t.split())
    return t[:120]


def extract_stems(text: str) -> List[str]:
    """Tokenizes and extracts 4-character prefix stems for inflected search."""
    tokens = TOKEN_REGEX.findall(text.lower())
    return [tok[:4] if len(tok) >= 4 else tok for tok in tokens]


@dataclass
class SearchResult:
    mid: int
    group_id: int
    group_name: str
    message_id: int
    date: str
    similarity: float
    semantic_score: float
    lexical_score: float
    recency_score: float
    context_score: float
    mode: str
    source_url: str
    content: str
    context_snippet: str
    storage_offset: int
    latency_ms: float


class ThreadexEngine:
    """Zero-copy mmap hybrid search engine decoupled via MessageProvider."""

    def __init__(
        self,
        config: Optional[ThreadexConfig] = None,
        provider: Optional[MessageProvider] = None,
    ):
        self.config = config or ThreadexConfig.load()
        idx_cfg = self.config.index

        self.records_path = idx_cfg.resolve(idx_cfg.records_file)
        self.centroids_path = idx_cfg.resolve(idx_cfg.centroids_file)
        self.pq_codebooks_path = idx_cfg.resolve(idx_cfg.pq_codebooks_file)
        self.lexicon_path = idx_cfg.resolve(idx_cfg.lexicon_file)
        self.postings_path = idx_cfg.resolve(idx_cfg.postings_file)
        self.ivf_offsets_path = idx_cfg.resolve(idx_cfg.ivf_offsets_file)
        self.ivf_postings_path = idx_cfg.resolve(idx_cfg.ivf_postings_file)
        self.catalog_path = idx_cfg.resolve(idx_cfg.group_catalog_file)
        self.model_name = idx_cfg.model_name

        self.provider: MessageProvider = provider or load_provider(self.config.provider)

        t0 = time.perf_counter()
        if TORCH_AVAILABLE:
            if idx_cfg.device == "auto":
                if torch.cuda.is_available():
                    self.device = torch.device("cuda")
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = torch.device("mps")
                else:
                    self.device = torch.device("cpu")
            else:
                self.device = torch.device(idx_cfg.device)

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            _ = self.embed_query("warmup")
        else:
            self.device = "cpu"
            self.tokenizer = None
            self.model = None

        # Open records_96.bin
        self.f_rec = None
        self.rec_mmap = None
        self.total_records = 0
        if os.path.exists(self.records_path) and os.path.getsize(self.records_path) >= RECORD_SIZE:
            self.f_rec = open(self.records_path, "rb")
            self.rec_mmap = mmap.mmap(self.f_rec.fileno(), 0, access=mmap.ACCESS_READ)
            self.total_records = len(self.rec_mmap) // RECORD_SIZE

        # Load group catalog (supports both group_catalog.bin and legacy channel_catalog.bin)
        self.group_map: Dict[int, Any] = {}
        cat_path = self.catalog_path
        if not os.path.exists(cat_path):
            legacy_cat = idx_cfg.resolve("channel_catalog.bin")
            if os.path.exists(legacy_cat):
                cat_path = legacy_cat
        if os.path.exists(cat_path):
            cat_data = np.fromfile(
                cat_path,
                dtype=[
                    ("group_id", "<i8"),
                    ("latest_msg_idx", "<u4"),
                    ("first_msg_idx", "<u4"),
                    ("message_count", "<u4"),
                    ("reserved", "<u4"),
                ],
            )
            for entry in cat_data:
                self.group_map[int(entry["group_id"])] = entry

        # Load PQ48 codebooks
        self.pq_ready = False
        if os.path.exists(self.centroids_path) and os.path.exists(self.pq_codebooks_path):
            self.centroids = np.fromfile(self.centroids_path, dtype=np.float32).reshape(-1, 384)
            self.pq_codebooks = np.fromfile(self.pq_codebooks_path, dtype=np.float32).reshape(48, 256, 8)
            self.pq_ready = True

        # Load Lexical Inverted Index
        self.lexical_ready = False
        self.f_lex = None
        self.lex_mmap = None
        self.f_post = None
        self.post_mmap = None
        self.num_terms = 0
        if (
            os.path.exists(self.lexicon_path)
            and os.path.exists(self.postings_path)
            and os.path.getsize(self.lexicon_path) >= LEXICON_STRUCT.size
            and os.path.getsize(self.postings_path) > 0
        ):
            self.f_lex = open(self.lexicon_path, "rb")
            self.lex_mmap = mmap.mmap(self.f_lex.fileno(), 0, access=mmap.ACCESS_READ)
            self.num_terms = len(self.lex_mmap) // LEXICON_STRUCT.size

            self.f_post = open(self.postings_path, "rb")
            self.post_mmap = mmap.mmap(self.f_post.fileno(), 0, access=mmap.ACCESS_READ)
            self.lexical_ready = True

        # Load IVF Index
        self.ivf_ready = False
        self.f_ivf_post = None
        self.ivf_post_mmap = None
        if (
            os.path.exists(self.ivf_offsets_path)
            and os.path.exists(self.ivf_postings_path)
            and os.path.getsize(self.ivf_postings_path) > 0
        ):
            self.ivf_offsets = np.fromfile(self.ivf_offsets_path, dtype=[("offset", "<u8"), ("count", "<u8")])
            self.f_ivf_post = open(self.ivf_postings_path, "rb")
            self.ivf_post_mmap = mmap.mmap(self.f_ivf_post.fileno(), 0, access=mmap.ACCESS_READ)
            self.ivf_ready = True

        self.dataset_latest_ts = self._detect_latest_timestamp()
        self.last_timing: Dict[str, Any] = {}
        self.last_rewritten: Optional[str] = None
        self.last_did_you_mean: Optional[str] = None
        self.last_splits: List[str] = []
        self.last_total_matches: int = 0
        self.last_has_more: bool = False
        self.init_time_s = time.perf_counter() - t0

    def _detect_latest_timestamp(self) -> int:
        if self.rec_mmap is None or self.total_records == 0:
            return int(time.time())
        sample_n = min(self.total_records, 1000)
        max_ts = 0
        for row_idx in range(self.total_records - sample_n, self.total_records):
            base = row_idx * RECORD_SIZE
            ts = struct.unpack_from("<i", self.rec_mmap, base + 20)[0]
            if ts > max_ts:
                max_ts = ts
        return max_ts if max_ts > 0 else int(time.time())

    def lookup_lexical_df(self, term: str) -> int:
        if not self.lexical_ready:
            return 0
        stem = term[:4].lower() if len(term) >= 4 else term.lower()
        target = stem.encode("utf-8")[:20].ljust(20, b"\x00")
        low, high = 0, self.num_terms - 1
        while low <= high:
            mid = (low + high) // 2
            off = mid * LEXICON_STRUCT.size
            t_bytes, _, doc_cnt = LEXICON_STRUCT.unpack(self.lex_mmap[off : off + LEXICON_STRUCT.size])
            if t_bytes == target:
                return doc_cnt
            elif t_bytes < target:
                low = mid + 1
            else:
                high = mid - 1
        return 0

    def bayesian_correct_spelling(self, word: str) -> Tuple[str, int, bool]:
        word_clean = word.lower().strip()
        if len(word_clean) < 3 or not self.lexical_ready:
            return word, 0, False

        min_df = max(2, min(500, self.total_records // 100_000))
        raw_df = self.lookup_lexical_df(word_clean)
        if raw_df >= min_df:
            return word, raw_df, False

        candidates = get_1_edit_candidates(word_clean)
        best_cand = word
        best_df = raw_df
        best_score = math.log(raw_df + 1.0)

        for cand in candidates:
            cand_df = self.lookup_lexical_df(cand)
            if cand_df > 0:
                cand_score = math.log(cand_df + 1.0) - 1.5
                if cand_score > best_score:
                    best_score = cand_score
                    best_cand = cand
                    best_df = cand_df

        was_corrected = best_cand != word_clean and best_df >= min_df and (best_df > raw_df * 10)
        return (best_cand if was_corrected else word), (best_df if was_corrected else raw_df), was_corrected

    def viterbi_compound_split(self, word: str) -> Optional[Tuple[str, str, int, int]]:
        w_clean = word.lower().strip()
        if len(w_clean) < 4 or not self.lexical_ready:
            return None

        min_df = max(2, min(500, self.total_records // 100_000))
        dom_df = max(5, min(10_000, self.total_records // 5_000))

        raw_df = self.lookup_lexical_df(w_clean)
        if raw_df >= dom_df:
            return None

        stem_raw = w_clean[:4]
        ln_n = math.log(max(self.total_records, 1000))
        best_score = math.log(raw_df + 1.0) - ln_n
        best_split = None

        for i in range(1, len(w_clean) - 2):
            left = w_clean[:i]
            right = w_clean[i:]
            if len(right) < 3:
                continue

            stem_left = left[:4] if len(left) >= 4 else left
            if stem_left == stem_raw:
                continue

            is_prep = left in GRAMMATICAL_PARTICLES
            cnt_left = max(self.total_records // 50, 100) if is_prep else self.lookup_lexical_df(left)
            cnt_right = self.lookup_lexical_df(right)

            r_corr, r_corr_df, r_was_corr = self.bayesian_correct_spelling(right)
            eff_r_df = r_corr_df if r_was_corr else cnt_right
            eff_r_word = r_corr if r_was_corr else right

            min_left_df = max(1, min(50, self.total_records // 1_000_000))
            if cnt_left >= min_left_df and eff_r_df >= min_df and eff_r_df > raw_df * 2:
                score = (math.log(cnt_left) - ln_n) + (math.log(eff_r_df) - ln_n) - 1.0
                if is_prep:
                    score += 4.0
                if score > best_score:
                    best_score = score
                    best_split = (left, eff_r_word, cnt_left, eff_r_df)

        return best_split

    def rewrite_query(self, query: str) -> Tuple[str, Optional[str], List[str]]:
        tokens = query.split()
        rewritten_tokens = []
        did_you_mean_tokens = []
        splits = []
        modified = False

        for tok in tokens:
            t_clean = tok.lower().strip('",().!?-')
            if not t_clean:
                rewritten_tokens.append(tok)
                did_you_mean_tokens.append(tok)
                continue

            split_res = self.viterbi_compound_split(t_clean)
            if split_res:
                left, right, _, _ = split_res
                right_corrected, _, r_was_corr = self.bayesian_correct_spelling(right)
                final_r = right_corrected if r_was_corr else right
                splits.append(f"{t_clean} -> {left} + {final_r}")
                rewritten_tokens.extend([left, final_r])
                did_you_mean_tokens.extend([left, final_r])
                modified = True
                continue

            corrected, _, was_corr = self.bayesian_correct_spelling(t_clean)
            if was_corr:
                rewritten_tokens.append(corrected)
                did_you_mean_tokens.append(corrected)
                modified = True
            else:
                rewritten_tokens.append(tok)
                did_you_mean_tokens.append(tok)

        rewritten_q = " ".join(rewritten_tokens)
        did_you_mean_q = " ".join(did_you_mean_tokens) if modified else None
        return rewritten_q, did_you_mean_q, splits

    def embed_query(self, query: str) -> np.ndarray:
        if not TORCH_AVAILABLE or self.model is None or self.tokenizer is None:
            raise RuntimeError("PyTorch & transformers are required for query embedding.")
        encoded = self.tokenizer(
            [f"query: {query}"],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1)
            sum_emb = (outputs.last_hidden_state * mask).sum(dim=1)
            pooled = sum_emb / torch.clamp(mask.sum(dim=1), min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)

        return normed[0].cpu().numpy().astype(np.float32)

    def lookup_lexical_term(self, stem: str) -> np.ndarray:
        if not self.lexical_ready:
            return np.empty(0, dtype=np.uint32)

        target = stem.encode("utf-8")[:20].ljust(20, b"\x00")
        low = 0
        high = self.num_terms - 1

        while low <= high:
            mid = (low + high) // 2
            off = mid * LEXICON_STRUCT.size
            term_bytes, post_off, post_cnt = LEXICON_STRUCT.unpack(
                self.lex_mmap[off : off + LEXICON_STRUCT.size]
            )
            if term_bytes == target:
                byte_start = post_off * 4
                byte_len = post_cnt * 4
                return np.frombuffer(self.post_mmap[byte_start : byte_start + byte_len], dtype=np.uint32)
            elif term_bytes < target:
                low = mid + 1
            else:
                high = mid - 1

        return np.empty(0, dtype=np.uint32)

    def search_lexical_candidates(self, query: str, limit: int = 5000) -> Tuple[np.ndarray, np.ndarray, int]:
        stems = extract_stems(query)
        if not stems:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), 0

        term_postings = []
        for s in stems:
            p = self.lookup_lexical_term(s)
            if len(p) == 0:
                corrected, _, was_corr = self.bayesian_correct_spelling(s)
                if was_corr:
                    c_stems = extract_stems(corrected)
                    if c_stems:
                        p = self.lookup_lexical_term(c_stems[0])
            if len(p) > 0:
                term_postings.append(p)

        if not term_postings:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), 0

        all_candidates: Dict[int, int] = {}
        for plist in term_postings:
            for r in plist:
                all_candidates[int(r)] = all_candidates.get(int(r), 0) + 1

        total_matches = len(all_candidates)
        sorted_cand = sorted(all_candidates.items(), key=lambda x: -x[1])[:limit]
        cand_rows = np.array([r for r, _ in sorted_cand], dtype=np.int64)
        scores = np.array([cnt / len(stems) for _, cnt in sorted_cand], dtype=np.float32)
        return cand_rows, scores, total_matches

    def compute_pq48_similarities(self, q_vec: np.ndarray, candidate_rows: np.ndarray) -> np.ndarray:
        if not self.pq_ready or len(candidate_rows) == 0 or self.rec_mmap is None:
            return np.zeros(len(candidate_rows), dtype=np.float32)

        n = len(candidate_rows)
        centroid_sims = np.dot(self.centroids, q_vec)

        q_sub = q_vec.reshape(48, 8)
        lut = np.sum(q_sub[:, np.newaxis, :] * self.pq_codebooks, axis=2)

        is_contiguous = n > 1 and candidate_rows[0] == 0 and candidate_rows[-1] == n - 1
        if is_contiguous:
            records_dt = np.dtype(
                [("prefix", "V28"), ("centroid_id", "<i4"), ("pq48", "48u1"), ("suffix", "V16")]
            )
            raw_slice = self.rec_mmap[: n * RECORD_SIZE]
            arr = np.frombuffer(raw_slice, dtype=records_dt)
            c_ids = np.clip(arr["centroid_id"], 0, len(self.centroids) - 1)
            base_sims = centroid_sims[c_ids]
            pq_codes = arr["pq48"]
            m_idx = np.arange(48)
            residual_sims = lut[m_idx, pq_codes].sum(axis=1)
            return base_sims + residual_sims
        else:
            sims = np.empty(n, dtype=np.float32)
            m_idx = np.arange(48)
            for i, row_idx in enumerate(candidate_rows):
                base = int(row_idx) * RECORD_SIZE
                c_id = struct.unpack_from("<i", self.rec_mmap, base + 28)[0]
                c_id = max(0, min(c_id, len(self.centroids) - 1))
                codes = np.frombuffer(self.rec_mmap[base + 32 : base + 80], dtype=np.uint8)
                sims[i] = centroid_sims[c_id] + lut[m_idx, codes].sum()
            return sims

    def search(
        self,
        query: str,
        top_k: int = 10,
        offset: int = 0,
        mode: str = "hybrid",
        group_id: Optional[int] = None,
        candidate_sample_size: int = 50_000,
        dedup: bool = True,
        w_match: float = 0.85,
        w_recency: float = 0.10,
        half_life_days: float = 14.0,
    ) -> List[SearchResult]:
        if self.rec_mmap is None or self.total_records == 0:
            self.last_total_matches = 0
            self.last_has_more = False
            self.last_timing = {"total_ms": 0.0, "embed_ms": 0.0, "scan_ms": 0.0, "csv_ms": 0.0, "cand_count": 0}
            return []

        t0 = time.perf_counter()
        syntax = parse_query_syntax(query)
        pos_query = syntax["clean_pos_text"]
        neg_filters = [n.lower() for n in (syntax["neg_terms"] + syntax["neg_phrases"])]
        pos_phrases = [p.lower() for p in syntax["pos_phrases"]]

        rewritten_q, did_you_mean, splits = self.rewrite_query(pos_query)
        self.last_rewritten = rewritten_q
        self.last_did_you_mean = did_you_mean
        self.last_splits = splits

        q_vec = self.embed_query(rewritten_q) if (mode != "exact" and TORCH_AVAILABLE) else None
        t_emb = time.perf_counter()

        target_eval = offset + top_k
        total_matches = 0

        if mode == "exact":
            cand_rows, lex_scores, total_matches = self.search_lexical_candidates(
                rewritten_q, limit=max(20_000, target_eval * 50)
            )
            if len(cand_rows) == 0:
                t_end = time.perf_counter()
                self.last_timing = {
                    "total_ms": (t_end - t0) * 1000.0,
                    "embed_ms": (t_emb - t0) * 1000.0,
                    "scan_ms": 0.0,
                    "csv_ms": 0.0,
                    "cand_count": 0,
                }
                self.last_total_matches = 0
                self.last_has_more = False
                return []
            sem_scores = np.zeros(len(cand_rows), dtype=np.float32)

        elif mode == "semantic":
            if self.ivf_ready and q_vec is not None:
                centroid_sims = np.dot(self.centroids, q_vec)
                top_cids = np.argsort(-centroid_sims)[:24]
                cand_list = []
                for cid in top_cids:
                    off = int(self.ivf_offsets[cid]["offset"])
                    cnt = int(self.ivf_offsets[cid]["count"])
                    if cnt > 0:
                        total_matches += cnt
                        slice_bytes = self.ivf_post_mmap[off * 4 : (off + cnt) * 4]
                        cand_list.append(np.frombuffer(slice_bytes, dtype=np.uint32))
                if cand_list:
                    cand_rows = np.concatenate(cand_list).astype(np.int64)
                    if len(cand_rows) > candidate_sample_size:
                        cand_rows = cand_rows[:candidate_sample_size]
                else:
                    cand_rows = np.arange(min(self.total_records, candidate_sample_size), dtype=np.int64)
                    total_matches = len(cand_rows)
            else:
                cand_rows = np.arange(min(self.total_records, candidate_sample_size), dtype=np.int64)
                total_matches = len(cand_rows)

            sem_scores = self.compute_pq48_similarities(q_vec, cand_rows) if q_vec is not None else np.zeros(len(cand_rows), dtype=np.float32)
            lex_scores = np.zeros(len(cand_rows), dtype=np.float32)

        else:  # hybrid
            lex_cands, lex_s, lex_total = self.search_lexical_candidates(
                rewritten_q, limit=max(5000, target_eval * 50)
            )
            sem_total = 0
            if self.ivf_ready and q_vec is not None:
                centroid_sims = np.dot(self.centroids, q_vec)
                top_cids = np.argsort(-centroid_sims)[:16]
                ivf_cands = []
                for cid in top_cids:
                    off = int(self.ivf_offsets[cid]["offset"])
                    cnt = int(self.ivf_offsets[cid]["count"])
                    if cnt > 0:
                        sem_total += cnt
                        slice_bytes = self.ivf_post_mmap[off * 4 : (off + cnt) * 4]
                        ivf_cands.append(np.frombuffer(slice_bytes, dtype=np.uint32))
                sem_pool = np.concatenate(ivf_cands).astype(np.int64) if ivf_cands else np.empty(0, dtype=np.int64)
            else:
                sem_pool = np.arange(min(self.total_records, 5000), dtype=np.int64)
                sem_total = len(sem_pool)

            if len(lex_cands) > 0 and len(sem_pool) > 0:
                cand_rows = np.unique(np.concatenate([lex_cands, sem_pool[:3000]]))
                lex_dict = {int(r): float(s) for r, s in zip(lex_cands, lex_s)}
                lex_scores = np.array([lex_dict.get(int(r), 0.0) for r in cand_rows], dtype=np.float32)
                total_matches = max(lex_total, sem_total, len(cand_rows))
            elif len(lex_cands) > 0:
                cand_rows = lex_cands
                lex_scores = lex_s
                total_matches = lex_total
            elif len(sem_pool) > 0:
                cand_rows = sem_pool[:candidate_sample_size]
                lex_scores = np.zeros(len(cand_rows), dtype=np.float32)
                total_matches = sem_total
            else:
                cand_rows = np.arange(min(self.total_records, 5000), dtype=np.int64)
                lex_scores = np.zeros(len(cand_rows), dtype=np.float32)
                total_matches = len(cand_rows)

            sem_scores = self.compute_pq48_similarities(q_vec, cand_rows) if q_vec is not None else np.zeros(len(cand_rows), dtype=np.float32)

        t_scan = time.perf_counter()

        sem_scores = np.clip(sem_scores, 0.0, 1.0)
        if mode == "hybrid":
            final_scores = (0.50 * lex_scores) + (0.50 * sem_scores)
        elif mode == "exact":
            final_scores = lex_scores
        else:
            final_scores = sem_scores

        top_indices = np.argsort(-final_scores)[: max(target_eval * 50, 1000)]
        seen_fingerprints = set()
        evaluated = []

        # Collect candidate metadata in batches to minimize provider round-trips
        fetch_batch_size = min(64, max(target_eval * 2, 16))
        pos = 0
        while pos < len(top_indices) and len(evaluated) < target_eval:
            meta_batch = []
            while pos < len(top_indices) and len(meta_batch) < fetch_batch_size:
                idx = top_indices[pos]
                pos += 1
                row_idx = int(cand_rows[idx])
                base = row_idx * RECORD_SIZE
                mid, gid, msg_id, ts, _, _, storage_off, storage_len, _ = RECORD_STRUCT.unpack(
                    self.rec_mmap[base : base + RECORD_SIZE]
                )
                if group_id is not None and gid != group_id:
                    continue
                meta_batch.append((idx, row_idx, mid, gid, msg_id, ts, storage_off, storage_len))

            if not meta_batch:
                continue

            mids = [m[2] for m in meta_batch]
            hints = [(m[6], m[7]) for m in meta_batch]
            fetched_msgs = self.provider.get_messages_with_hints(mids, hints)

            for (idx, row_idx, mid, gid, msg_id, ts, storage_off, _), msg in zip(meta_batch, fetched_msgs):
                if msg is None or not msg.content:
                    continue

                content = msg.content.strip()
                content_lower = content.lower()

                if any(neg in content_lower for neg in neg_filters):
                    continue
                if any(phrase not in content_lower for phrase in pos_phrases):
                    continue

                if dedup:
                    fp = normalize_text_for_dedup(content)
                    if not fp or fp in seen_fingerprints:
                        continue
                    seen_fingerprints.add(fp)

                evaluated.append(
                    (
                        final_scores[idx],
                        sem_scores[idx],
                        lex_scores[idx],
                        row_idx,
                        mid,
                        gid,
                        msg_id,
                        ts,
                        msg,
                        storage_off,
                    )
                )
                if len(evaluated) >= target_eval:
                    break

        page_evaluated = evaluated[offset : offset + top_k]
        self.last_total_matches = max(total_matches, len(evaluated)) if group_id is None else len(evaluated)
        self.last_has_more = (
            (len(evaluated) == target_eval and len(top_indices) > len(evaluated))
            or (len(evaluated) > offset + len(page_evaluated))
        )

        results: List[SearchResult] = []
        ref_ts = self.dataset_latest_ts
        half_life_sec = max(1.0, half_life_days) * 86400.0
        for item in page_evaluated:
            score, sem_s, lex_s, _, mid, gid, msg_id, ts, msg, storage_off = item
            date_str = (
                datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                if ts > 0
                else msg.formatted_date()
            )
            delta_sec = max(0, ref_ts - ts) if ts > 0 else 0
            rec_score = float(1.0 / (1.0 + (delta_sec / half_life_sec))) if ts > 0 else 0.5

            results.append(
                SearchResult(
                    mid=mid,
                    group_id=gid,
                    group_name=msg.group_name or f"Group {gid}",
                    message_id=msg_id,
                    date=date_str,
                    similarity=float(score),
                    semantic_score=float(sem_s),
                    lexical_score=float(lex_s),
                    recency_score=round(rec_score, 4),
                    context_score=0.0,
                    mode=mode,
                    source_url=msg.source_url,
                    content=msg.content,
                    context_snippet="",
                    storage_offset=storage_off,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        t_end = time.perf_counter()
        self.last_timing = {
            "total_ms": (t_end - t0) * 1000.0,
            "embed_ms": (t_emb - t0) * 1000.0,
            "scan_ms": (t_scan - t_emb) * 1000.0,
            "csv_ms": (t_end - t_scan) * 1000.0,
            "cand_count": len(cand_rows),
        }
        return results

    def close(self) -> None:
        for attr in ("rec_mmap", "f_rec", "lex_mmap", "f_lex", "post_mmap", "f_post", "ivf_post_mmap", "f_ivf_post"):
            handle = getattr(self, attr, None)
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        if self.provider is not None:
            self.provider.close()
