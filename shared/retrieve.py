"""Step 3 - Find the passages of an article that are relevant to a field.

Hybrid retrieval, the same recipe as TrialGPT (Jin et al., Nature Communications
2024), which combines a lexical and a semantic retriever:

  * BM25 (Robertson & Zaragoza, 2009) - exact words: "exclusion criteria",
    "aged", "were excluded". IDF is learned on training passages only.
  * MedCPT (Jin et al., Bioinformatics 2023) - meaning: a query encoder and an
    article encoder trained on 255M PubMed search-log pairs. Passages are
    encoded as [heading, text], the same [title, abstract] format MedCPT
    was trained on.
  * Reciprocal Rank Fusion (Cormack et al., SIGIR 2009) merges all rankings
    (every query x every retriever) without any tuning: score = sum 1/(60 + rank).

Each field has several short search-style queries (FIELD_QUERIES). Both
architectures call the same function, so they see the same passages.

Usage:
    from shared.retrieve import Retriever
    retriever = Retriever.load()                     # BM25 statistics from data/original/
    top = retriever.retrieve(passages, field="eligibility", k=20)
    for r in top: print(r.score, r.passage.section_type, r.passage.text)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from shared.data import ORIGINAL_DIR
from shared.schema import Passage, RetrievedPassage

BM25_STATS_PATH = ORIGINAL_DIR / "bm25_stats.json"
EMBED_CACHE_DIR = ORIGINAL_DIR / "cache" / "medcpt"

QUERY_ENCODER = "ncbi/MedCPT-Query-Encoder"
ARTICLE_ENCODER = "ncbi/MedCPT-Article-Encoder"
ARTICLE_MAX_TOKENS = 512
RRF_K = 60

# Short, search-style queries per field (MedCPT was trained on PubMed searches).
FIELD_QUERIES: dict[str, list[str]] = {
    "eligibility": [
        "inclusion criteria",
        "exclusion criteria",
        "patients were eligible if",
        "patients were excluded if",
        "eligibility criteria for study participants",
    ],
    "age": [
        "patients aged 18 years or older",
        "age range of eligible participants in years",
        "children aged between",
    ],
    "sex": [
        "only male patients",
        "only female patients women",
        "men and women were enrolled",
    ],
    "conditions": [
        "patients diagnosed with disease",
        "study population with the condition",
    ],
    "study_type": [
        "randomized controlled trial",
        "retrospective observational cohort study",
        "study design",
    ],
}
# TODO: Remove words like "than", "at"
_STOPWORDS = set("""
a an and are as at be been but by for from had has have he her his i if in into is it its
of on or our she so such than that the their them then there these they this those to was
we were which while who will with within would also all any can may most other some
""".split())
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*|[≥≤<>]")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens without stopwords; light plural/suffix normalisation."""
    tokens = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in _STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"): # TODO: "s" is a valid sufix in biomedical terms like: diabetes
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


# --------------------------------------------------------------------------- #
# BM25 with corpus-level statistics
# --------------------------------------------------------------------------- #
def bm25_stats_path(validation_fold: Optional[int] = None) -> Path:
    """Use full training statistics for inference or exclude one validation fold."""
    if validation_fold is None:
        return BM25_STATS_PATH
    return BM25_STATS_PATH.with_name(f"bm25_stats_fold_{validation_fold}.json")


class BM25:
    def __init__(self, df: dict[str, int], n_docs: int, avgdl: float,
                 k1: float = 1.2, b: float = 0.75):
        self.df, self.n_docs, self.avgdl, self.k1, self.b = df, n_docs, avgdl, k1, b

    @classmethod
    def fit(cls, texts: Iterable[str]) -> "BM25":
        df: Counter = Counter()
        n_docs, total_len = 0, 0
        for text in texts:
            tokens = tokenize(text)
            df.update(set(tokens))
            n_docs += 1
            total_len += len(tokens)
        return cls(dict(df), n_docs, total_len / max(n_docs, 1))

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def scores(self, query: str, docs: list[str]) -> np.ndarray:
        q_terms = tokenize(query)
        out = np.zeros(len(docs))
        for i, doc in enumerate(docs):
            tf = Counter(tokenize(doc))
            dl = sum(tf.values())
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            out[i] = sum(self.idf(t) * tf[t] * (self.k1 + 1) / (tf[t] + norm)
                         for t in q_terms if t in tf)
        return out

    def save(self, path: Path = BM25_STATS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"df": self.df, "n_docs": self.n_docs, "avgdl": self.avgdl}))

    @classmethod
    def load(cls, path: Path = BM25_STATS_PATH) -> "BM25":
        d = json.loads(path.read_text())
        return cls(d["df"], d["n_docs"], d["avgdl"])


# --------------------------------------------------------------------------- #
# MedCPT dense encoders (loaded lazily, embeddings cached per article)
# --------------------------------------------------------------------------- #
class MedCPT:
    # External datasets can keep their embeddings beside their own articles.
    cache_dir: Path | None = None

    def __init__(self, device: Optional[str] = None, batch_size: int = 32):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.q_tok = AutoTokenizer.from_pretrained(QUERY_ENCODER)
        self.q_model = AutoModel.from_pretrained(QUERY_ENCODER).to(self.device).eval()
        self.a_tok = AutoTokenizer.from_pretrained(ARTICLE_ENCODER)
        self.a_model = AutoModel.from_pretrained(ARTICLE_ENCODER).to(self.device).eval()

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            enc = self.q_tok(queries, truncation=True, padding=True,
                             max_length=64, return_tensors="pt").to(self.device)
            return self.q_model(**enc).last_hidden_state[:, 0, :].cpu().numpy()

    @staticmethod
    def passage_pair(passage: Passage) -> list[str]:
        """Exact heading and text supplied to the article encoder."""
        return [" / ".join(passage.heading_path) or passage.heading, passage.text]

    def encode_passages(self, passages: list[Passage]) -> np.ndarray:
        pairs = [self.passage_pair(p) for p in passages]
        chunks = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                enc = self.a_tok(pairs[i:i + self.batch_size], truncation=True, padding=True,
                                 max_length=ARTICLE_MAX_TOKENS, return_tensors="pt").to(self.device)
                chunks.append(self.a_model(**enc).last_hidden_state[:, 0, :].cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, 768), dtype=np.float32)

    def _cache_path(self, passages: list[Passage]) -> Path:
        """An ordered subset has its own cache, even when its row count is unchanged."""
        config = self.a_model.config
        identity = [ARTICLE_ENCODER, config.name_or_path, getattr(config, "_commit_hash", None),
                    self.a_tok.name_or_path, ARTICLE_MAX_TOKENS, "cls",
                    [self.passage_pair(p) for p in passages]]
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        return (self.cache_dir or EMBED_CACHE_DIR) / f"{passages[0].pmcid}-{digest}.npy"

    def passage_embeddings(self, passages: list[Passage], use_cache: bool = True) -> np.ndarray:
        """Return embeddings in the order requested, ignoring legacy PMCID-only caches."""
        if not passages:
            return np.zeros((0, 768), dtype=np.float32)
        if not use_cache:
            return self.encode_passages(passages).astype(np.float32)
        cache = self._cache_path(passages)
        if cache.exists():
            emb = np.load(cache)
            if emb.shape == (len(passages), self.a_model.config.hidden_size):
                return emb
        emb = self.encode_passages(passages).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
        return emb


# --------------------------------------------------------------------------- #
# Hybrid retriever
# --------------------------------------------------------------------------- #
def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion of several rankings (lists of item indices, best first)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    def __init__(self, bm25: BM25, use_dense: bool = True, device: Optional[str] = None):
        self.bm25 = bm25
        self.use_dense = use_dense
        self.device = device
        self._medcpt: Optional[MedCPT] = None

    @classmethod
    def load(cls, use_dense: bool = True, device: Optional[str] = None,
             validation_fold: Optional[int] = None) -> "Retriever":
        """Pass the held-out fold during validation. Omit it for final inference."""
        return cls(BM25.load(bm25_stats_path(validation_fold)), use_dense=use_dense, device=device)

    @property
    def medcpt(self) -> MedCPT:
        if self._medcpt is None:
            self._medcpt = MedCPT(device=self.device)
        return self._medcpt

    def retrieve(
        self,
        passages: list[Passage],
        field: Optional[str] = None,
        queries: Optional[list[str]] = None,
        k: int = 20,
        section_types: Optional[set[str]] = None,
    ) -> list[RetrievedPassage]:
        """Top-k passages of ONE article for a field (or for custom queries)."""
        queries = queries or FIELD_QUERIES[field]
        candidates = [p for p in passages if not section_types or p.section_type in section_types]
        if not candidates:
            return []
        texts = [p.text for p in candidates]

        rankings: list[list[int]] = []
        bm25_best: dict[int, int] = {}
        for q in queries:
            scores = self.bm25.scores(q, texts)
            order = [int(i) for i in np.argsort(-scores) if scores[i] > 0]
            rankings.append(order)
            for r, i in enumerate(order):
                bm25_best[i] = min(bm25_best.get(i, r), r)

        dense_best: dict[int, int] = {}
        if self.use_dense:
            p_emb = self.medcpt.passage_embeddings(candidates)
            q_emb = self.medcpt.encode_queries(queries)
            sims = q_emb @ p_emb.T                    # MedCPT uses the inner product
            for row in sims:
                order = [int(i) for i in np.argsort(-row)]
                rankings.append(order)
                for r, i in enumerate(order):
                    dense_best[i] = min(dense_best.get(i, r), r)

        fused = rrf_fuse(rankings)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [RetrievedPassage(candidates[i], fused[i], bm25_best.get(i), dense_best.get(i))
                for i in top]
