"""The official CohortX similarity for `conditions` and `sex`, with an embedding cache.

The official scorer (github.com/csisc/CohortX, CohortX_Task_1.ipynb) scores
`conditions`, `study_type` and `sex` with the same function:

    1. embed every string with BioBERT-STS
       (pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb), L2-normalised
    2. cosine-similarity matrix  gold x predicted
    3. greedy matching: take the highest pair, remove its row and column, repeat
    4. divide the sum by max(len(gold), len(predicted))

`list_similarity` below is that function, unchanged, except that the
embeddings come from a cache: decoding (MBR) and tuning call it many
thousands of times on the same few thousand strings.

If `sentence-transformers` is installed (Kaggle), it is used exactly as the
scorer uses it. Otherwise the same checkpoint is run through plain
`transformers` with mean pooling, which is that model's pooling setting.
"""
from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence

import numpy as np

SCORER_MODEL = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"


class Embedder:
    """Normalised sentence embeddings with a per-string cache."""

    def __init__(self, model_name: str = SCORER_MODEL, device: Optional[str] = None,
                 batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache: dict[str, np.ndarray] = {}
        try:
            # ARCH_A_NO_ST=1 skips sentence-transformers (a broken install can
            # crash the interpreter on import, which no except can catch).
            if os.environ.get("ARCH_A_NO_ST") == "1":
                raise ImportError("sentence-transformers disabled by ARCH_A_NO_ST")
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(model_name, device=device)
            self._encode = self._encode_st
        except Exception:                     # missing or broken install
            import torch
            from transformers import AutoModel, AutoTokenizer
            self._torch = torch
            self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tok = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModel.from_pretrained(model_name).to(self._device).eval()
            self._encode = self._encode_hf

    def _encode_st(self, texts: list[str]) -> np.ndarray:
        return self._st.encode(texts, batch_size=self.batch_size,
                               normalize_embeddings=True, show_progress_bar=False)

    def _encode_hf(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self._tok(texts[i:i + self.batch_size], padding=True, truncation=True,
                                max_length=128, return_tensors="pt").to(self._device)
                hidden = self._model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, dim=-1)
                out.append(emb.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), dtype=np.float32)

    def add(self, texts: Iterable[str]) -> None:
        """Embed the strings that are not cached yet (one batched call)."""
        new = sorted({t for t in texts if t not in self.cache})
        if new:
            for t, e in zip(new, self._encode(new)):
                self.cache[t] = np.asarray(e, dtype=np.float32)

    def matrix(self, texts: Sequence[str]) -> np.ndarray:
        self.add(texts)
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 768))


def list_similarity(gold: Sequence[str], pred: Sequence[str], emb: Embedder) -> float:
    """Official greedy-matching similarity between two lists of strings."""
    if not gold or not pred:
        return 0.0
    sim = emb.matrix(list(gold)) @ emb.matrix(list(pred)).T
    q = max(sim.shape)
    total = 0.0
    while sim.size > 0 and sim.shape[0] > 0 and sim.shape[1] > 0:
        r, c = np.unravel_index(np.argmax(sim), sim.shape)
        total += sim[r, c]
        sim = np.delete(np.delete(sim, r, axis=0), c, axis=1)
    return float(total / q)


def label_similarity(gold: str, pred: str, emb: Embedder) -> float:
    """`sex` / `study_type`: the same function on one-item lists."""
    return list_similarity([str(gold)], [str(pred)], emb)
