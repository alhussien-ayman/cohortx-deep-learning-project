"""Architecture A: study type, minimum age and maximum age of one article.

    from arch_a.pipeline import predict
    predict("data/PMC_NXML_Archives/PMC10011737.nxml")      # shared.schema.Prediction

    python -m arch_a.pipeline article.nxml                  # the same as JSON

Conditions, sex and eligibility are left empty until their models are added.
Needs the models saved by `python -m arch_a.train_final`. Works offline, with or without a GPU.

Two versions:
    official   original Kaggle data only: PubMedBERT + TF-IDF, and age rules before PubMedBERT
    both       experiment with external data, PubMedBERT only. Not allowed in the competition.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, logging

from arch_a.age.rules import DEFAULT_MAXIMUM, DEFAULT_MINIMUM, predict_ages
from arch_a.inputs import age_candidates, article_head, design_passages, encode_age, encode_study
from arch_a.study_type.model import article_text
from shared.data import ROOT
from shared.parse import parse_nxml
from shared.retrieve import BM25, Retriever
from shared.schema import Prediction
from shared.segment import make_passages, split_sentences

MODELS_DIR = ROOT / "models" / "arch_a"
SEEDS = (42, 43, 44)
AGE_FIELDS = ("minimum_age", "maximum_age")
AGE_DEFAULTS = (DEFAULT_MINIMUM, DEFAULT_MAXIMUM)


@dataclass(frozen=True)
class Version:
    simple_methods: bool                  # TF-IDF for study type, rules for ages
    study_threshold: float                # OBSERVATIONAL from this probability
    age_thresholds: tuple[float, float]   # minimum, maximum


# Thresholds chosen on folds 1-4, see RESULTS.md
VERSIONS = {"official": Version(True, 0.45, (0.75, 0.35)),
            "both": Version(False, 0.50, (0.50, 0.60))}


def choose_age(candidates: list[dict], probabilities: np.ndarray, threshold: float,
               default: str) -> tuple[str, Optional[int]]:
    """Answer and Sentence.sid of the best candidate, or the default below the threshold."""
    if len(candidates):
        best = int(np.argmax(probabilities))
        if probabilities[best] >= threshold:
            return candidates[best]["answer"], candidates[best]["sid"]
    return default, None


class Pipeline:
    def __init__(self, version: str = "official", folder: Optional[Path] = None, device: Optional[str] = None):
        self.version = VERSIONS[version]
        folder = Path(folder or MODELS_DIR / version)
        if not folder.is_dir():
            raise FileNotFoundError(f"No models in {folder}. Run: python -m arch_a.train_final --version {version}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer")
        self.collate = DataCollatorWithPadding(self.tokenizer)
        self.retriever = Retriever(BM25.load(folder / "bm25_stats.json"), use_dense=False)
        self.tfidf = joblib.load(folder / "tfidf.joblib") if self.version.simple_methods else None
        self.study_models, self.age_models = ([self._load(folder / f"{name}_{s}") for s in SEEDS]
                                              for name in ("study_type", "age"))

    def _load(self, path: Path):
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        return AutoModelForSequenceClassification.from_pretrained(path, dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def _probabilities(self, models: list, inputs: list[dict], activation) -> np.ndarray:
        """Mean probability of the three seeds, one row per input."""
        out = []
        for start in range(0, len(inputs), 16):
            batch = self.collate(inputs[start:start + 16]).to(self.device)
            out.append(torch.stack([activation(m(**batch).logits.float()) for m in models]).mean(0).cpu())
        return torch.cat(out).numpy()

    def predict(self, nxml_path: str | Path) -> Prediction:
        article = parse_nxml(nxml_path)
        sentences = split_sentences(article)
        passages = make_passages(article, sentences)
        evidence: dict[str, list[int]] = {}

        # Study type
        design, pids = design_passages(self.retriever, passages)
        inputs = [encode_study(self.tokenizer, article_head(article), design)]
        observational = self._probabilities(self.study_models, inputs, lambda x: x.softmax(-1))[0, 1]
        if self.tfidf is not None:
            observational = (observational + self.tfidf.predict_proba([article_text(article)])[0, 1]) / 2
        study_type = "OBSERVATIONAL" if observational >= self.version.study_threshold else "INTERVENTIONAL"
        if pids:
            evidence["study_type"] = pids

        # Ages
        candidates = age_candidates(article, sentences)
        scores = (self._probabilities(self.age_models, [encode_age(self.tokenizer, c) for c in candidates], torch.sigmoid)
                  if candidates else np.zeros((0, 2)))
        *rule_ages, rule_evidence = predict_ages(article, sentences) if self.version.simple_methods else ("", "", {})
        ages = []
        for side, field in enumerate(AGE_FIELDS):
            if field in rule_evidence:
                age, sid = rule_ages[side], rule_evidence[field]
            else:
                age, sid = choose_age(candidates, scores[:, side], self.version.age_thresholds[side], AGE_DEFAULTS[side])
            ages.append(age)
            if sid is not None:
                evidence[field] = [p.pid for p in passages if sid in p.sentence_ids]
        return Prediction(article.pmcid, study_type=study_type, minimum_age=ages[0], maximum_age=ages[1], evidence=evidence)


@lru_cache(maxsize=1)
def load(version: str = "official") -> Pipeline:
    """The models stay in memory between calls."""
    return Pipeline(version)


def predict(nxml_path: str | Path, version: str = "official") -> Prediction:
    return load(version).predict(nxml_path)


if __name__ == "__main__":
    logging.disable_progress_bar()
    ap = argparse.ArgumentParser()
    ap.add_argument("nxml_path")
    ap.add_argument("--version", choices=VERSIONS, default="official")
    args = ap.parse_args()
    print(json.dumps(predict(args.nxml_path, args.version).to_dict(), indent=2, ensure_ascii=False))
