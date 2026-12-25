"""5-fold scores for the study type and age baselines, next to constant answers.

Usage (from the repo root, after scripts/prepare_data.py):
    python -m arch_a.evaluate_baselines

Writes data/arch_a/study_type_age_oof.csv, one row per training article, for error analysis.
The age rules were developed on folds 1-4, so fold 0 is the fairer check for them.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, f1_score

from arch_a.age.rules import predict_ages
from arch_a.study_type.model import article_text, build_model
from shared.data import DATA_DIR, load_articles, load_folds, load_labels, load_sentences
from shared.postprocess import to_submission_row
from shared.schema import Prediction

FIELDS = ("study_type", "minimum_age", "maximum_age")
CONSTANT = {"study_type": "INTERVENTIONAL", "minimum_age": "18 Years", "maximum_age": ""}
OUTPUT = DATA_DIR / "arch_a" / "study_type_age_oof.csv"


def age_score(prediction: str, gold: str) -> float:
    """Number overlap, as in the official scorer. It ignores units; two blanks score 1."""
    a, b = (set(map(float, re.findall(r"\d+(?:\.\d+)?", v))) for v in (prediction, gold))
    return len(a & b) / max(len(a), len(b)) if a or b else 1.0


def field_scores(field: str, predictions, gold) -> np.ndarray:
    score = age_score if field.endswith("_age") else (lambda p, g: float(p == g))
    return np.array([score(p, g) for p, g in zip(predictions, gold)])


def predict_study_types(texts: np.ndarray, labels: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Predict each fold with a model that never saw it."""
    def run(held_out: np.ndarray) -> np.ndarray:
        return build_model().fit(texts[~held_out], labels[~held_out]).predict(texts[held_out])

    masks = [folds == fold for fold in np.unique(folds)]
    # Leave half of the CPU free. The folds are independent, so the results do not change.
    jobs = min(len(masks), max(1, (os.cpu_count() or 2) // 2))
    out = np.empty(len(labels), dtype=object)
    for held_out, predictions in zip(masks, Parallel(n_jobs=jobs)(delayed(run)(m) for m in masks)):
        out[held_out] = predictions
    return out


def main() -> None:
    train = load_labels("Train")
    articles, sentences = load_articles(), load_sentences()
    ids = train["pmcids"]
    folds = ids.map(load_folds()).to_numpy()

    texts = np.array([article_text(articles[p]) for p in ids], dtype=object)
    study_types = predict_study_types(texts, train["study_type"].to_numpy(dtype=object), folds)
    rows = []
    for pmcid, study_type in zip(ids, study_types):
        minimum, maximum, evidence = predict_ages(articles[pmcid], sentences.get(pmcid, []))
        # Score exactly what would be submitted.
        row = to_submission_row(Prediction(pmcid, study_type=study_type,
                                           minimum_age=minimum, maximum_age=maximum))
        text = {s.sid: s.text for s in sentences.get(pmcid, [])}
        rows.append({f: row[f] for f in FIELDS}
                    | {f"{f}_evidence": text.get(evidence.get(f), "") for f in FIELDS[1:]})
    result = pd.DataFrame(rows)
    result.insert(0, "pmcids", ids)
    result.insert(1, "fold", folds)

    table = {}
    for field in FIELDS:
        gold = train[field]
        result[f"{field}_gold"] = gold
        result[f"{field}_score"] = field_scores(field, result[field], gold)
        for name, values in (("constant", field_scores(field, [CONSTANT[field]] * len(gold), gold)),
                             ("baseline", result[f"{field}_score"].to_numpy())):
            table[field, name] = ({f"fold {k}": values[folds == k].mean() for k in np.unique(folds)}
                                  | {"all": values.mean()})
    print(pd.DataFrame(table).T.round(3).to_string())

    gold = train["study_type"]
    print(f"\nStudy type macro-F1: {f1_score(gold, result['study_type'], average='macro'):.3f}")
    names = ["INTERVENTIONAL", "OBSERVATIONAL"]
    print(pd.DataFrame(confusion_matrix(gold, result["study_type"], labels=names),
                       index=[f"gold {n}" for n in names], columns=names).to_string())

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"\nPredictions saved to {OUTPUT}")


if __name__ == "__main__":
    main()
