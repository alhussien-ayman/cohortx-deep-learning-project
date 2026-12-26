"""Section-level diagnostics for supervised BART and RAFT validation predictions."""

from collections import Counter
import re
import unicodedata

import pandas as pd
from rouge_score.rouge_scorer import RougeScorer

from arch_a.eligibility.models.metric import split_criteria


def criterion_lines(text: str) -> list[str]:
    """Normalize list formatting while preserving numbers, comparison signs and negation."""
    lines = []
    for raw in unicodedata.normalize("NFKC", text).casefold().splitlines():
        line = re.sub(r"^(?:[-*•]|\d+\\?[.)])\s+", "", raw.strip())
        line = " ".join(line.strip(" .;").split())
        if line:
            lines.append(line)
    return lines


def cross_section_metrics(text: str) -> dict[str, float]:
    """Measure repeated lines between sections without changing the competition scorer."""
    parts = [[], []]
    side = 0
    for line in text.splitlines():
        heading = re.fullmatch(r"\s*[*•-]?\s*(inclusion|exclusion)\s+criteria\s*:?\s*", line, re.I)
        if heading:
            side = int(heading[1].lower() == "exclusion")
        else:
            parts[side].append(line)
    inc, exc = (criterion_lines("\n".join(part)) for part in parts)
    shared = set(inc) & set(exc)
    return {
        "cross_shared": float(bool(shared)),
        "cross_identical": float(bool(inc) and inc == exc),
        "cross_jaccard": len(shared) / max(1, len(set(inc) | set(exc))),
    }


def _number_f1(prediction: str, reference: str) -> float:
    """Compare numeric mentions with multiplicity. Units and inequalities are ignored."""
    pattern = r"\d+(?:\.\d+)?"
    predicted = Counter(re.findall(pattern, prediction))
    expected = Counter(re.findall(pattern, reference))
    total = sum(predicted.values()) + sum(expected.values())
    return 2 * sum((predicted & expected).values()) / total if total else float("nan")


def _repetition(text: str) -> float:
    """Fraction of word four-grams that repeat an earlier four-gram in this section."""
    words = re.findall(r"\w+", text.lower())
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


class SectionMetrics:
    """Score inclusion and exclusion independently, sharing one optional BERTScore model."""

    def __init__(self, *, model: str | None, layer: int, batch_size: int, device: str):
        self.rouge = RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        self.batch_size = batch_size
        self.bert = None
        if model:
            from bert_score import BERTScorer

            self.bert = BERTScorer(model_type=model, num_layers=layer, device=device)
            # BiomedBERT's tokenizer may advertise an unlimited context.
            self.bert._tokenizer.model_max_length = 512

    def score(self, predictions: pd.Series, references: pd.Series) -> pd.DataFrame:
        """Return metrics aligned by PMCID with explicit scores for missing sections."""
        if not predictions.index.is_unique or not predictions.index.equals(references.index):
            raise ValueError("Predictions and references must have identical unique PMCID indices.")
        rows, pending = [], []
        for text, reference in zip(predictions, references, strict=True):
            row = {"length_ratio": len(text.split()) / max(1, len(reference.split()))}
            row.update(cross_section_metrics(text))
            for key, pred, ref in zip(("incl", "excl"), split_criteria(text), split_criteria(reference)):
                row[key + "_empty"] = float(not pred)
                row[key + "_repeat4"] = _repetition(pred)
                row[key + "_number_f1"] = _number_f1(pred, ref)
                if pred and ref:
                    scores = self.rouge.score(ref, pred)
                    for metric, score in scores.items():
                        row[f"{key}_{metric}"] = score.fmeasure
                    if self.bert is not None:
                        pending.append((row, key, pred, ref))
                else:
                    for metric in ("rouge1", "rougeL"):
                        row[f"{key}_{metric}"] = float(pred == ref)
                    if self.bert is not None:
                        row[key + "_bertscore"] = float(pred == ref)
            rows.append(row)
        if pending:
            _, _, f1 = self.bert.score([p for _, _, p, _ in pending], [r for _, _, _, r in pending],
                                       batch_size=self.batch_size)
            for (row, key, _, _), score in zip(pending, f1.tolist(), strict=True):
                row[key + "_bertscore"] = score
        return pd.DataFrame(rows, index=predictions.index)


def evaluate_systems(results: pd.DataFrame, systems: dict[str, str], *, device: str,
                     model: str | None, layer: int, batch_size: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add diagnostics to a table with existing FM3S values and return mean scores by system."""
    metrics = SectionMetrics(model=model, layer=layer, batch_size=batch_size, device=device)
    summary = {}
    for name, prefix in systems.items():
        scores = metrics.score(results[prefix + "prediction"], results["reference"])
        results = results.join(scores.add_prefix(prefix))
        summary[name] = {"fm3s": results[prefix + "fm3s"].mean(), **scores.mean().to_dict()}
    return results, pd.DataFrame(summary)
