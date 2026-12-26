"""Validate prepared hybrid inputs for BART and RAFT."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from shared.data import read_jsonl


@dataclass(frozen=True)
class RetrievedInput:
    """Prepared BART text and optional PubMed External trial metadata for screening only."""

    pmcid: str
    source: str
    token_count: int
    nct_ids: tuple[str, ...] = ()
    overlaps_cohortx: bool = False

    def encode(self, tokenizer: Callable) -> dict:
        """Check the training or checkpoint tokenizer against the preparation tokenizer."""
        encoded = tokenizer(self.source, truncation=False, verbose=False)
        if len(encoded["input_ids"]) != self.token_count:
            raise ValueError(f"Retrieved input token count mismatch for PMC{self.pmcid}")
        return encoded


def load_retrieved_inputs(
    path: Path, folds: dict[str, int], *, fold: int, top_k: int, structure_weight: float,
    max_tokens: int, prefix: str, pubmed_external_ids: set[str] | None = None,
) -> dict[str, RetrievedInput]:
    """Validate the fold and packing settings before using the prepared sources."""
    expected = {
        "method": "hybrid_structure", "validation_fold": fold, "top_k": top_k,
        "structure_weight": structure_weight, "max_tokens": max_tokens,
    }
    if fold not in folds.values():
        raise ValueError(f"Unknown validation fold {fold}")
    expected_ids = set(folds) if pubmed_external_ids is None else pubmed_external_ids
    if pubmed_external_ids is not None:
        expected["dataset"] = "pubmed_external"
        if pubmed_external_ids & folds.keys():
            raise ValueError("PubMed External contains a CohortX PMCID")
    inputs = {}
    for row in read_jsonl(path):
        pmcid = row.get("pmcid")
        if pmcid not in expected_ids or pmcid in inputs:
            raise ValueError(f"Unknown or duplicate PMCID {pmcid} in {path}")
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f"PMC{pmcid}: expected {key}={value} in {path}. Regenerate inputs.")
        if row.get("article_fold") != folds.get(pmcid):
            raise ValueError(f"Incorrect article_fold for PMC{pmcid}")
        source, count = row.get("source"), row.get("token_count")
        if not isinstance(source, str) or not source.startswith(prefix) or not source[len(prefix):].strip():
            raise ValueError(f"Empty source or incorrect prefix for PMC{pmcid}")
        if type(count) is not int or not 0 < count <= max_tokens:
            raise ValueError(f"Invalid token count for PMC{pmcid}: {count}")
        if pubmed_external_ids is None:
            inputs[pmcid] = RetrievedInput(pmcid, source, count)
        else:
            trials, overlap = row.get("nct_ids"), row.get("overlaps_cohortx")
            if (not isinstance(trials, list) or not all(isinstance(t, str) for t in trials)
                    or not isinstance(overlap, bool)):
                raise ValueError(f"Missing or invalid PubMed External trial metadata for PMC{pmcid}")
            inputs[pmcid] = RetrievedInput(pmcid, source, count, tuple(trials), overlap)
    missing = expected_ids - inputs.keys()
    if missing:
        raise ValueError(f"Missing retrieved inputs for {sorted(missing)}")
    return inputs
