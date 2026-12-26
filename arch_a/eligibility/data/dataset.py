"""Build the supervised and RAFT splits from the same fold-specific inputs."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from arch_a.eligibility.data import COHORTX_DIR, PUBMED_EXTERNAL_DIR
from arch_a.eligibility.data.pubmed_external import PubMedExternal
from arch_a.eligibility.data.inputs import RetrievedInput, load_retrieved_inputs
from arch_a.eligibility.models.metric import split_criteria
from shared.data import read_jsonl


@dataclass(frozen=True)
class Example:
    """One article and its reference. Generation receives only the source."""

    pmcid: str
    dataset: str
    source: str
    reference: str


@dataclass
class Dataset:
    """Scoring includes all validation papers, even when a label exceeds the loss limit."""

    train: list[Example]
    validation: list[Example]
    train_pairs: dict[str, dict]
    val_pairs: dict[str, dict]


def training_exclusions(path: Path, train_ids: set[str]) -> set[str]:
    """Reject duplicate, unknown or held-out IDs in the reviewed CohortX list."""
    excluded = set()
    for row in read_jsonl(path):
        pmcid = row["pmcid"]
        if row["dataset"] != "CohortX" or pmcid not in train_ids or pmcid in excluded:
            raise ValueError(f"Invalid training exclusion for PMC{pmcid} in {path}")
        excluded.add(pmcid)
    if not excluded:
        raise ValueError(f"Empty training exclusion list in {path}")
    return excluded


def load_dataset(
    tokenizer: Callable, *, fold: int, top_k: int, structure_weight: float,
    prefix: str, max_source: int, max_target: int, external_exclude: set[str], include_pubmed_external: bool = True,
) -> Dataset:
    """Apply the reviewed training exclusions and optionally add screened PubMed papers."""
    rows = list(read_jsonl(COHORTX_DIR / "labels.jsonl"))
    folds = {row["pmcid"]: row["fold"] for row in rows}
    labels = {row["pmcid"]: row["eligibility_criteria"] for row in rows}
    if fold not in folds.values() or len(folds) != len(rows):
        raise ValueError("Check the validation fold and CohortX IDs in labels.jsonl.")
    options = dict(fold=fold, top_k=top_k, structure_weight=structure_weight,
                   max_tokens=max_source, prefix=prefix)
    filename = f"retrieved_inputs_fold{fold}.jsonl"
    original = load_retrieved_inputs(COHORTX_DIR / filename, folds, **options)

    train, validation = [], []
    train_pairs, val_pairs = {}, {}

    def add(dataset: str, paper: RetrievedInput, target: str, held_out: bool = False) -> None:
        example = Example(paper.pmcid, dataset, paper.source, target)
        source = paper.encode(tokenizer)
        if held_out:
            validation.append(example)
        if not target.strip():
            return
        ids = tokenizer(text_target=target, truncation=False, verbose=False)["input_ids"]
        if len(ids) > max_target:
            return
        pairs = val_pairs if held_out else train_pairs
        pairs[paper.pmcid] = {**source, "labels": ids}
        if not held_out:
            train.append(example)

    for pmcid in sorted(folds):
        add("CohortX", original[pmcid], labels[pmcid], folds[pmcid] == fold)

    path = COHORTX_DIR / f"exclusions_fold{fold}_v1.jsonl"
    excluded = training_exclusions(path, set(train_pairs))
    train = [example for example in train if example.pmcid not in excluded]
    for pmcid in excluded:
        del train_pairs[pmcid]

    if not train or not val_pairs:
        raise ValueError("Expected usable CohortX training and validation pairs.")
    if include_pubmed_external:
        external = PubMedExternal(PUBMED_EXTERNAL_DIR)
        papers = load_retrieved_inputs(PUBMED_EXTERNAL_DIR / filename, folds,
                                       pubmed_external_ids=external.ids, **options)
        cohort_size = len(train)
        for _, paper, target in external.candidates(papers, excluded=set(folds) | external_exclude):
            if all(split_criteria(target)):
                add("PubMed External", paper, target)
        if len(train) == cohort_size:
            raise ValueError("Expected usable PubMed External training pairs.")
    return Dataset(train, validation, train_pairs, val_pairs)
