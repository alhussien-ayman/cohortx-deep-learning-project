"""Build the supervised and RAFT splits from the same fold-specific inputs."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from arch_a.eligibility.data import ARM_C_DIR, COHORTX_DIR, DATA_DIR
from arch_a.eligibility.data.arm_c import ArmC
from arch_a.eligibility.data.inputs import RetrievedInput, load_retrieved_inputs
from arch_a.eligibility.models.metric import split_criteria
from shared.data import load_folds, load_labels, read_jsonl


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
    tokenizer: Callable, *, experiment: str, fold: int, top_k: int, structure_weight: float,
    prefix: str, max_source: int, max_target: int, arm_exclude: set[str],
) -> Dataset:
    """Load E10 or E12 in deterministic order and validate the saved token counts."""
    if experiment not in {"E10", "E12"}:
        raise ValueError("Use E10 or E12 for the supervised dataset.")
    folds = load_folds()
    labels = load_labels("Train").set_index("pmcids").eligibility_criteria
    if fold not in folds.values() or not labels.index.is_unique or set(labels.index) != set(folds):
        raise ValueError("Check the validation fold and CohortX workbook IDs.")
    options = dict(fold=fold, top_k=top_k, structure_weight=structure_weight,
                   max_tokens=max_source, prefix=prefix)
    filename = f"retrieved_inputs_fold{fold}.jsonl"
    original = load_retrieved_inputs(COHORTX_DIR / filename, folds, **options)
    arm = ArmC(ARM_C_DIR)
    external = load_retrieved_inputs(ARM_C_DIR / filename, folds, arm_c_ids=arm.ids, **options)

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
        add("CohortX", original[pmcid], labels.at[pmcid], folds[pmcid] == fold)
    if experiment == "E12":
        path = DATA_DIR / f"exclusions_fold{fold}_v1.jsonl"
        excluded = training_exclusions(path, set(train_pairs))
        train = [example for example in train if example.pmcid not in excluded]
        for pmcid in excluded:
            del train_pairs[pmcid]

    cohort_size = len(train)
    for _, paper, target in arm.candidates(external, excluded=set(folds) | arm_exclude):
        if all(split_criteria(target)):
            add("Arm C", paper, target)
    if not val_pairs or not cohort_size or len(train) == cohort_size:
        raise ValueError("Expected usable CohortX training, Arm C training and validation pairs.")
    return Dataset(train, validation, train_pairs, val_pairs)
