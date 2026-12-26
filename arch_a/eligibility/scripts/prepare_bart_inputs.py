"""Prepare fold-specific BART inputs from CohortX or the parsed PubMed External papers."""

import argparse
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from arch_a.eligibility.data import COHORTX_DIR, PUBMED_EXTERNAL_DIR
from arch_a.eligibility.data.inputs import load_retrieved_inputs
from arch_a.eligibility.data.retrieval import EligibilityRetriever
from shared.data import load_articles, load_folds, load_labels, load_passages, load_sentences, write_jsonl
from shared.segment import make_passages, split_sentences

CHECKPOINT = "facebook/bart-base"
REVISION = "aadd2ab0ae0c8268c7c9693540e9904811f36177"
PREFIX = "Extract eligibility criteria: "


def prepare_labels(folds: dict[str, int]) -> None:
    """Store the CohortX targets and fold assignments separately from retrieval inputs."""
    labels = load_labels("Train").set_index("pmcids").eligibility_criteria
    if not labels.index.is_unique or set(labels.index) != set(folds):
        raise ValueError("Check the CohortX workbook IDs and folds.")
    path = COHORTX_DIR / "labels.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        write_jsonl(staged, (dict(pmcid=i, fold=folds[i], eligibility_criteria=labels.at[i])
                             for i in sorted(folds)))
        staged.replace(path)


def prepare_inputs(fold: int, top_k: int = 20, structure_weight: float = 0.10,
                   device: str = "cpu", pubmed_external: bool = False) -> Path:
    """Retrieve without labels, then save the CohortX targets separately."""
    max_tokens = 1024
    folds = load_folds()
    if fold not in folds.values():
        raise ValueError(f"Unknown validation fold {fold}")
    if top_k < 1 or not math.isfinite(structure_weight) or structure_weight < 0:
        raise ValueError("Use a positive top_k and a finite, nonnegative structure_weight.")
    tokenizer = Tokenizer.from_file(hf_hub_download(CHECKPOINT, "tokenizer.json", revision=REVISION))
    tokenizer.no_truncation()
    original = load_articles()
    corpus = load_passages()
    if pubmed_external:
        articles = load_articles(PUBMED_EXTERNAL_DIR / "articles.jsonl")
        if not articles or articles.keys() & original.keys():
            raise ValueError("PubMed External must contain articles with unique IDs outside CohortX.")
        known_trials = {trial for paper in original.values() for trial in paper.nct_ids}
        sentences = {i: split_sentences(article) for i, article in articles.items()}
        passages = {i: make_passages(article, sentences[i]) for i, article in articles.items()}
        ids = sorted(articles)
    else:
        articles, passages, sentences = original, corpus, load_sentences()
        ids = sorted(folds)
    retriever = EligibilityRetriever(
        articles, passages, sentences, folds, tokenizer, fit_passages=corpus,
        fold=fold, structure_weight=structure_weight, max_tokens=max_tokens, prefix=PREFIX, device=device,
    )
    if pubmed_external:
        retriever.dense.cache_dir = PUBMED_EXTERNAL_DIR / "cache/medcpt"
    rows = []
    for pmcid in ids:
        source = retriever.build_input(pmcid, top_k)
        row = {
            "pmcid": pmcid, "source": source, "method": "hybrid_structure",
            "validation_fold": fold,
            "top_k": top_k, "structure_weight": structure_weight,
            "max_tokens": max_tokens, "token_count": len(tokenizer.encode(source).ids),
        }
        if pubmed_external:
            trials = articles[pmcid].nct_ids
            row.update(dataset="pubmed_external", nct_ids=trials, overlaps_cohortx=bool(known_trials.intersection(trials)))
        else:
            row["article_fold"] = folds[pmcid]
        rows.append(row)

    directory = PUBMED_EXTERNAL_DIR if pubmed_external else COHORTX_DIR
    path = directory / f"retrieved_inputs_fold{fold}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        write_jsonl(staged, rows)
        load_retrieved_inputs(staged, folds, fold=fold, top_k=top_k, structure_weight=structure_weight,
                              max_tokens=max_tokens, prefix=PREFIX, pubmed_external_ids=set(ids) if pubmed_external else None)
        if not pubmed_external:
            prepare_labels(folds)
        staged.replace(path)
    print(f"{len(rows)} inputs | maximum {max(r['token_count'] for r in rows)} tokens")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--structure-weight", type=float, default=0.10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pubmed-external", action="store_true", help="Prepare PubMed External using the CohortX fold index")
    print(prepare_inputs(**vars(parser.parse_args())))
