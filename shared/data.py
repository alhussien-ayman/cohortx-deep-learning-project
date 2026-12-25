"""Loading the competition data and the prepared files.

    from shared.data import load_labels, load_articles, load_passages, load_folds

    train = load_labels("Train")         # DataFrame: pmcids + the 6 gold fields
    articles = load_articles()           # {pmcid: Article}
    passages = load_passages()           # {pmcid: [Passage, ...]}
    folds = load_folds()                 # {pmcid: fold 0..4} for the train articles
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from shared.schema import Article, Passage, Sentence

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ORIGINAL_DIR = DATA_DIR / "original"
XLSX_PATH = ORIGINAL_DIR / "Task_1.xlsx"
NXML_DIR = ORIGINAL_DIR / "PMC_NXML_Archives"
ARTICLES_PATH = ORIGINAL_DIR / "articles.jsonl"
SENTENCES_PATH = ORIGINAL_DIR / "sentences.jsonl"
PASSAGES_PATH = ORIGINAL_DIR / "passages.jsonl"
FOLDS_PATH = ORIGINAL_DIR / "folds.json"


def nxml_path(pmcid: str) -> Path:
    return NXML_DIR / f"PMC{pmcid}.nxml"


def load_labels(split: str = "Train") -> pd.DataFrame:
    """'Train' (with gold fields) or 'Test' sheet; pmcids as digit strings."""
    df = pd.read_excel(XLSX_PATH, sheet_name=split, dtype=str).fillna("")
    df["pmcids"] = df["pmcids"].str.replace(r"\.0$", "", regex=True).str.strip()
    return df


# --------------------------------------------------------------------------- #
# JSON-lines helpers
# --------------------------------------------------------------------------- #
def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# --------------------------------------------------------------------------- #
# Prepared data (created by scripts/prepare_data.py)
# --------------------------------------------------------------------------- #
def load_articles(path: Path | None = None) -> dict[str, Article]:
    """Load prepared articles by PMCID, defaulting to the original CohortX data."""
    articles = {}
    for record in read_jsonl(path or ARTICLES_PATH):
        article = Article.from_dict(record)
        if article.pmcid in articles:
            raise ValueError(f"Duplicate PMCID {article.pmcid} in {path or ARTICLES_PATH}")
        articles[article.pmcid] = article
    return articles


def load_sentences() -> dict[str, list[Sentence]]:
    out: dict[str, list[Sentence]] = {}
    for d in read_jsonl(SENTENCES_PATH):
        out.setdefault(d["pmcid"], []).append(Sentence(**d))
    return out


def load_passages() -> dict[str, list[Passage]]:
    out: dict[str, list[Passage]] = {}
    for d in read_jsonl(PASSAGES_PATH):
        out.setdefault(d["pmcid"], []).append(Passage.from_dict(d))
    return out


def load_folds() -> dict[str, int]:
    return json.loads(FOLDS_PATH.read_text())
