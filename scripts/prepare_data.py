"""Parse + segment every article once and save the results for both architectures.

Usage (from the repo root):
    python scripts/prepare_data.py            # parse, segment, BM25 stats, folds
    python scripts/prepare_data.py --embed    # also pre-compute MedCPT embeddings (slow on CPU)

Creates in data/:
    articles.jsonl     one parsed Article per line
    sentences.jsonl    every sentence with its location
    passages.jsonl     overlapping 1-3 sentence passages
    bm25_stats.json    BM25 document frequencies over all passages
    folds.json         5-fold split of the Train articles (same folds for A and B)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "import shared" works when run from anywhere

from sklearn.model_selection import StratifiedKFold  # noqa: E402
from tqdm import tqdm  # noqa: E402

from shared.data import (ARTICLES_PATH, FOLDS_PATH, NXML_DIR, PASSAGES_PATH,  # noqa: E402
                         SENTENCES_PATH, load_labels, write_jsonl)
from shared.parse import parse_nxml  # noqa: E402
from shared.retrieve import BM25, Retriever  # noqa: E402
from shared.segment import make_passages, split_sentences  # noqa: E402

N_FOLDS = 5
SEED = 42


def make_folds() -> dict:
    """Stratified by study_type so every fold has the same class balance."""
    train = load_labels("Train")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = {}
    for fold, (_, val_idx) in enumerate(skf.split(train, train["study_type"])):
        for i in val_idx:
            folds[train["pmcids"].iloc[i]] = fold
    return folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="pre-compute MedCPT embeddings")
    args = ap.parse_args()

    paths = sorted(NXML_DIR.glob("*.nxml"))
    if not paths:
        sys.exit(f"No .nxml files in {NXML_DIR}. Run scripts/download_data.py first.")

    articles, sentences, passages = [], [], []
    by_article = {}
    for path in tqdm(paths, desc="parse + segment"):
        article = parse_nxml(path)
        sents = split_sentences(article)
        pas = make_passages(article, sents)
        articles.append(article.to_dict())
        sentences.extend(s.to_dict() for s in sents)
        passages.extend(p.to_dict() for p in pas)
        by_article[article.pmcid] = pas

    write_jsonl(ARTICLES_PATH, articles)
    write_jsonl(SENTENCES_PATH, sentences)
    write_jsonl(PASSAGES_PATH, passages)
    print(f"{len(articles)} articles, {len(sentences)} sentences, {len(passages)} passages")
    # TODO: Possible data leakage: passages from train and test share statistics. Should we compute BM25 stats only on train passages?
    BM25.fit(p["text"] for p in passages).save()
    print("BM25 statistics saved")

    folds = make_folds()
    FOLDS_PATH.write_text(json.dumps(folds, indent=0))
    print(f"{N_FOLDS} folds saved for {len(folds)} train articles")

    if args.embed:
        medcpt = Retriever.load().medcpt
        for pas in tqdm(by_article.values(), desc="MedCPT embeddings"):
            medcpt.passage_embeddings(pas)


if __name__ == "__main__":
    main()
