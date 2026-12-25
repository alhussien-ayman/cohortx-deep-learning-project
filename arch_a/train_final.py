"""Train and save the study type and age models used by arch_a/pipeline.py. Needs an NVIDIA GPU (4 GB is enough).

    python -m arch_a.train_final                     # official: original Kaggle articles only
    python -m arch_a.train_final --version both      # experiment: also the external articles in arm_c.zip
    python -m arch_a.train_final --hold-out 0        # check: leave fold 0 out

Kaggle forbids external data, so the "both" models must not be used for a submission.
Models go to models/arch_a/ (not in git). Finished models are kept, so a second run continues.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import re
import shutil
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup, logging, set_seed)

from arch_a.inputs import (MODEL, REVISION, age_candidates, article_head, design_passages, encode_age,
                           encode_study)
from arch_a.study_type.model import article_text, build_model
from shared.data import ROOT, load_articles, load_folds, load_labels, load_passages, load_sentences, nxml_path
from shared.retrieve import BM25, Retriever, bm25_stats_path
from shared.schema import Article, Passage, Sentence
from shared.segment import make_passages, split_sentences

MODELS_DIR = ROOT / "models" / "arch_a"
EXTRA_ZIP = ROOT / "arm_c.zip"
SEEDS = (42, 43, 44)                       # the pipeline averages their probabilities
EPOCHS, LEARNING_RATE = 3, 2e-5


def numbers(value: str) -> set[float]:
    return set(map(float, re.findall(r"\d+(?:\.\d+)?", value)))


def load_extra(train: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Article]]:
    """External articles, without licences that forbid AI training and without trials shared with `train`."""
    with zipfile.ZipFile(EXTRA_ZIP) as z:
        sheets = pd.read_excel(io.BytesIO(z.read("arm_c/Task_1.xlsx")), sheet_name=None, dtype=str)
        records = [json.loads(line) for line in z.read("arm_c/articles.jsonl").decode("utf-8").splitlines() if line]
    labels, metadata = sheets["Train"].fillna(""), sheets["Metadata"].fillna("")
    articles = {r["pmcid"]: Article.from_dict(r) for r in records}
    squeeze = lambda text: re.sub(r"\W+", "", text.lower())
    trials = {t for p in train["pmcids"]
              for t in re.findall(r"NCT\d{8}", nxml_path(p).read_text(encoding="utf-8", errors="ignore"))}
    criteria = {squeeze(c) for c in train["eligibility_criteria"] if len(c) > 60}
    forbidden = set(metadata["pmcids"][metadata["license_info"].str.contains("AI training", case=False)])
    keep = [p not in forbidden and trials.isdisjoint(articles[p].nct_ids) and squeeze(c) not in criteria
            for p, c in zip(labels["pmcids"], labels["eligibility_criteria"])]
    return labels[keep], articles


def segment(articles: list[Article]) -> tuple[dict[str, list[Sentence]], dict[str, list[Passage]]]:
    """Sentences and passages of each article, using half of the CPU."""
    parts = Parallel(n_jobs=max(1, (os.cpu_count() or 2) // 2))(delayed(split_sentences)(a) for a in articles)
    sentences = {a.pmcid: s for a, s in zip(articles, parts)}
    return sentences, {a.pmcid: make_passages(a, sentences[a.pmcid]) for a in articles}


def train_model(data: list[dict], loss_fn, seed: int, batch: int, accumulate: int):
    """`data` holds encoded inputs with their labels."""
    set_seed(seed)
    loader = DataLoader(data, batch_size=batch, shuffle=True, collate_fn=DataCollatorWithPadding(tokenizer),
                        generator=torch.Generator().manual_seed(seed))
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2,
                                                               dtype=torch.float32).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(loader) / accumulate)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(steps * 0.1), steps)
    scaler = torch.amp.GradScaler("cuda")
    for _ in range(EPOCHS):
        model.train()
        for step, inputs in enumerate(loader, 1):
            inputs = inputs.to("cuda")
            labels = inputs.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**inputs).logits
            scaler.scale(loss_fn(logits.float(), labels) / accumulate).backward()
            if step % accumulate == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
    return model.eval()


def main() -> None:
    global tokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=("official", "both"), default="official")
    ap.add_argument("--hold-out", type=int, choices=range(5), help="leave this fold out, to check the pipeline")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "Training needs an NVIDIA GPU."
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    out = MODELS_DIR / (args.version if args.hold_out is None else f"{args.version}_without_fold_{args.hold_out}")
    out.mkdir(parents=True, exist_ok=True)

    train, folds, articles = load_labels("Train"), load_folds(), load_articles()
    used = train[train["pmcids"].map(folds) != args.hold_out]
    groups = [(used, articles, load_sentences(), load_passages(),
               Retriever.load(use_dense=False, validation_fold=args.hold_out))]
    if args.version == "both":
        extra, extra_articles = load_extra(train)
        sentences, passages = segment([extra_articles[p] for p in extra["pmcids"]])
        bm25 = BM25.fit(p.text for windows in passages.values() for p in windows)
        groups.append((extra, extra_articles, sentences, passages, Retriever(bm25, use_dense=False)))

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    study, observational, ages = [], [], []
    for table, source, sentences, passages, retriever in groups:
        for row in table.itertuples():
            article = source[row.pmcids]
            design, _ = design_passages(retriever, passages.get(row.pmcids, []))
            observational.append(int(row.study_type == "OBSERVATIONAL"))
            study.append(encode_study(tokenizer, article_head(article), design) | {"labels": observational[-1]})
            for c in age_candidates(article, sentences.get(row.pmcids, [])):
                is_limit = [float(c["number"] in numbers(g)) for g in (row.minimum_age, row.maximum_age)]
                ages.append(encode_age(tokenizer, c) | {"labels": is_limit})
    print(f"{args.version}: {len(study)} articles, {len(ages)} age candidates -> {out}", flush=True)

    # Everything the pipeline needs besides the networks
    tokenizer.save_pretrained(out / "tokenizer")
    shutil.copy(bm25_stats_path(args.hold_out), out / "bm25_stats.json")
    if args.version == "official":
        joblib.dump(build_model().fit([article_text(articles[p]) for p in used["pmcids"]], observational),
                    out / "tfidf.joblib")

    class_weight = torch.tensor(len(study) / (2 * np.bincount(observational)), dtype=torch.float32).cuda()
    positives = np.array([a["labels"] for a in ages]).sum(0)
    age_weight = torch.tensor(np.sqrt((len(ages) - positives) / positives), dtype=torch.float32).cuda()
    study_loss = torch.nn.CrossEntropyLoss(weight=class_weight)
    age_loss = torch.nn.BCEWithLogitsLoss(pos_weight=age_weight)
    jobs = {"study_type": (study, study_loss, 4, 4),                       # 16 articles per update
            "age": (ages, lambda logits, labels: age_loss(logits, labels.float()), 16, 1)}
    for name, (data, loss_fn, batch, accumulate) in jobs.items():
        for seed in SEEDS:
            path, start = out / f"{name}_{seed}", time.time()
            if (path / "done").exists():
                print(name, seed, "already trained", flush=True)
                continue
            model = train_model(data, loss_fn, seed, batch, accumulate)
            model.half().save_pretrained(path)                             # half precision: 220 MB instead of 440
            (path / "done").touch()
            del model
            gc.collect()
            torch.cuda.empty_cache()
            print(f"{name} {seed}: {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
