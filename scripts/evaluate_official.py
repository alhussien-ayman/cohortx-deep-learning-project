#!/usr/bin/env python3
"""Official CohortX Task 1 evaluation for Architecture B predictions.

Scores an Architecture-B ``predictions.jsonl`` (records with ``submission_row``)
against the gold ``Task_1.xlsx`` using the faithful mirror of the official
competition scorer (csisc/CohortX, CohortX_Task_1.ipynb) shipped as
``scripts/official_scorer.py``.

Official per-column criteria (mean of the six columns = composite):
- conditions / study_type / sex : BioBERT sentence-embedding similarity
  (greedy one-to-one matching over the two lists)
- minimum_age / maximum_age     : number-set overlap (word numbers included;
  both empty = 1.0)
- eligibility_criteria          : FM3S per inclusion/exclusion section
  (WordNet Lin noun similarity + verb similarity + CWO acronym similarity)

Heavy scoring stack (only needed when this script runs):
    pip install spacy nltk word2number sentence-transformers
    python -m spacy download en_core_web_sm
    (nltk downloads the wordnet corpus; the BioBERT model is fetched on first use)

Usage (from the repo root):
    python scripts/evaluate_official.py \
        --predictions outputs/arch_b_baseline/predictions.jsonl \
        --gold-xlsx data/Task_1.xlsx --split Train

Outputs (default: <predictions dir>/official_evaluation/):
    evaluation_summary.json     composite + per-column means
    per_article_scores.csv      per-article per-column official scores
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import official_scorer as scorer  # noqa: E402
from evaluate_simple import canonical_pmcid, read_xlsx_sheet  # noqa: E402

COLS = ["conditions", "study_type", "sex", "minimum_age", "maximum_age",
        "eligibility_criteria"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Official CohortX Task 1 evaluator (mirror)")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--gold-xlsx", required=True, type=Path)
    parser.add_argument("--split", default="Train", help="Workbook sheet name (default: Train)")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    ok, missing = scorer.resources_available()
    if not ok:
        print("Official scorer needs the heavy stack. Missing: " + ", ".join(missing))
        print("  pip install spacy nltk word2number sentence-transformers")
        print("  python -m spacy download en_core_web_sm")
        return 2

    import pandas as pd

    pred_records = [json.loads(line) for line in args.predictions.open(encoding="utf-8")
                    if line.strip()]
    rows = []
    for rec in pred_records:
        row = rec.get("submission_row") or {}
        rows.append({
            "pmcids": canonical_pmcid(rec.get("pmcid") or row.get("pmcids")),
            **{c: row.get(c, "") for c in COLS},
        })
    submission = pd.DataFrame(rows)

    gold_rows = read_xlsx_sheet(args.gold_xlsx, args.split)
    gold = pd.DataFrame(gold_rows)
    gold["pmcids"] = gold["pmcids"].map(canonical_pmcid)
    for c in COLS:
        if c not in gold.columns:
            gold[c] = ""

    scores, summary = scorer.score_frame(gold, submission)
    matched = int(len(scores))
    if matched == 0:
        raise SystemExit("No prediction PMCID matched a gold row. Check --split and the input files.")

    out_dir = args.output_dir or (args.predictions.parent / "official_evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / "per_article_scores.csv", index=False)

    payload = {
        "metric_name": "Official CohortX Task 1 scorer (faithful mirror of csisc/CohortX)",
        "split": args.split,
        "prediction_records": len(pred_records),
        "matched_articles": matched,
        "field_means": {c: float(summary[c]) for c in COLS},
        "official_composite": float(summary["official_composite"]),
    }
    (out_dir / "evaluation_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nOFFICIAL COHORTX TASK 1 EVALUATION (mirror)")
    print("-" * 48)
    print(f"Matched articles: {matched} / {len(pred_records)} predictions")
    print("Column scores:")
    for c in COLS:
        print(f"  {c:22s} {payload['field_means'][c] * 100:6.1f}%")
    print("-" * 48)
    print(f"  {'OFFICIAL COMPOSITE':22s} {payload['official_composite'] * 100:6.1f}%")
    print(f"Per-article results: {out_dir / 'per_article_scores.csv'}")
    print(f"Summary:             {out_dir / 'evaluation_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
