# Architecture A

## Prepare CohortX once

From the repository root, [configure Kaggle access](../README.md#setup) and run

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/prepare_data.py
```

For a manual download, put `Task_1.xlsx` and `PMC_NXML_Archives/PMC*.nxml` directly under `data/` and skip the download command.

Preprocessing writes `articles.jsonl`, `sentences.jsonl`, `passages.jsonl`, `folds.json` and `bm25_stats*.json` to the same directory. Use the same `data/folds.json` for all four tasks. These notebooks do not need `--embed`.

## Choose a notebook

| Task | Prepared inputs alongside the workbook and folds |
| --- | --- |
| [Age](age/pubmedbert_age_colab.ipynb) | Articles |
| [Study type](study_type/pubmedbert_colab.ipynb) | Articles, passages and fold-specific BM25 statistics |
| [Conditions](conditions/conditions_kaggle.ipynb) | Articles with plain-text abstracts |
| [Sex](sex/sex_rules.ipynb) | Articles for rule evaluation |

See [remaining notebook work](NOTEBOOK_GAPS.md) before running a full notebook.
