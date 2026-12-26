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

## Predict one article

From the repository root, run

```bash
python -m arch_a.inference data/PMC_NXML_Archives/PMC10011737.nxml
```

Use `--models-dir PATH` to override the layout root below and `--device cpu` to disable automatic CUDA selection. The command prints JSON. In Python, `arch_a.inference.predict(path)` returns a shared `Prediction`. Sex uses rules. Eligibility returns empty `inclusion` and `exclusion` lists until implemented.

```text
models/arch_a/
  age/
    pubmedbert/
    config.json                 optional thresholds
  study_type/
    pubmedbert/
    config.json                 optional threshold
    tfidf.joblib
    bm25_stats.json
  conditions/
    scifive_epoch6/
    scifive_epoch10/
    flan_t5_epoch6/
    flan_t5_epoch10/
    scorer/                     optional local BioBERT-STS
```

- Save the Hugging Face model and tokenizer together in each checkpoint directory. Each `pubmedbert/` accepts one checkpoint or three subfolders named `seed_42/`, `seed_43/` and `seed_44/`. With neither task folder present, inference reads the existing `official/` export from `train_final.py`.
- Use the fitted TF-IDF pipeline and matching training BM25 statistics. Study type uses class 1 for observational studies. Age logits are ordered minimum then maximum. The optional task-level JSON defaults are `{"study_threshold": 0.45}` and `{"minimum_age": 0.75, "maximum_age": 0.35}`.
- Conditions uses four generators and the [BioBERT-STS scorer](metric.py). The scorer downloads on first use unless cached or supplied under `scorer/`. No training workbook is needed for inference.
