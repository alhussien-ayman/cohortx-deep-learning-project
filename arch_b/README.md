# CohortX — Architecture B : LLM based biomedical information extractor

This guide takes you from the preprocessed Task 1 files to the final evaluation results. Run terminal commands from the **repository root** (the directory containing `arch_b/`, `data/`, and `shared/`).

## 1. Project structure

```text
repo/
├── data/
│   ├── Task_1.xlsx              # Task 1 annotations (Train worksheet)
│   ├── articles.jsonl           # Preprocessed Task 1 articles
│   └── folds.json               # Fold assignments created by the data-preparation workflow
├── shared/                      # Shared project utilities
└── arch_b/
    ├── data/
    │   └── sft_train.jsonl      # Generated SFT dataset
    ├── outputs/                 # Predictions and evaluation results
    ├── prepare_sft_data.py
    ├── finetune-and-inference-notebook.ipynb
    ├── evaluate_predictions.py
    └── README.md
```

The article JSONL must contain the parsed/preprocessed article text, and the workbook must contain the corresponding gold annotations. The SFT preparation script also requires the fold-assignment file.

## 2. Prepare the SFT dataset

From the repository root, run:

```bash
python arch_b/prepare_sft_data.py \
  --xlsx data/Task_1.xlsx \
  --articles data/articles.jsonl \
  --folds data/folds.json \
  --output arch_b/data/sft_train.jsonl \
  --tokenize \
  --context-limit 32768
```

This creates conversational training examples containing the article and its six gold fields. It also creates supporting files in `arch_b/data/`, including:

- `sft_manifest.json` — preparation summary.
- `sft_exclusions.csv` — records excluded during preparation.
- `sft_token_audit.csv` — token-length audit when `--tokenize` is enabled.

Review the manifest, exclusions, and token audit before training. Resolve any records that exceed the context limit; do not silently truncate articles or gold answers.

## 3. Set up Kaggle

1. Upload `arch_b/finetune-and-inference-notebook.ipynb` to Kaggle.
2. Add the folder containing `sft_train.jsonl` as a Kaggle Dataset input.
3. Enable a GPU accelerator.
4. In the notebook's settings cell, check `DATA_PATH`. If automatic discovery does not find exactly one SFT file, set `DATA_PATH` to its path shown in Kaggle's Input panel.
5. Keep `FOLD_TO_RUN` set to the fold you intend to hold out. The supplied notebook is configured for Fold 0.

Run the installation cells in a fresh Kaggle session, restart the session, then run the notebook from the beginning. After the restart, skip the installation cells if the packages are already available.

## 4. Train the model

Run the notebook sections in order:

1. **Runtime check:** confirm that the GPU is available.
2. **Installation:** install the required packages, then restart the session.
3. **Settings:** verify the SFT path, fold, and output directory.
4. **Load and split data:** check the data and split-validation messages.
5. **Load Qwen and prepare examples:** load the base model, attach LoRA adapters, and check token lengths. Stop if any record exceeds the configured context limit.
6. **Training:** run the fine-tuning cell. The notebook evaluates the internal validation set after each epoch and saves the adapter with the lowest validation loss.

Training outputs are saved under:

```text
/kaggle/working/cohortx_qwen_final_run/fold_<fold>/
```

The key artifacts are `best_model/` and `training_summary.json`.

## 5. Run inference

Continue in the same Kaggle session after training:

1. Reload the best adapter.
2. Run the smoke test and confirm that a valid six-field response is generated.
3. In the inference cell, set `RUN_LIMIT` to a small number (for example, `5`) and run it. Check the sample results.
4. If the sample succeeds, set `RUN_LIMIT = None` and rerun the cell to process the full held-out fold.

The full inference file is saved under:

```text
/kaggle/working/cohortx_qwen_final_run/fold_<fold>/predictions/outlines/
```

Its filename is `predictions_fold_<fold>_full.jsonl`.

## 6. Repair failures and create the final predictions

Check the inference summary. If any records have `status: "error"`, run the notebook's **Repair** section. It retries only failed records. If there are no failures, skip the repair step.

Then run the notebook's **Merge and Verify** section. It combines the original successful predictions with successful repairs and checks the final records and PMCIDs.

The final prediction file is:

```text
/kaggle/working/cohortx_qwen_final_run/fold_<fold>/predictions/outlines/predictions_fold_<fold>_final.jsonl
```

A `status: "ok"` indicates that the output passed structural validation; it does not guarantee that every condition or eligibility criterion was extracted correctly.

## 7. Export the results from Kaggle

Run the notebook's **Export** section and download the predictions ZIP. Extract it locally and copy `predictions_fold_<fold>_final.jsonl` into the repository, for example:

```text
arch_b/outputs/predictions_final.jsonl
```

## 8. Install evaluation dependencies

From the repository root, install the required packages:

```bash
python -m pip install torch numpy pandas spacy nltk sentence-transformers scikit-learn word2number
python -m spacy download en_core_web_sm
```

The evaluator also downloads its BioBERT sentence-encoder model and the NLTK WordNet corpus if they are not already available. The first evaluation therefore needs internet access.

## 9. Run the official evaluation

From the repository root, run:

```bash
python arch_b/evaluate_predictions.py \
  --input arch_b/outputs/predictions_final.jsonl \
  --output-dir arch_b/outputs/evaluation \
  --device auto \
  --failed-as-zero
```

Or use the same command on one line:

```bash
python arch_b/evaluate_predictions.py --input arch_b/outputs/predictions_final.jsonl --output-dir arch_b/outputs/evaluation --device auto --failed-as-zero
```

`--device auto` uses CUDA for the BioBERT sentence encoder when available, otherwise CPU. `--failed-as-zero` counts any remaining failed predictions as zero rather than excluding them.

## 10. Read the evaluation results

The output directory contains:

| File | Contents |
|---|---|
| `summary.csv` | Six field scores and the official composite score. |
| `summary.json` | The same summary in JSON format, plus evaluation metadata. |
| `per_article_scores.csv` | Field-level scores for each article and its per-article composite. |

Start with `summary.csv` to review overall performance, then use `per_article_scores.csv` to identify articles and fields that need closer inspection. For fair comparisons between runs, use the same held-out articles, gold annotations, evaluator version, and failed-prediction policy.

## 11. Reference evaluation results on original data

The following results were obtained using the original Task 1 dataset only, with no Task 2 additions. Fold 0 was used as the held-out evaluation set.

| Component | Score |
|---|---:|
| Conditions | 0.530906 |
| Study type | 0.882626 |
| Sex | 0.861035 |
| Minimum age | 0.648810 |
| Maximum age | 0.547619 |
| Eligibility criteria | 0.582036 |
| **Official composite** | **0.675505 (67.55%)** |

The evaluation set for this run contained **84 articles** from Fold 0.
