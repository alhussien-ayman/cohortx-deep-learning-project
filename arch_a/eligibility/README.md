# Eligibility criteria extraction

Architecture A uses [BART-base](models/bart.ipynb) and [BioBART-v2-large](models/biobart.ipynb) to generate separate inclusion and exclusion lists from retrieved article passages.

## Fold 0 comparison

| Model | CohortX only · 302 papers | Combined · 723 papers |
|---|---:|---:|
| BART-base | ≈0.43 | 0.5153 |
| BioBART-v2-large | 0.4290 | Pending |

These are reported eligibility FM3S results on the same 84 validation papers. Combined training adds 421 screened PubMed papers. Training schedules also differed, so the scores cannot isolate the effect of adding data. No winner has been selected. See the [experiment log](experiments.md) for earlier runs and section metrics.

## Prepare once

Run commands from the repository root. If the prepared files below already exist, go directly to the notebooks.

```bash
python -m pip install -r arch_a/eligibility/requirements.txt
python -m nltk.downloader wordnet

# Shared CohortX preprocessing
python scripts/prepare_data.py

# Eligibility retrieval and labels
python arch_a/eligibility/scripts/prepare_bart_inputs.py --fold 0

# Additional inputs for combined training
python arch_a/eligibility/scripts/prepare_bart_inputs.py --fold 0 --pubmed-external
```

1. [Shared preprocessing](../../README.md#setup) reads the original workbook and NXML under `data/original/`. It creates the parsed articles, sentence and passage records, and folds.
2. The [eligibility script](scripts/prepare_bart_inputs.py) ranks passages with BM25, MedCPT and section structure. It considers 20 candidates and fits the text into 1,024 BART tokens. References stay separate from retrieval and generation inputs.
3. For combined training, the script reads the existing `dataset/pubmed_external/articles.jsonl`. The [screening code](data/pubmed_external.py) requires the matching workbook with Train and Metadata sheets. Keep these local source files for future rebuilds.

The [dataset loader](data/dataset.py) uses the following files relative to this directory.

| Directory | Files needed by the notebooks |
|---|---|
| `dataset/cohortx/` | `retrieved_inputs_fold0.jsonl`, `labels.jsonl` with folds and references, [reviewed exclusions](dataset/cohortx/exclusions_fold0_v1.jsonl) |
| `dataset/pubmed_external/` | `retrieved_inputs_fold0.jsonl` and `Task_1.xlsx` for combined training |

The 21 reviewed exclusions apply automatically to CohortX training. Validation loss uses 78 complete targets that fit the decoder. Final scoring includes all 84 held-out papers.

## Run a notebook

Open [BART](models/bart.ipynb) or [BioBART](models/biobart.ipynb). Set `TRAINING_MODE` in the first code cell to `"cohortx_only"` or `"combined"`. Leave `SAVED_CHECKPOINT` empty to train. To evaluate a saved run, set it to the matching run directory name and run the notebook. Training cells will be skipped.

Both notebooks follow the same [supervised workflow](models/supervised.py). BioBART re-tokenizes the retrieved text and trims it at a word boundary when needed. Both prompts see the same article text. The [section model](models/sections.py) uses separate encoder instructions and decoder markers. The loss balances sections, weights numbers present in the input, penalizes repeated lines and ranks the correct prompt above a swapped prompt.

Each epoch generates both sections. The default selection score is 0.5 × FM3S + 0.5 × mean section ROUGE-L − 0.1 × mean repeated four-gram rate − 0.1 × cross-section Jaccard overlap. The [training loop](models/training.py) saves the highest-scoring checkpoint and applies early stopping.

Runs live under the project-level `models/bart_eligibility/` or `models/biobart_eligibility/`. Each new run contains one model and tokenizer, `settings.json`, `losses.csv`, `predictions.jsonl` and `metrics.csv`. [FM3S](models/metric.py) and [section diagnostics](models/evaluation.py) cover empty sections, overlap, repetition, numerical mentions, ROUGE and biomedical BERTScore. Number F1 counts list indices and ignores units and comparison signs.

## RAFT and tests

[RAFT](raft/raft.ipynb) is a separate historical experiment. It requires a compatible joint-generation BART checkpoint trained on the screened combined data. The current two-section notebooks produce a different checkpoint format. RAFT ranks candidates using training references only.

```bash
python -m unittest discover -s tests
python -m unittest discover -s arch_a/eligibility/tests
```
