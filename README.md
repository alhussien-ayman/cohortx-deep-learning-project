# CohortX Deep Learning Project

Deep Learning course project for **CohortX Task 1**. The task is to extract the cohort selection criteria of a clinical study from its PMC full-text article (NXML). There are six fields: `conditions`, `study_type`, `sex`, `minimum_age`, `maximum_age`, `eligibility_criteria`.

We compare two architectures that share **one** data pipeline:

| | Architecture A | Architecture B |
|---|---|---|
| Idea | One specialised model per field | One generative LLM writes all fields as JSON |
| Team | Members 1-3 | Members 4-5 |
| Folder | `arch_a/` | `arch_b/` |

## Repository structure

```
shared/            pipeline used by BOTH architectures (import from here, do not copy)
  schema.py        data classes: Article, Section, Sentence, Passage, Prediction
  parse.py         NXML -> Article (clean sections, no tables/figures/references)
  segment.py       Article -> sentences (pySBD) -> overlapping passages
  retrieve.py      hybrid retrieval: BM25 + MedCPT, fused with RRF (as in TrialGPT)
  postprocess.py   Prediction -> valid submission row (follows the official scorer)
  data.py          load labels, prepared files and folds
scripts/
  download_data.py download the Kaggle data into data/
  prepare_data.py  parse + segment all articles once; BM25 stats; 5 folds
arch_a/            Architecture A (empty for now)
arch_b/            Architecture B (empty for now)
data/              NOT in git (created by the scripts)
```

## Setup

```bash
git clone https://github.com/alhussien-ayman/cohortx-deep-learning-project.git
cd cohortx-deep-learning-project
python -m pip install -r requirements.txt
```

**Kaggle data access:**
1. Accept the competition rules at https://www.kaggle.com/competitions/cohort-x-task-1/rules. Without this the download fails with `403 Forbidden`.
2. Put your API token `kaggle.json` in `~/.kaggle/` (on Windows: `C:\Users\<you>\.kaggle\`).

```bash
python scripts/download_data.py          # -> data/Task_1.xlsx, data/PMC_NXML_Archives/
python scripts/prepare_data.py           # -> data/articles.jsonl, passages.jsonl, folds.json ...
python scripts/prepare_data.py --embed   # optional: cache MedCPT embeddings (use a GPU)
```

## Using the shared pipeline

Always run from the repo root. In a notebook inside `notebooks/`, add `sys.path.append("..")` first.

```python
from shared.data import load_labels, load_passages, load_folds
from shared.retrieve import Retriever
from shared.postprocess import to_submission_row

train = load_labels("Train")
passages = load_passages()                    # {pmcid: [Passage, ...]}
retriever = Retriever.load(use_dense=False)   # BM25 only = fast on CPU
top = retriever.retrieve(passages["10011737"], field="eligibility", k=10)
```

Both architectures must:
- Use the same `data/folds.json` for validation, so their scores can be compared.
- Output a `shared.schema.Prediction` and pass it through `to_submission_row()`.
- Eventually expose `predict(nxml_path) -> Prediction` in `arch_x/pipeline.py`, which the demo website will import.

## Workflow

- Experiment in a notebook, then move the working code to a `.py` file.
- `main` is protected. Work on short branches (`shared/...`, `a/...`, `b/...`) and open a Pull Request.
- Changes to `shared/` affect both teams, so they need a review from the other team.
- Never commit data, model weights or `kaggle.json`.
