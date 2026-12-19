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
  parse.py         NXML -> Article (ordered sections, lists and selected criteria tables)
  segment.py       Article -> sentences (pySBD) -> overlapping passages
  retrieve.py      hybrid retrieval: BM25 + MedCPT, fused with RRF (as in TrialGPT)
  postprocess.py   Prediction -> submission columns with explicit unknowns for review
  data.py          load labels, prepared files and folds
scripts/
  download_data.py download the Kaggle data into data/
  prepare_data.py  parse + segment all articles once; BM25 stats; 5 folds
arch_a/            Architecture A, including eligibility experiments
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

## What preprocessing preserves

1. [The parser](shared/parse.py) visits paragraphs, lists and subsections in source order. When an explicit inclusion or exclusion label introduces a list, it becomes part of that list's heading path. The original label remains in the text once. A later item such as “Younger than 18 years” needs its heading to tell you whether it excludes someone.
2. The parser reads selected simple criteria tables, including tables stored outside the body in a floats group. The heading path records the table, caption, data row and available column label. A diagnostic definition keeps its original term. Complex layouts, figures and most tables are still skipped.
3. [Sentence splitting](shared/segment.py) runs per paragraph. Windows contain up to three sentences within one section and can cross paragraphs. A single long sentence can exceed 150 words. Check actual heading and text token lengths in [EDA 5](notebooks/05_passage_coverage.ipynb).
4. The pipeline saves all input articles. Use the workbook to select training and test IDs. BM25 statistics use only workbook training articles. For validation, load the statistics that exclude the held-out fold as shown below.

After changing preprocessing, rerun the preparation command and the [EDA checks](PREPROCESSING_ISSUES.md). Sentence and passage IDs can change. Run the small offline regression suite with `python -m unittest discover -s tests -v`. MedCPT caches are keyed by the ordered encoder inputs and encoder identity.

## Using the shared pipeline

Always run from the repo root. In a notebook inside `notebooks/`, add `sys.path.append("..")` first.

```python
from shared.data import load_labels, load_passages, load_folds
from shared.retrieve import Retriever
from shared.postprocess import to_submission_row

train = load_labels("Train")
passages = load_passages()                    # {pmcid: [Passage, ...]}
pmcid = train["pmcids"].iloc[0]
retriever = Retriever.load(use_dense=False, validation_fold=folds[pmcid])
top = retriever.retrieve(passages[pmcid], field="eligibility", k=10)
for result in top:
    print(result.passage.heading_path, result.passage.text)
```

For final inference, omit `validation_fold` to use all training articles. Keep each passage's heading path with its text when displaying or interpreting evidence. Missing study type, sex or criteria are marked `Not Specified` for review. Resolve categorical unknowns against scorer requirements before submitting.

Both architectures must
- Use the same `data/folds.json` for validation, so their scores can be compared.
- Output a `shared.schema.Prediction` and pass it through `to_submission_row()`.
- Eventually expose `predict(nxml_path) -> Prediction` in `arch_x/pipeline.py`, which the demo website will import.

## Workflow

- Use the [BART notebook](arch_a/models/bart.ipynb) for the Architecture A eligibility experiment.
- Experiment in a notebook, then move the working code to a `.py` file.
- `main` is protected. Work on short branches (`shared/...`, `a/...`, `b/...`) and open a Pull Request.
- Changes to `shared/` affect both teams, so they need a review from the other team.
- Never commit data, model weights or `kaggle.json`.
