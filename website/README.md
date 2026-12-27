# CohortX demo website

A Gradio page for the workflow: upload NXML (parsed automatically) or pick an example → run Arch A, Arch B or both → compare.
It calls the code in `shared/`, `arch_a/` and `arch_b/`; it does not copy or change it.

## Run

Put this folder at the repository root as `website/`, then from the root:

```bash
pip install -r requirements.txt
pip install -r website/requirements.txt
python website/app.py
```

Open http://127.0.0.1:7860.

## Model files (not in git)

| What | Default location | Override |
|---|---|---|
| Arch A models, layout as in `arch_a/README.md` | `models/arch_a/` | `COHORTX_ARCH_A_MODELS` |
| Arch B LoRA adapter (`best_model` from training) | `models/arch_b/best_model/` | `COHORTX_ARCH_B_ADAPTER` |

Other settings: `COHORTX_ARCH_B_PYTHON` (Python of a separate Arch B environment),
`COHORTX_ARCH_B_TIMEOUT` (seconds, default 1800), `COHORTX_REPO` (if this folder is elsewhere).

Arch B needs an NVIDIA GPU: see `requirements-arch-b.txt`. The first run may download the base model.
Arch A may download the BioBERT similarity model on first use.

## Arch A eligibility

Copy **one complete two-section BART or BioBART run** into
`models/arch_a/eligibility/`. Keep the run's directory structure intact.
For example, `models/arch_a/eligibility/my_run/settings.json` should exist
alongside the saved checkpoint and tokenizer files. The name `my_run` is arbitrary.
The loader also accepts `settings.json` directly in `eligibility/`.
Replace the run to switch models. Older single-output checkpoints are incompatible.

Retrieval uses the original `data/original/folds.json` and `data/original/passages.jsonl`
to compute training-corpus statistics. Only passages from the uploaded article are
ranked and sent to the model. The first run may download the MedCPT encoders and,
for BioBART, the original BART tokenizer used to pack passages.

Upload an NXML file and run Arch A. Review the inclusion and exclusion
lists alongside the retrieved passages. These passages provide context for checking
the generated criteria. They do not establish that every criterion is supported.
The JSON download includes the generated text and retrieved passages.

## What works without the models

- Upload and parsing.
- Arch A: sex (rules) and ages (rules only, labelled as such). Study type, conditions and eligibility show as unavailable.
- Arch B: **Use saved result** reads `arch_b/outputs/prediciton_416.jsonl` (fold 0 articles only).
  The file must be named `PMC<id>.nxml`. These results are labelled as not run now.

## Current limits

- Models are reloaded on every run. This keeps memory low but adds loading time.
- One model step runs at a time, for all users of the page.
