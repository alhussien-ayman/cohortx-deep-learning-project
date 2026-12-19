# Architecture A - one specialised model per field (Members 1-3)

## Eligibility criteria

Run the [BART notebook](models/bart.ipynb) after [preparing the data](../README.md#setup). Use a kernel with the project dependencies. The first run needs Hugging Face access to cache the pinned BART-base tokenizer, configuration and weights.

- Sections 1–4 prepare batches, load BART and evaluate the pretrained model.
- **Run All performs one epoch of full fine-tuning.** Section 5 trains and validates the model. Section 6 saves the checkpoint, tokenizer and `run.json` under `models/bart_eligibility/` at the project root.

The first experiment includes only complete source and target pairs within the position limit. The run file records included and excluded article IDs. The before/after loss is averaged over non-padding target tokens on the same validation subset. It measures prediction given the correct prefix. Assess generated criteria separately against both the workbook and the paper.

The [word vocabulary helpers](eligibility/data.py) remain available for other experiments. BART uses its own token IDs.
