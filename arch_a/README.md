# Architecture A - one specialised model per field (Members 1-3)

## Eligibility criteria

After [preparing the data](../README.md#setup), install the notebook dependencies in the kernel environment from the repository root.

```bash
python -m pip install -r arch_a/requirements.txt
python -m nltk.downloader wordnet
```

Set the experiment parameters in the first cell of the [BART notebook](models/bart.ipynb). The first run caches the pinned BART-base weights and tokenizer. **Section 7 starts training.** The lowest validation loss selects the inference checkpoint under `models/bart_eligibility/`. The checkpoint contains model weights, configuration, generation settings and tokenizer files.

Loss uses complete source–reference pairs that fit the token limits. Section 9 evaluates the best checkpoint across the entire validation fold. Overlong inputs lose the lowest-ranked passage first. An unresolvable source receives an empty prediction. The [eligibility scorer](eligibility/metric.py) averages inclusion and exclusion FM3S following the [CohortX Task 1 implementation](https://github.com/csisc/CohortX/blob/main/CohortX_Task_1.ipynb).

The [word vocabulary helpers](eligibility/data.py) remain available for other experiments. BART uses its own token IDs.
