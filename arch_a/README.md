# Architecture A - one specialised model per field (Members 1-3)

[pipeline.py](pipeline.py) exposes `predict(nxml_path)`. It fills `study_type`, `minimum_age` and `maximum_age`; conditions, sex and eligibility stay empty until their models are added.

## Conditions and sex

| Field | Method | Competition data | + 500 external | + 4,920 external |
|---|---|---|---|---|
| `conditions` (official score) | SciFive + Flan-T5, vote | **0.519** | 0.523 | 0.534 |
| `sex` (accuracy) | Keyword rules | **92.8%** | - | - |
| `sex` (accuracy) | TF-IDF model | 89.9% | 91.3% | 92.1% |

- **Bold = final.** 5-fold scores on the 416 training articles.
- Kaggle forbids external data, so those columns are experiments. 0.534 is the best of several votes, picked after seeing the scores.
- Not connected to `pipeline.py` yet.

Notebooks with outputs: [conditions](conditions/conditions_kaggle.ipynb), [conditions with external data](conditions/external_data_kaggle.ipynb), [sex](sex/sex_rules.ipynb).

## Study type and ages (final)

After [preparing the data](../README.md#setup), run from the repo root:

```bash
python -m arch_a.train_final                                          # trains and saves the models, needs a GPU
python -m arch_a.pipeline data/PMC_NXML_Archives/PMC10011737.nxml     # prediction as JSON
python -m unittest arch_a.test_pipeline arch_a.age.test_rules
```

| Field | Method | Fold 0 | Folds 1-4 |
|---|---|---|---|
| `study_type` macro-F1 | PubMedBERT + TF-IDF | 0.663 | 0.659 |
| `minimum_age` number overlap | Rules, then PubMedBERT | 0.738 | 0.729 |
| `maximum_age` number overlap | Rules, then PubMedBERT | 0.643 | 0.620 |

- PubMedBERT scores about the same as TF-IDF and the rules alone. All experiments are in [RESULTS.md](RESULTS.md).
- Models are saved in `models/arch_a/`, which is not in git. Train them or copy the folder.
- `--version both` also trains on external articles (`arm_c.zip`, not in git). **Kaggle forbids external data, so do not submit its predictions.**

| File | Content |
|---|---|
| [inputs.py](inputs.py) | Model inputs, shared by training and inference |
| [train_final.py](train_final.py) | Trains the final models |
| [final_methods_colab.ipynb](final_methods_colab.ipynb) | Comparison of the final methods and the fold 0 check, with outputs |
| [study_type/pubmedbert_colab.ipynb](study_type/pubmedbert_colab.ipynb), [age/pubmedbert_age_colab.ipynb](age/pubmedbert_age_colab.ipynb), [external_data_colab.ipynb](external_data_colab.ipynb) | Earlier experiments |

## Study type and ages (baselines)

After [preparing the data](../README.md#setup), run from the repo root:

```bash
python -m unittest arch_a.age.test_rules
python -m arch_a.evaluate_baselines
```

- [Study type](study_type/model.py): TF-IDF and logistic regression on the title, abstract and methods.
- [Ages](age/rules.py): a limit stated in an eligibility sentence, otherwise `18 Years` and no maximum.

| 5-fold mean | Constant answer | Baseline |
|---|---|---|
| `study_type` accuracy | 0.635 | 0.685 |
| `study_type` macro-F1 | 0.388 | 0.639 |
| `minimum_age` number overlap | 0.704 | 0.728 |
| `maximum_age` number overlap | 0.579 | 0.615 |

The age rules and the choice of study type text were developed on folds 1-4, so fold 0 is the fairer check.
Study type accuracy is exact match, while the official scorer uses embedding similarity.
Out-of-fold predictions and the sentences behind them are saved to `data/arch_a/study_type_age_oof.csv`.
