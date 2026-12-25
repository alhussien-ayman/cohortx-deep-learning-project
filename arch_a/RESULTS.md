# Study type and ages: what we tried and what we decided

Last updated: 25 December 2026. Fields: `study_type`, `minimum_age`, `maximum_age`.

## Decision

**Submit the official version: trained on the original Kaggle data only.**

| Field | Method | Threshold | Folds 1-4 | Fold 0 |
|---|---|---|---|---|
| `study_type` | PubMedBERT + TF-IDF (mean of the two probabilities) | 0.45 | 0.659 | **0.663** |
| `minimum_age` | Rules, then PubMedBERT when no rule fires | 0.75 | 0.729 | **0.738** |
| `maximum_age` | Rules, then PubMedBERT when no rule fires | 0.35 | 0.620 | **0.643** |

The age scores on folds 1-4 are from the final notebook. The earlier Colab run gave 0.720 and 0.623, which the tables below use.

- PubMedBERT is part of all three fields, because the project needs a deep learning model.
- The version with extra data scored only 0.004 to 0.012 higher, which can be chance, and Kaggle forbids external data. It goes in the report as a separate experiment, clearly marked as outside the official solution.
- This changes only if the instructor says explicitly that external data is allowed.

## Main comparison (folds 1-4, 332 articles)

| Field | PubMedBERT only (original) | PubMedBERT only (both) | Official (original) | Official score | Best on both |
|---|---|---|---|---|---|
| `study_type` | 0.623 | 0.652 | PubMedBERT + TF-IDF | 0.659 | 0.669 (PubMedBERT + TF-IDF) |
| `minimum_age` | 0.690 | 0.723 | Rules, then PubMedBERT | 0.720 | 0.732 (rules, then PubMedBERT) |
| `maximum_age` | 0.599 | 0.627 | Rules, then PubMedBERT | 0.623 | 0.627 (PubMedBERT only) |

- `study_type` is macro-F1; ages are number overlap with the label (two blanks count as 1).
- `study_type` scores use a threshold of 0.5, except 0.659, which uses the tuned one (0.624 at 0.5).
- PubMedBERT scores average 3 seeds (42, 43, 44).

## Data

| Name | Articles | Use |
|---|---|---|
| original | 416 labelled Kaggle articles, 5 folds in `data/folds.json` | Training and all scoring |
| extra | 488 of the 500 in `arm_c.zip` | Training only, never scored |
| both | original + extra | Training only |

- Extra articles excluded: 10 whose licence forbids AI training, 2 that may share a trial with an original article.
- The folds did not change when the extra data was added. The articles of the scored fold are never in training.
- **Fold 0 (84 articles) is kept for one final check.** Methods and thresholds were chosen on folds 1-4.
- The rule and TF-IDF baselines alone were scored on fold 0 before, as part of the 5-fold means in the [README](README.md).

## Kaggle facts

- External data for training or inference, host's answer: "No. Absolutely not." ([discussion 714805](https://www.kaggle.com/competitions/cohort-x-task-1/discussion/714805))
- Pretrained models such as PubMedBERT are allowed if they are light enough for a laptop. Inference must work offline.
- Labels come from ClinicalTrials.gov records, not from the article text. Of the 332 articles, 154 link directly to the trial, 169 only cite a paper of it and 9 are unclear. So a label that contradicts the text is not an error: do not correct labels by hand.

## All results on folds 1-4

### Study type (macro-F1)

"Tuned" chooses the threshold on the other folds.

| Method | Training data | F1 at 0.5 | F1 tuned | AUC |
|---|---|---|---|---|
| Always INTERVENTIONAL | none | 0.389 | - | - |
| TF-IDF | original | 0.628 | 0.648 | 0.706 |
| TF-IDF | extra | 0.678 | 0.678 | 0.733 |
| TF-IDF | both | 0.649 | 0.622 | 0.735 |
| PubMedBERT, first version (5 epochs, 1 seed) | original | 0.582 | - | - |
| PubMedBERT | original | 0.623 | 0.583 | 0.690 |
| PubMedBERT | extra | 0.579 | 0.642 | 0.707 |
| PubMedBERT | both | 0.652 | 0.664 | 0.739 |
| **PubMedBERT + TF-IDF (official)** | **original** | 0.624 | **0.659** | 0.723 |
| PubMedBERT + TF-IDF | extra | 0.590 | 0.651 | 0.729 |
| PubMedBERT + TF-IDF | both | 0.669 | 0.610 | 0.749 |
| PubMedBERT (both) + TF-IDF (extra) | mixed | 0.668 | 0.669 | 0.747 |
| PubMedBERT (original) + TF-IDF (extra) | mixed | 0.684 | 0.684 | 0.734 |

- The official mix scored 0.652 at 0.5 on Colab and 0.624 on the local GPU, so expect a few hundredths of variation between runs.
- No clear gain from: 30+ TF-IDF settings, frozen MedCPT or PubMedBERT embeddings, abstract only, frozen layers, other retrieval queries, fewer passages, all sections.

### Ages (number overlap)

| Method | Training data | Min | Max |
|---|---|---|---|
| Always `18 Years` / no maximum | none | 0.705 | 0.587 |
| Rules | none | 0.726 | 0.617 |
| PubMedBERT | original | 0.690 | 0.599 |
| **Rules, then PubMedBERT (official)** | **original** | **0.720** | **0.623** |
| PubMedBERT | extra | 0.729 | 0.642 |
| Rules, then PubMedBERT | extra | 0.729 | 0.636 |
| PubMedBERT | both | 0.723 | 0.627 |
| Rules, then PubMedBERT | both | 0.732 | 0.623 |
| Estimated ceiling of choosing among the candidates | - | 0.786 | 0.681 |

- The only difference from the rules that looks larger than chance is PubMedBERT on extra for the maximum: +0.024, 95% interval +0.003 to +0.045.
- The official version is not clearly better than the rules alone.

## Settings

- **PubMedBERT:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, 3 epochs, learning rate 2e-5, 16 examples per update, 3 seeds averaged.
- **Study type input:** article type, keywords, title and abstract (up to 360 tokens), then the retrieved design passages, 512 tokens in total, class-weighted loss.
- **Age input:** each number in an age sentence is marked and scored as minimum or maximum. Below the threshold the answer is `18 Years` / no maximum.
- **TF-IDF:** title, abstract and methods, logistic regression ([model.py](study_type/model.py)).

## Fold 0 check

Run once on 25 December 2026, on the local GPU, with models that never trained on fold 0 and thresholds fixed on folds 1-4.
Notebook with outputs: [final_methods_colab.ipynb](final_methods_colab.ipynb). Predictions: `data/arch_a/final/` (not in git).

| Field | PubMedBERT only (both) | Official (original) | Simple method alone | Constant answer |
|---|---|---|---|---|
| `study_type` macro-F1 | 0.690 | **0.663** [0.551, 0.759] | 0.683 (TF-IDF) | 0.387 |
| `minimum_age` | 0.738 | **0.738** [0.643, 0.833] | 0.738 (rules) | 0.702 |
| `maximum_age` | 0.631 | **0.643** [0.536, 0.750] | 0.607 (rules) | 0.548 |
| Mean of the three | 0.686 | **0.681** | 0.676 | 0.546 |

- Brackets are 95% intervals. They are wide because fold 0 has 84 articles.
- The scores did not drop from folds 1-4, so the choice of methods did not overfit them.
- Official against both: no clear difference in any field (`study_type` -0.027, interval -0.132 to +0.074).
- Official against the simple methods: no clear difference in `study_type` (-0.020, interval -0.101 to +0.062) or in the maximum age (+0.036, interval 0.000 to +0.083).
- For the minimum age PubMedBERT changed one answer compared with the rules, and the score is the same.
- `study_type` accuracy on fold 0: 0.690 official, 0.702 both.
- One small caveat: the models that produced the fold 1-4 predictions for choosing thresholds had fold 0 articles in their training rows. The models scored on fold 0 never saw them.

**Fold 0 is now used. Do not tune anything on it.**

## Final models and pipeline

[train_final.py](train_final.py) trained both versions on all labelled articles: official on 416, both on 904 (416 + 488 extra). Each version has 6 PubMedBERT models (3 seeds for study type, 3 for ages), 1.3 GB in `models/arch_a/` (not in git).

[pipeline.py](pipeline.py) uses the official version unless told otherwise. Checks:

- **Same inputs:** for the 84 articles of fold 0, the raw NXML gives exactly the inputs of the experiments.
- **Same probabilities:** saved half precision weights change no averaged probability by more than 0.001.
- **Fold 0 end to end**, with official models retrained without it: `study_type` 0.653, `minimum_age` 0.738, `maximum_age` 0.643 after `to_submission_row()`. The notebook gave 0.663, 0.738 and 0.643. Training on a GPU is not exactly repeatable, so `study_type` moved by 0.010.
- **`to_submission_row()` matters:** in 3 articles PubMedBERT gave the minimum age again as the maximum, and that function removes such a maximum. Without it `maximum_age` was 0.607.
- **Speed:** about 0.4 s per article on an RTX 3050 Ti and 6 s on a CPU, offline.

The input archives of the notebooks (`data/colab_*.zip`) are not in git. `train_final.py` builds the same inputs from the prepared data.

## Still to do

1. The team adds conditions, sex and eligibility to `pipeline.py`.
2. Ask the instructor about external data only if the team wants to submit the "both" version.
