# Study type and ages: results

## Final solution

Trained on the original Kaggle articles only.

| Field | Method | Folds 1-4 | Fold 0 (final) |
|---|---|---|---|
| `study_type` | PubMedBERT + TF-IDF | 0.659 | **0.663** |
| `minimum_age` | Rules, then PubMedBERT | 0.729 | **0.738** |
| `maximum_age` | Rules, then PubMedBERT | 0.620 | **0.643** |

- **Metrics:** macro-F1 for `study_type`, number overlap for ages. PubMedBERT averages 3 seeds.
- **Protocol:** methods and thresholds were chosen on folds 1-4 (332 articles). Fold 0 (84 articles) was scored once, by models that never saw it. Do not tune on it.

## Fold 0 comparison

| Field | Official | PubMedBERT only, with extra data | Simple method alone | Constant answer |
|---|---|---|---|---|
| `study_type` | 0.663 [0.551, 0.759] | 0.690 | 0.683 (TF-IDF) | 0.387 |
| `minimum_age` | 0.738 [0.643, 0.833] | 0.738 | 0.738 (rules) | 0.702 |
| `maximum_age` | 0.643 [0.536, 0.750] | 0.631 | 0.607 (rules) | 0.548 |
| Mean | 0.681 | 0.686 | 0.676 | 0.546 |

- **PubMedBERT is not clearly better than TF-IDF or the rules alone.** The differences can be chance: the 95% intervals in brackets are wide.
- **Extra data did not clearly help,** so leaving it out costs little.

## Data

| Name | Articles | Use |
|---|---|---|
| original | 416 from Kaggle | Training and all scoring |
| extra | 488 from `arm_c.zip` | Training only, never scored |
| both | original + extra | Training only |

- **Kaggle forbids external data** ([host's answer](https://www.kaggle.com/competitions/cohort-x-task-1/discussion/714805)), so results with extra data are an experiment and must not be submitted.
- **Labels come from ClinicalTrials.gov, not from the article.** About half of the articles only cite a paper of the labelled trial, so a label can contradict the text. Do not correct labels by hand.

## All experiments (folds 1-4)

**Study type, macro-F1.** "Tuned" means the threshold was chosen on the other folds.

| Method | Training data | At 0.5 | Tuned |
|---|---|---|---|
| Always INTERVENTIONAL | - | 0.389 | - |
| TF-IDF | original | 0.628 | 0.648 |
| TF-IDF | extra | 0.678 | 0.678 |
| TF-IDF | both | 0.649 | 0.622 |
| PubMedBERT | original | 0.623 | 0.583 |
| PubMedBERT | extra | 0.579 | 0.642 |
| PubMedBERT | both | 0.652 | 0.664 |
| **PubMedBERT + TF-IDF (official)** | **original** | 0.624 | **0.659** |
| PubMedBERT + TF-IDF | extra | 0.590 | 0.651 |
| PubMedBERT + TF-IDF | both | 0.669 | 0.610 |

No clear gain from other TF-IDF settings, frozen embeddings, frozen layers, other retrieval queries, or more or fewer passages.

**Ages, number overlap**

| Method | Training data | Min | Max |
|---|---|---|---|
| Always `18 Years` / no maximum | - | 0.705 | 0.587 |
| Rules | - | 0.726 | 0.617 |
| PubMedBERT | original | 0.717 | 0.593 |
| PubMedBERT | extra | 0.729 | 0.642 |
| PubMedBERT | both | 0.723 | 0.627 |
| **Rules, then PubMedBERT (official)** | **original** | **0.729** | **0.620** |
| Rules, then PubMedBERT | extra | 0.729 | 0.636 |
| Rules, then PubMedBERT | both | 0.732 | 0.623 |

## Notes for using the pipeline

- Pass predictions through `to_submission_row()`. It removes a maximum age that is not above the minimum.
- Retraining gives slightly different scores: `study_type` on fold 0 was 0.653 the second time.
- Settings are in [train_final.py](train_final.py) and [inputs.py](inputs.py), thresholds in [pipeline.py](pipeline.py), and outputs in [final_methods_colab.ipynb](final_methods_colab.ipynb).
