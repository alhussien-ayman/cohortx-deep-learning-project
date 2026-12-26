# ADR 0001. The official CohortX Task 1 scorer is the primary metric

- Status: accepted, 2026-12-24
- Context: the branch had only `scripts/evaluate_simple.py`, a lightweight diagnostic that used word-token F1, exact match and numeric overlap. The competition scored submissions with a different continuous metric: BioBERT cosine similarity, number-set overlap and FM3S.
- Decision: add `scripts/official_scorer.py`, a faithful mirror of the released scorer from `csisc/CohortX` (`CohortX_Task_1.ipynb`), and `scripts/evaluate_official.py` as its CLI. The official composite is the primary metric. The simple diagnostic stays as a secondary sanity check with no dependencies.
- Consequences: scoring needs spaCy `en_core_web_sm`, nltk wordnet, word2number and sentence-transformers with the `pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb` model. The scorer prints what is missing and continues when the stack is absent. Official numbers and simple-diagnostic numbers are not comparable, because cosine-similarity partial credit inflates fields such as study_type.
