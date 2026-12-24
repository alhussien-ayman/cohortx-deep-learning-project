# ADR 0001 — The official CohortX Task 1 scorer is the primary metric

- **Status**: Accepted (2026-12-24)
- **Context**: The branch had only `scripts/evaluate_simple.py` — a lightweight diagnostic (word-token F1, exact match, numeric overlap). The competition scored submissions with a different, continuous metric (BioBERT cosine similarity, number-set overlap, FM3S).
- **Decision**: Add `scripts/official_scorer.py`, a faithful mirror of the released scorer from `csisc/CohortX` (`CohortX_Task_1.ipynb`), and `scripts/evaluate_official.py` as the CLI. Official composite is the primary metric; the simple diagnostic is kept as a secondary, dependency-free sanity check.
- **Consequences**: Scoring requires the heavy stack (spaCy `en_core_web_sm`, nltk wordnet, word2number, sentence-transformers with the `pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb` model); the scorer degrades gracefully (prints what is missing) when it is absent. Official numbers are not comparable to the simple diagnostic (partial credit from cosine similarity inflates e.g. study_type).
