# GLOSSARY

- **CohortX Task 1** — benchmark task: from one PMC full-text article (NXML), extract six cohort-selection fields.
- **Six fields** — `conditions`, `study_type`, `sex`, `minimum_age`, `maximum_age`, `eligibility_criteria`.
- **Submission row** — the seven-column submission record: `pmcids` + the six fields.
- **"Not Specified"** — the canonical value when the article does not determine a field (empty list for list fields).
- **Passage** — consecutive sentence window (1–3 sentences within one section, ≤150 words) with heading path, section type and position; the unit of retrieval and of prompt evidence.
- **Round-robin merge** — selection rule that takes the top-ranked passage of each retrieval field, then the 2nd-ranked of each, and so on, until 20 unique passages are chosen.
- **Hybrid retriever** — the shared `Retriever`: BM25 and MedCPT rankings fused with RRF.
- **BM25** — lexical bag-of-words score with term-frequency saturation (k1 = 1.2) and length normalisation (b = 0.75).
- **MedCPT** — dual-encoder dense retriever (query encoder + article encoder) trained on PubMed search logs.
- **RRF (Reciprocal Rank Fusion)** — rank-only fusion: score = Σ 1 / (60 + rank).
- **Official composite** — competition score: mean over the six columns, each column a mean over articles. Column criteria: BioBERT cosine similarity (conditions, study_type, sex), number-set overlap (ages), FM3S per inclusion/exclusion section (eligibility_criteria).
- **FM3S** — eligibility text similarity: WordNet Lin noun similarity + tense-matched verb similarity + acronym similarity, non-linear aggregate, capped at 1.0.
- **Simple diagnostic** — lightweight diagnostic scorer (token F1, exact match, numeric overlap); not the official metric.
