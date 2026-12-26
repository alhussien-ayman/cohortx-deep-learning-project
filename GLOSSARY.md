# Glossary

- **CohortX Task 1**: benchmark task. From one PMC full-text article in NXML, extract six cohort-selection fields.
- **Six fields**: `conditions`, `study_type`, `sex`, `minimum_age`, `maximum_age`, `eligibility_criteria`.
- **Submission row**: the seven-column submission record: `pmcids` plus the six fields.
- **"Not Specified"**: the canonical value when the article does not determine a field; an empty list for list fields.
- **Passage**: a consecutive sentence window of 1 to 3 sentences within one section, at most 150 words, with heading path, section type and position. Passages are the unit of retrieval and of prompt evidence.
- **Round-robin merge**: selection rule that takes the top-ranked passage of each retrieval field, then the 2nd-ranked of each, and so on, until it has 20 unique passages.
- **Hybrid retriever**: the shared `Retriever`. BM25 and MedCPT rankings are fused with RRF.
- **BM25**: lexical bag-of-words score with term-frequency saturation (k1 = 1.2) and length normalisation (b = 0.75).
- **MedCPT**: dual-encoder dense retriever with a query encoder and an article encoder, trained on PubMed search logs.
- **RRF (Reciprocal Rank Fusion)**: rank-only fusion; score = Σ 1 / (60 + rank).
- **Official composite**: competition score, the mean over the six columns; each column is a mean over articles. Column criteria: BioBERT cosine similarity for conditions, study_type and sex; number-set overlap for ages; FM3S per inclusion and exclusion section for eligibility_criteria.
- **FM3S**: eligibility text similarity with WordNet Lin noun similarity, tense-matched verb similarity and acronym similarity, non-linearly aggregated and capped at 1.0.
- **Simple diagnostic**: lightweight scorer with token F1, exact match and numeric overlap. Not the official metric.
