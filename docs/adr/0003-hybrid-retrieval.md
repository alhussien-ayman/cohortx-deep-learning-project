# ADR 0003 — Retrieval switched from NeuML cosine to the shared hybrid retriever

- **Status**: Accepted (2026-12-24)
- **Context**: The baseline retrieved with a single sentence-embedding model (NeuML/pubmedbert-base-embeddings), one natural-language query per field, cosine similarities, round-robin merge. `shared/retrieve.py` already implements a hybrid retriever (BM25 + MedCPT, fused with RRF) that the baseline deliberately did not use.
- **Decision**: Use `shared.retrieve.Retriever` (use_dense=True, validation_fold=args.fold on Train) and its per-field query groups (eligibility, age, sex, conditions, study_type). Keep round-robin merging of the per-field rankings into 20 unique passages. Remove the NeuML encoder and its embedding CLI args; no fallback retriever.
- **Consequences**: Retrieval depends on the MedCPT encoders (downloaded on first use) and on `data/bm25_stats*.json`; validation runs use fold-safe BM25 statistics. The run_config records the retrieval description and the shared query groups.
