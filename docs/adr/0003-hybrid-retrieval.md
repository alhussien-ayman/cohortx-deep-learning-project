# ADR 0003. Retrieval switched from NeuML cosine to the shared hybrid retriever

- Status: accepted, 2026-12-24
- Context: the baseline retrieved with one sentence-embedding model (NeuML/pubmedbert-base-embeddings), one natural-language query per field, cosine similarity, then a round-robin merge. `shared/retrieve.py` already implements a hybrid retriever (BM25 + MedCPT, fused with RRF) that the baseline did not use.
- Decision: use `shared.retrieve.Retriever` with use_dense=True and validation_fold=args.fold on Train, and its per-field query groups (eligibility, age, sex, conditions, study_type). Keep the round-robin merge of the per-field rankings into 20 unique passages. Remove the NeuML encoder and its embedding CLI arguments. There is no fallback retriever.
- Consequences: retrieval needs the MedCPT encoders, downloaded on first use, and `data/bm25_stats*.json`. Validation runs use fold-safe BM25 statistics. The run_config records the retrieval description and the shared query groups.
