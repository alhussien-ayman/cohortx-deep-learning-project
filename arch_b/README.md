# Architecture B — one generative model (Members 4-5)

`baseline.py` is the Architecture B pipeline:

1. shared hybrid retrieval (`shared/retrieve.py`: BM25 + MedCPT, fused with RRF),
2. round-robin merge of the per-field rankings into 20 unique passages,
3. one Qwen2.5-1.5B-Instruct call that writes all six CohortX fields as JSON,
4. `shared.postprocess.to_submission_row` normalisation.

Run (from the repo root, after `scripts/prepare_data.py`):

    python arch_b/baseline.py --split Train --fold 0 --limit 5
    python arch_b/baseline.py --split Train --fold 0 --limit 0
    python arch_b/baseline.py --split Test --limit 0

Evaluation:

    python scripts/evaluate_simple.py  --predictions outputs/arch_b_baseline/predictions.jsonl --gold-xlsx data/Task_1.xlsx --split Train
    python scripts/evaluate_official.py --predictions outputs/arch_b_baseline/predictions.jsonl --gold-xlsx data/Task_1.xlsx --split Train
