# Architecture B. One generative model (members 4 and 5)

`baseline.py` is the Architecture B pipeline:

1. shared hybrid retrieval (`shared/retrieve.py`: BM25 + MedCPT, fused with RRF),
2. round-robin merge of the per-field rankings into 20 unique passages,
3. one Qwen2.5-1.5B-Instruct call that writes all six CohortX fields as JSON,
4. `shared.postprocess.to_submission_row` normalisation.

Run from the repo root after `scripts/prepare_data.py`:

    python arch_b/baseline.py --split Train --fold 0 --limit 5
    python arch_b/baseline.py --split Train --fold 0 --limit 0
    python arch_b/baseline.py --split Test --limit 0

Evaluation:

    python scripts/evaluate_simple.py  --predictions outputs/arch_b_baseline/predictions.jsonl --gold-xlsx data/Task_1.xlsx --split Train
    python scripts/evaluate_official.py --predictions outputs/arch_b_baseline/predictions.jsonl --gold-xlsx data/Task_1.xlsx --split Train

## QLoRA SFT (folds 1–4, evaluated on fold 0)

    python arch_b/sft_build.py        # folds 1-4 only -> data/sft_train.jsonl (completion-only loss)
    python arch_b/sft_train.py --out sft_out --epochs 3 --max-len 4096   # ~2 h on one T4
    python arch_b/baseline.py --split Train --fold 0 --limit 0 --no-4bit \
        --adapter sft_out/epoch3 --no-repeat-ngram-size 8 \
        --output-dir outputs/arch_b_sft_epoch3_guard

Fold-0 official composite: 42.6 from the prompt-only run, 50.2 from SFT epoch 3, 63.6 from SFT with the guard.
`--no-repeat-ngram-size N` turns on a generated-only n-gram LogitsProcessor. HF's builtin
`no_repeat_ngram_size` also inspects the prompt. Full numbers: `docs/experiments/2026-12-25-fold0-sft.md`.
