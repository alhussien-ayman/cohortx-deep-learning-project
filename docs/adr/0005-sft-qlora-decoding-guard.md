# ADR 0005 — QLoRA SFT on folds 1–4 + generated-only n-gram decoding guard

- **Status**: Accepted (2026-12-25)
- **Context**: The prompt-only iteration reached 42.6 official composite on fold 0. Folds 1–4
  labels are available without touching fold 0, so we can supervised-fine-tune the same
  Qwen2.5-1.5B-Instruct on those folds and keep fold 0 as the held-out evaluation.
- **Decision**:
  - Build SFT data from folds 1–4 only (`arch_b/sft_build.py` → `data/sft_train.jsonl`, 332
    examples; completion-only loss on the JSON answer). Fold 0 labels never enter training.
  - Train QLoRA adapters (`arch_b/sft_train.py`: 4-bit NF4, r=16, α=32, lr 1e-4, 3 epochs,
    max_len 4096) and evaluate fold 0 with `--adapter sft_out/epoch3`.
  - Decoding stays greedy. Add an optional generated-only n-gram guard
    (`--no-repeat-ngram-size N`, custom LogitsProcessor in `arch_b/baseline.py`), off by
    default (1.0/0 keep the previous behaviour). It only inspects generated tokens; HF's
    builtin also looks at the prompt and would block quoting the retrieved passages.
  - No JSON repair (ADR 0004 holds): failed parses stay visible as `parse_error`.
- **Consequences**: fold-0 official composite 42.6 → 50.2 (SFT, no guard) → 63.6 (SFT + guard);
  parse_error 21/84 → 5/84. Remaining 5 are semantic loops not catchable by n-gram bans.
  study_type drops 83.2 → 78.6 official. Details: `docs/experiments/2026-12-25-fold0-sft.md`.
