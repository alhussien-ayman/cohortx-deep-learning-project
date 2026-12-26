# ADR 0005. QLoRA SFT on folds 1–4 with a generated-only n-gram decoding guard

- Status: accepted, 2026-12-25
- Context: the prompt-only iteration reached 42.6 official composite on fold 0. Labels for folds 1–4 are available without touching fold 0, so we can fine-tune the same Qwen2.5-1.5B-Instruct on those folds and keep fold 0 as the held-out evaluation.
- Decision:
  - Build the SFT data from folds 1–4 only. `arch_b/sft_build.py` writes `data/sft_train.jsonl` with 332 examples and applies completion-only loss to the JSON answer. Fold 0 labels never enter training.
  - Train QLoRA adapters with `arch_b/sft_train.py` (4-bit NF4, r=16, α=32, lr 1e-4, 3 epochs, max_len 4096). Evaluate fold 0 with `--adapter sft_out/epoch3`.
  - Keep greedy decoding and add an optional generated-only n-gram guard (`--no-repeat-ngram-size N`), a custom LogitsProcessor in `arch_b/baseline.py`. It is off by default; N=0 keeps the previous behaviour. The guard inspects generated tokens only. HF's builtin also looks at the prompt and would block quoting the retrieved passages.
  - Do not repair JSON (ADR 0004 holds). Failed parses stay visible as `parse_error`.
- Consequences: fold-0 official composite went from 42.6 to 50.2 with SFT and no guard, then to 63.6 with the guard. parse_error went from 21/84 to 5/84. The remaining 5 are semantic loops that an n-gram ban cannot catch. study_type dropped from 83.2 to 78.6 official. Details: `docs/experiments/2026-12-25-fold0-sft.md`.
