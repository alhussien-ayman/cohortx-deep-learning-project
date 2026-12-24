# Experiment — fold 0, iteration 1: enhanced prompt + shared hybrid retrieval

- Date: 2026-12-24
- Branch: `b/enhanced` (base `Architecture_B` @ 1a4367b; changes @ 2026178)
- Config: Qwen2.5-1.5B-Instruct, fp16 (`--no-4bit`), greedy, top-20 passages, fold 0 (84 Train articles)
- Retrieval: shared `Retriever` — BM25 (fold-0-safe stats) + MedCPT, RRF k=60, 5 field query groups, round-robin merge
- Prompt: P1, P3, P4, P5, P6, P7 (no one-shot, no evidence map)

## Official scorer (primary)

| column | baseline (1a4367b) | enhanced | delta |
|---|---|---|---|
| conditions | 41.3 | 30.8 | −10.5 |
| study_type | 86.0 | 83.2 | −2.8 |
| sex | 11.1 | 51.6 | +40.5 |
| minimum_age | 8.3 | 9.5 | +1.2 |
| maximum_age | 56.0 | 54.8 | −1.2 |
| eligibility_criteria | 26.1 | 25.9 | −0.2 |
| **official composite** | **38.1** | **42.6** | **+4.5** |

Per-article composite: 50 up, 26 down, 8 unchanged (of 84).

## Simple diagnostic (secondary)

| column | baseline | enhanced |
|---|---|---|
| conditions token F1 | 28.8 | 20.5 |
| study_type exact | 64.3 | 60.7 |
| sex exact | 2.4 | 46.4 |
| minimum_age overlap | 8.3 | 9.5 |
| maximum_age overlap | 56.0 | 54.8 |
| eligibility token F1 | 4.0 | 0.9 |
| **six-field mean** | **27.3** | **32.1** |

## Observations

- Sex: predicted ALL 48 → sex exact 2.4 → 46.4 %; official 11.1 → 51.6 %. Still 34 "Not Specified".
- conditions and eligibility moved the other way — retrieval and prompt changed together, so the cause is confounded; an ablation (prompt-only on the old retrieval) is the clean next step.
- Ages remain mostly "Not Specified" (min 82/84, max 84/84).
- parse_error 0/84; retrieved passages 20/84 exactly.

Artifacts: `outputs/arch_b_enhanced/` (predictions, retrieval, run_config, simple_evaluation, official_evaluation).
