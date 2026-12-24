# ADR 0002 — Prompt enhancements for the Qwen Architecture B prompt

- **Status**: Accepted (2026-12-24)
- **Context**: The baseline prompt produced near-constant "Not Specified" for sex, ages and eligibility on fold 0 (sex 79/84, min-age 83/84, max-age 82/84 NS; study_type INTERVENTIONAL in 79/84; conditions the one field with content).
- **Decision**: Apply selected enhancements (P1, P3, P4, P5, P6, P7):
  - P1 — explicit decision rules: sex ALL when both sexes enrol or no restriction; study_type design cues; ages from threshold patterns.
  - P3 — replace "Do not guess" with "prefer the most specific answer the passages support; Not Specified only when no passage addresses the field".
  - P4 — positive conditions rule (name the disease when the study population is described).
  - P5 — age threshold pattern rule with the exact number+unit.
  - P6 — trim the schema examples.
  - P7 — drop the `evidence` map from the prompt and schema.
  - **Not** applied: P2 one-shot example (excluded by the prompt-set choice), P8 per-field LLM calls (pipeline change, reserved).
- **Consequences**: Prompt is shorter (no evidence block) and carries explicit target rules; the JSON schema has six keys. Re-measure on fold 0 with the official scorer before accepting the change.
