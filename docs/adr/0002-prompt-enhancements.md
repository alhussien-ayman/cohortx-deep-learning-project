# ADR 0002. Prompt changes for the Qwen Architecture B prompt

- Status: accepted, 2026-12-24
- Context: on fold 0 the baseline prompt returned "Not Specified" for most rows: sex 79/84, minimum_age 83/84, maximum_age 82/84. It called 79/84 studies INTERVENTIONAL. Conditions was the only field with content.
- Decision: apply P1, P3, P4, P5, P6 and P7.
  - P1 adds decision rules: sex is ALL when both sexes enrol or the article sets no restriction; study_type follows design cues; ages follow threshold patterns.
  - P3 replaces "Do not guess" with "prefer the most specific answer the passages support; Not Specified only when no passage addresses the field".
  - P4 adds the positive conditions rule: name the disease when the study population is described.
  - P5 adds the age-threshold rule with the exact number and unit.
  - P6 trims the schema examples.
  - P7 drops the `evidence` map from the prompt and the schema.
  - P2 (one-shot example) and P8 (per-field LLM calls) are not applied. P2 was excluded by the prompt-set choice. P8 changes the pipeline and is reserved for later.
- Consequences: the prompt is shorter because the evidence block is gone, and it carries explicit target rules. The JSON schema has six keys. Measure again on fold 0 with the official scorer before accepting the change.
