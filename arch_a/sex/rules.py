"""Sex extractor for Architecture A: high-precision rules on top of the ALL prior.

Evidence (416 train articles):
  * gold is ALL in 86.3%, MALE 7.2%, FEMALE 6.5%.
  * Explicit sentences ("only men", "all patients were women") occur in 1 of
    the 57 non-ALL articles, so text patterns alone find almost nothing.
  * The signal is the disease: prostate/testis -> MALE; ovary/uterus/pregnancy
    -> FEMALE. Breast cancer is ambiguous (15 FEMALE vs 9 ALL in train).
  * Looking only at the title + author keywords (where the study's own topic
    is named) beats also scanning the abstract, which mentions many
    side topics: accuracy 92.8% vs 90.9% on train.

Decision rule from the metric: a wrong label still earns the cosine between
the two label embeddings, and a right one earns 1. Both moves change the
score by the same amount, so overriding ALL pays off whenever the rule is
right more than half the time. Every variant is checked with 5-fold CV.
"""
from __future__ import annotations

import re
from typing import Optional, Sequence

from shared.schema import Article

MALE_TERMS = re.compile(
    r"prostat|testic|testis|testes|seminoma|penile|penis|erectile|azoosperm|"
    r"\bonly (men|males?)\b|\b(men|males) only\b|\ball (patients|participants|subjects) were (men|male)\b",
    re.I)
# Word starts matter: a bare "uter" also matches "computer" and "deuterium",
# and a bare "ovar" matches "covariates".
FEMALE_TERMS = re.compile(
    r"\bovar|\b(?:intra|extra)?uter|cervical cancer|cervix|endometri|pregnan|eclampsia|placent|menopaus|"
    r"vulv|vagin|gestation|obstetric|caesarean|cesarean|fetal|foetal|breech|"
    r"pelvic organ prolapse|gyn(a)?ecolog|"
    r"\bonly (women|females?)\b|\b(women|females) only\b|\ball (patients|participants|subjects) were (women|female)\b",
    re.I)
BREAST_TERMS = re.compile(r"breast|mammo|trastuzumab|pertuzumab|\bher2\b", re.I)


def sex_text(article: Article, conditions: Optional[Sequence[str]] = None,
             use_abstract: bool = False) -> str:
    parts = [article.title, " ; ".join(article.keywords)]
    if conditions:
        parts.append(" ; ".join(conditions))
    if use_abstract:
        parts.append(article.abstract_text)
    return " \n ".join(parts)


def predict_sex(article: Article, conditions: Optional[Sequence[str]] = None,
                use_breast: bool = True, use_abstract: bool = False) -> str:
    """MALE / FEMALE only when exactly one side has evidence; otherwise ALL."""
    text = sex_text(article, conditions, use_abstract)
    male = bool(MALE_TERMS.search(text))
    female = bool(FEMALE_TERMS.search(text)) or (use_breast and bool(BREAST_TERMS.search(text)))
    if male and not female:
        return "MALE"
    if female and not male:
        return "FEMALE"
    return "ALL"
