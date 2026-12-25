"""Rule baseline for minimum and maximum eligible age.

A stated limit is used when a sentence is about eligibility. Otherwise the
defaults are the most common training answers: 18 Years and no maximum.

    minimum, maximum, evidence = predict_ages(article)
"""
from __future__ import annotations

import re
from typing import Optional

from shared.postprocess import age_in_years, normalize_age
from shared.schema import Article, Sentence
from shared.segment import split_sentences

DEFAULT_MINIMUM = "18 Years"
DEFAULT_MAXIMUM = ""                    # to_submission_row() writes "Not Specified"

_NUM = r"(\d{1,3}(?:\.\d+)?)(?![\d.]*\d)"
_UNIT = r"(?:[\s-]*(years?|yrs?|y|months?|weeks?|days?)\b)"
_OLD = r"(?:[\s-]*(?:old|of age))?"
_AT_LEAST = r"(?:≥|>=?|⩾|at least|over|above|older than|greater than|more than|minimum(?: age)?(?: of)?|minimal age of)"
_AT_MOST = r"(?:≤|<=?|⩽|at most|under|below|younger than|less than|up to|maximum(?: age)?(?: of)?)"
_THE_AGE = r"\s*(?:the age of\s*)?"

_RANGE = re.compile(rf"(?<![\d.]){_NUM}{_UNIT}?{_OLD}\s*(?:-|to|and|through)\s*{_NUM}{_UNIT}?", re.I)
_LIMITS = [
    ("min", re.compile(rf"{_AT_LEAST}{_THE_AGE}{_NUM}{_UNIT}?", re.I)),
    ("max", re.compile(rf"{_AT_MOST}{_THE_AGE}{_NUM}{_UNIT}?", re.I)),
    ("min", re.compile(rf"(?<![\d.]){_NUM}{_UNIT}?{_OLD}\s*(?:or|and)\s*(?:older|over|above|more)\b", re.I)),
    ("max", re.compile(rf"(?<![\d.]){_NUM}{_UNIT}?{_OLD}\s*(?:or|and)\s*(?:younger|under|below|less)\b", re.I)),
]
# An age word must sit close to the number, so durations and BMI do not match.
_AGE_BEFORE = re.compile(r"\b(?:age[ds]?|older|younger)\b[^.;]{0,25}$", re.I)
_AGE_INSIDE = re.compile(r"\b(?:age|old|older|younger)\b", re.I)
_AGE_AFTER = re.compile(r"^[\s-]*(?:old\b|of age\b|years? old\b|years? of age\b)", re.I)
# Observed ages, pregnancy ages, risk factors and cited studies are not limits of this cohort.
_NOT_A_LIMIT = re.compile(r"\b(?:mean|median|average|SD|IQR|onset|age range|gestational|post-?conceptual|"
                          r"post-?menstrual|risk factors?)\b|±|\bet al\b", re.I)
# "included" is left out because "Exclusion criteria included ..." is common.
_SWITCH = re.compile(r"\b(inclusion|eligib|exclu|ineligib)", re.I)
_ELIGIBILITY = re.compile(r"inclusion|included|exclu|eligib|criteria|recruit|enrol", re.I)
_CRITERIA_HEADING = re.compile(r"inclusion|exclusion|eligib|criteria", re.I)
_SECTIONS = {"title", "abstract", "methods", "other"}


def _is_excluded(text: str, start: int, end: int, default: bool) -> bool:
    """The nearest label before the number wins, then a later 'were excluded/included'."""
    before = list(_SWITCH.finditer(text, 0, start))
    if before:
        return before[-1][1].lower() in ("exclu", "ineligib")
    if re.search(r"^[^.;]*\b(?:excluded|ineligible|not eligible)\b", text[end:], re.I):
        return True
    if re.search(r"^[^.;]*\b(?:were|was|are) (?:included|eligible|enrolled|recruited)\b", text[end:], re.I):
        return False
    return default


def find_limits(text: str, excluded: bool = False) -> tuple[Optional[str], Optional[str]]:
    """First stated minimum and maximum age. `excluded` means an exclusion heading."""
    text = re.sub(r"[–—−]", "-", text)
    if _NOT_A_LIMIT.search(text):
        return None, None
    found: dict[str, str] = {}

    def about_age(m: re.Match) -> bool:
        return bool(_AGE_BEFORE.search(text[:m.start()]) or _AGE_INSIDE.search(m[0])
                    or _AGE_AFTER.search(text[m.end():]))

    for m in _RANGE.finditer(text):
        low, low_unit, high, high_unit = m.groups()
        if about_age(m) and float(low) < float(high) and not _is_excluded(text, m.start(), m.end(), excluded):
            unit = high_unit or low_unit or "years"
            found.setdefault("min", normalize_age(f"{low} {low_unit or unit}"))
            found.setdefault("max", normalize_age(f"{high} {unit}"))
    for side, pattern in _LIMITS:
        for m in pattern.finditer(text):
            if not about_age(m):
                continue
            if _is_excluded(text, m.start(), m.end(), excluded):
                target = "max" if side == "min" else "min"
            else:
                target = side
            found.setdefault(target, normalize_age(f"{m[1]} {m[2] or 'years'}"))
    return found.get("min"), found.get("max")


def predict_ages(article: Article, sentences: Optional[list[Sentence]] = None,
                 ) -> tuple[str, str, dict[str, int]]:
    """(minimum, maximum, evidence), where evidence maps a field to its Sentence.sid."""
    candidates = []
    for s in sentences if sentences is not None else split_sentences(article):
        path = " > ".join(article.sections[s.section_idx].heading_path)
        if s.section_type in _SECTIONS and _ELIGIBILITY.search(f"{path} {s.text}"):
            # Criteria sections are more reliable than a passing mention.
            candidates.append((not _CRITERIA_HEADING.search(path), s.sid, path, s.text))

    limits: dict[str, str] = {}
    evidence: dict[str, int] = {}
    for _, sid, path, text in sorted(candidates):
        labels = _SWITCH.findall(path)
        excluded = bool(labels) and labels[-1].lower() in ("exclu", "ineligib")
        for name, value in zip(("minimum_age", "maximum_age"), find_limits(text, excluded)):
            if value and name not in limits:
                limits[name], evidence[name] = value, sid

    maximum = limits.get("maximum_age", DEFAULT_MAXIMUM)
    minimum = limits.get("minimum_age")
    if minimum is None:
        years = age_in_years(maximum)
        minimum = "" if years is not None and years <= 18 else DEFAULT_MINIMUM
    return minimum, maximum, evidence
