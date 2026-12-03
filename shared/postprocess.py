"""Step 5 - Check and format a Prediction into a valid submission row.

Both architectures go through this step, so every output follows the same
rules. The rules come directly from the official CohortX scorer
(github.com/csisc/CohortX, CohortX_Task_1.ipynb):

  * conditions  -> a non-empty JSON list of strings (parsed with literal_eval)
  * study_type  -> INTERVENTIONAL | OBSERVATIONAL
  * sex         -> ALL | MALE | FEMALE
  * ages        -> "<number> <Unit>" or "Not Specified" (the scorer compares numbers only)
  * eligibility -> the scorer splits the text on "Inclusion Criteria" /
                   "Exclusion Criteria" and scores each part separately; an
                   EMPTY part scores 0. So both headers are always written, a
                   part is never empty, and those header phrases are removed
                   from inside the bullets (otherwise the scorer would split
                   the text in the wrong place).
"""
from __future__ import annotations

import json
import re
from typing import Iterable, Optional, Union

from shared.schema import Prediction

STUDY_TYPES = ("INTERVENTIONAL", "OBSERVATIONAL")
SEXES = ("ALL", "MALE", "FEMALE")
NOT_SPECIFIED = "Not Specified"

# Used only when a section would otherwise be empty (an empty section scores 0).
DEFAULT_INCLUSION = ["Patients diagnosed with the condition under study"]
DEFAULT_EXCLUSION = ["Patients unable or unwilling to provide informed consent"]

_UNITS = {"year": "Year", "yr": "Year", "y": "Year", "month": "Month", "mo": "Month",
          "week": "Week", "wk": "Week", "day": "Day", "d": "Day", "hour": "Hour", "h": "Hour"}
_UNIT_IN_YEARS = {"Year": 1.0, "Month": 1 / 12, "Week": 1 / 52, "Day": 1 / 365, "Hour": 1 / 8760}
_HEADER_PHRASE = re.compile(r"(?i)\b(inclusion|exclusion)\s+criter(?:ia|ion)\b")
_BULLET = re.compile(r"^\s*(?:[-*•·▪◦]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")


# --------------------------------------------------------------------------- #
# Single fields
# --------------------------------------------------------------------------- #
def normalize_study_type(value: Optional[str], default: str = "INTERVENTIONAL") -> str:
    v = (value or "").strip().upper()
    if v.startswith("INTERV"):
        return "INTERVENTIONAL"
    if v.startswith("OBSERV"):
        return "OBSERVATIONAL"
    return default


def normalize_sex(value: Optional[str], default: str = "ALL") -> str:
    v = (value or "").strip().upper()
    if v in ("MALE", "MEN", "M"):
        return "MALE"
    if v in ("FEMALE", "WOMEN", "F"):
        return "FEMALE"
    if v in ("ALL", "BOTH"):
        return "ALL"
    return default


def normalize_age(value: Union[str, int, float, None]) -> str:
    """18 -> '18 Years'; '6 months' -> '6 Months'; None / '' / 'N/A' -> 'Not Specified'."""
    if value is None:
        return NOT_SPECIFIED
    if isinstance(value, (int, float)):
        number, unit = value, "Year"
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*([a-zA-Z]*)", str(value))
        if not m:
            return NOT_SPECIFIED
        number = float(m.group(1))
        raw_unit = m.group(2).lower().rstrip("s") or "year"
        unit = _UNITS.get(raw_unit, "Year")
    number = int(number) if float(number).is_integer() else round(float(number), 1)
    return f"{number} {unit}{'' if number == 1 else 's'}"


def age_in_years(age: str) -> Optional[float]:
    m = re.match(r"(\d+(?:\.\d+)?) (\w+?)s?$", age or "")
    return float(m.group(1)) * _UNIT_IN_YEARS.get(m.group(2), 1.0) if m else None


def fix_age_order(minimum: str, maximum: str) -> tuple[str, str]:
    """If min >= max the maximum is unreliable: keep the minimum, drop the maximum."""
    lo, hi = age_in_years(minimum), age_in_years(maximum)
    if lo is not None and hi is not None and lo >= hi:
        return minimum, NOT_SPECIFIED
    return minimum, maximum


def format_conditions(conditions: Iterable[str], fallback: str = "Not Specified") -> str:
    """De-duplicated JSON list; never empty."""
    seen, out = set(), []
    for c in conditions or []:
        c = re.sub(r"\s+", " ", str(c)).strip(" .;,")
        if c and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return json.dumps(out or [fallback], ensure_ascii=False)


# --------------------------------------------------------------------------- #
# Eligibility
# --------------------------------------------------------------------------- #
def clean_criterion(text: str) -> str:
    """One criterion: no leading bullet/number, no header phrase, single spaces."""
    text = _BULLET.sub("", text)
    text = _HEADER_PHRASE.sub(lambda m: f"{m.group(1)} requirement", text)
    return re.sub(r"\s+", " ", text).strip()


def format_eligibility(
    inclusion: Iterable[str],
    exclusion: Iterable[str],
    default_inclusion: Optional[list[str]] = None,
    default_exclusion: Optional[list[str]] = None,
) -> str:
    """Registry-style text with BOTH sections always present and non-empty.

    Inclusion Criteria:

    * ...

    Exclusion Criteria:

    * ...
    """
    inc = [c for c in (clean_criterion(x) for x in inclusion or []) if c]
    exc = [c for c in (clean_criterion(x) for x in exclusion or []) if c]
    inc = inc or list(default_inclusion or DEFAULT_INCLUSION)
    exc = exc or list(default_exclusion or DEFAULT_EXCLUSION)
    return ("Inclusion Criteria:\n\n" + "\n".join(f"* {c}" for c in inc) +
            "\n\nExclusion Criteria:\n\n" + "\n".join(f"* {c}" for c in exc))


# --------------------------------------------------------------------------- #
# Whole prediction
# --------------------------------------------------------------------------- #
SUBMISSION_COLUMNS = ["pmcids", "conditions", "study_type", "sex",
                      "minimum_age", "maximum_age", "eligibility_criteria"]


def to_submission_row(pred: Prediction) -> dict:
    """Validated row with the 7 submission columns."""
    minimum, maximum = fix_age_order(normalize_age(pred.minimum_age or None),
                                     normalize_age(pred.maximum_age or None))
    return {
        "pmcids": pred.pmcid,
        "conditions": format_conditions(pred.conditions),
        "study_type": normalize_study_type(pred.study_type),
        "sex": normalize_sex(pred.sex),
        "minimum_age": minimum,
        "maximum_age": maximum,
        "eligibility_criteria": format_eligibility(pred.inclusion, pred.exclusion),
    }
