"""Shared data formats used by every part of the project.

This file is the "contract" between the shared pipeline, Architecture A,
Architecture B, the evaluation and the website. Change it only with the
agreement of the whole team.

    .nxml file --parse--> Article --segment--> list[Sentence], list[Passage]
                                   --retrieve--> top-k Passages per field
    Architecture A / B --> Prediction --postprocess--> submission row
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

# The six target fields, in the order of the submission file.
TARGET_FIELDS = [
    "conditions",
    "study_type",
    "sex",
    "minimum_age",
    "maximum_age",
    "eligibility_criteria",
]

# Canonical section types (used for retrieval filtering and as model features).
SECTION_TYPES = [
    "title",
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "other",
]


@dataclass
class Section:
    """One block of text from the article (an abstract part or a body section)."""

    heading: str                     # e.g. "Inclusion and exclusion criteria"
    heading_path: list[str]          # e.g. ["Methods", "Study population", "Inclusion ..."]
    section_type: str                # one of SECTION_TYPES
    paragraphs: list[str]            # paragraphs; each list item is its own paragraph

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


@dataclass
class Article:
    """A parsed PMC article."""

    pmcid: str                       # digits only, e.g. "10011737"
    title: str = ""
    abstract: list[Section] = field(default_factory=list)
    body: list[Section] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    article_type: str = ""           # JATS article-type attribute, e.g. "research-article"
    subjects: list[str] = field(default_factory=list)   # journal subject categories
    nct_ids: list[str] = field(default_factory=list)    # trial ids found in the text (feature only)

    @property
    def abstract_text(self) -> str:
        return "\n".join(s.text for s in self.abstract)

    @property
    def sections(self) -> list[Section]:
        """Title (as a section) + abstract + body, in reading order."""
        title = [Section("Title", ["Title"], "title", [self.title])] if self.title else []
        return title + self.abstract + self.body

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Article":
        d = dict(d)
        d["abstract"] = [Section(**s) for s in d.get("abstract", [])]
        d["body"] = [Section(**s) for s in d.get("body", [])]
        return cls(**d)


@dataclass
class Sentence:
    """One sentence, with enough location info to highlight it as evidence."""

    pmcid: str
    sid: int                         # sentence index inside the article (reading order)
    text: str
    section_idx: int                 # index into Article.sections
    paragraph_idx: int               # index into that section's paragraphs
    heading: str
    section_type: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Passage:
    """Consecutive sentences from one section, possibly spanning several paragraphs."""

    pmcid: str
    pid: int                         # passage index inside the article
    text: str
    sentence_ids: list[int]          # Sentence.sid values covered by this passage
    heading: str
    heading_path: list[str]
    section_type: str
    position: float                  # 0.0 = start of article, 1.0 = end

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Passage":
        return cls(**d)


@dataclass
class Prediction:
    """The output of an architecture for one article."""

    pmcid: str
    conditions: list[str] = field(default_factory=list)
    study_type: str = ""
    sex: str = ""
    minimum_age: str = ""
    maximum_age: str = ""
    inclusion: list[str] = field(default_factory=list)   # eligibility bullets
    exclusion: list[str] = field(default_factory=list)
    # Optional: field name -> list of Passage.pid used as evidence (for the website).
    evidence: dict[str, list[int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetrievedPassage:
    """A passage returned by retrieval, with its scores."""

    passage: Passage
    score: float                     # fused (RRF) score, higher is better
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
