"""Step 2 - Split an Article into sentences and overlapping passages.

Sentences
    pySBD (Sadvilkar & Neumann, NLP-OSS 2020): a rule-based sentence splitter
    that handles abbreviations ("e.g.", "vs.", "et al.", "Fig.") and numbers
    ("18.5 years") well, needs no model download and is deterministic.

Passages
    Windows of up to `window` consecutive sentences (default 3, stride 1)
    inside one section. Windows may cross paragraph boundaries, because a
    criteria list is usually "Patients were eligible if:" + one item per
    paragraph. They never cross section boundaries. Very long windows are
    shrunk to the word budget unless one sentence alone exceeds it.
    MedCPT's separate 512-token limit also includes the heading.

Every passage keeps the ids of its sentences, its heading and its position,
so any prediction can be traced back to the exact sentences (evidence).

Usage:
    from shared.segment import split_sentences, make_passages
    sentences = split_sentences(article)
    passages = make_passages(article, sentences)
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache

import pysbd

from shared.schema import Article, Passage, Sentence


@lru_cache(maxsize=1)
def _segmenter() -> pysbd.Segmenter:
    return pysbd.Segmenter(language="en", clean=False)


def _join_continuations(parts: list[str]) -> list[str]:
    """Keep detached punctuation and lowercase continuations after 'et al.' in context."""
    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if sentences and re.fullmatch(r"[.,;\u200b\u200c]+", part):
            sentences[-1] += part
        elif sentences and part[0].islower() and re.search(r"\bet al\.$", sentences[-1], re.I):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return sentences


def _split(text: str) -> list[str]:
    try:
        parts = _segmenter().segment(text)
    except Exception:
        logging.getLogger(__name__).warning("pySBD failed, retaining the full paragraph", exc_info=True)
        parts = [text]
    return _join_continuations(parts)


def split_sentences(article: Article) -> list[Sentence]:
    """All sentences of the article in reading order (title, abstract, body)."""
    sentences: list[Sentence] = []
    for sec_idx, section in enumerate(article.sections):
        for par_idx, paragraph in enumerate(section.paragraphs):
            for text in _split(paragraph):
                sentences.append(Sentence(
                    pmcid=article.pmcid,
                    sid=len(sentences),
                    text=text,
                    section_idx=sec_idx,
                    paragraph_idx=par_idx,
                    heading=section.heading,
                    section_type=section.section_type,
                ))
    return sentences


def make_passages(
    article: Article,
    sentences: list[Sentence] | None = None,
    window: int = 3,
    max_words: int = 150,
) -> list[Passage]:
    """Overlapping windows of up to `window` sentences within each section."""
    if sentences is None:
        sentences = split_sentences(article)
    sections = article.sections
    total = max(len(sentences) - 1, 1)

    # group sentences by section, keeping reading order
    groups: dict[int, list[Sentence]] = {}
    for s in sentences:
        groups.setdefault(s.section_idx, []).append(s)

    passages: list[Passage] = []
    for sec_idx, group in groups.items():
        section = sections[sec_idx]
        last_end = -1                              # last sentence id already covered
        for start in range(len(group)):            # every sentence starts a window
            chunk = group[start:start + window]
            # shrink from the end until the window is short enough (keep >= 1 sentence)
            while len(chunk) > 1 and sum(len(s.text.split()) for s in chunk) > max_words:
                chunk = chunk[:-1]
            if chunk[-1].sid <= last_end:          # fully inside the previous window
                continue
            last_end = chunk[-1].sid
            key = tuple(s.sid for s in chunk)
            passages.append(Passage(
                pmcid=article.pmcid,
                pid=len(passages),
                text=" ".join(s.text for s in chunk),
                sentence_ids=list(key),
                heading=section.heading,
                heading_path=section.heading_path,
                section_type=section.section_type,
                position=round(chunk[0].sid / total, 4),
            ))
    return passages
