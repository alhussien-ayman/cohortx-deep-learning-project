"""Eligibility-only FM3S from the CohortX Task 1 scorer.

Reference: https://github.com/csisc/CohortX/blob/main/CohortX_Task_1.ipynb
"""

from __future__ import annotations

import re
from functools import cache, lru_cache
from itertools import pairwise

import spacy
from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import Synset
from spacy.lang.en.stop_words import STOP_WORDS
from spacy.tokens import Doc

_HEADER = re.compile(r"(?<![a-z])(inclusion|exclusion)\s+criter(?:ia|ion)\s*[:-]?", re.I)
_STOP = {word.lower() for word in STOP_WORDS} | {"’", "'", "''", "``", "--", "according"}
_VERB_STOP = set(
    "be am is are was were been being have has had having do does did doing "
    "say says said tell tells told according".split()
)


def split_criteria(text: str) -> tuple[str, str]:
    """Combine repeated sections. Unheaded text counts as inclusion."""
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    parts = {"inclusion": [], "exclusion": []}
    headers = list(_HEADER.finditer(text))
    if not headers:
        parts["inclusion"].append(text)
    for i, match in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        parts[match[1].lower()].append(text[match.end():end])
    inclusion = " ".join(parts["inclusion"])
    exclusion = " ".join(parts["exclusion"])
    return " ".join(inclusion.split()), " ".join(exclusion.split())


@cache
def _ancestors(node: Synset) -> set[Synset]:
    result = {node}
    for parent in node.hypernyms():
        result.update(_ancestors(parent))
    return result


@cache
def _subtree_size(node: Synset) -> int:
    """Count unique descendants, including the root, even in cyclic verb graphs."""
    seen, pending = {node}, [node]
    while pending:
        for child in pending.pop().hyponyms():
            if child not in seen:
                seen.add(child)
                pending.append(child)
    return len(seen)


@cache
def _depth(node: Synset) -> int:
    return max(1, node.max_depth())


@cache
def _concept_weight(node: Synset) -> float:
    return _subtree_size(node) * sum(
        _depth(parent) / _subtree_size(parent) for parent in node.hypernyms()
    )


@cache
def _information(node: Synset) -> float:
    ancestors = _ancestors(node)
    mean_depth = sum(map(_depth, ancestors)) / len(ancestors)
    return sum(map(_concept_weight, ancestors)) * mean_depth


@lru_cache(maxsize=100_000)
def _lin(left: Synset, right: Synset) -> float:
    shared = _ancestors(left) & _ancestors(right)
    if not shared:
        return 0.0
    total = _information(left) + _information(right)
    return 2 * _information(max(shared, key=_depth)) / total if total else 0.0


def _terms(doc: Doc, pos: str) -> list[tuple[str, str]]:
    """Include WordNet noun compounds and keep tense tags on verbs."""
    terms = []
    if pos == "n":
        for chunk in doc.noun_chunks:
            words = [(t.lemma_ or t.text).lower() for t in chunk if t.is_alpha]
            words = [w for w in words if w and w not in _STOP]
            compound = "_".join(words)
            if len(words) > 1 and wn.synsets(compound, pos):
                terms.append((compound, ""))
    for token in doc:
        if not token.is_alpha:
            continue
        word = (token.lemma_ or token.text).lower()
        if pos == "n" and token.pos_ == "NOUN" and word not in _STOP:
            terms.append((word, ""))
        if pos == "v" and token.pos_ == "VERB":
            if word not in _VERB_STOP and token.lower_ not in _VERB_STOP:
                terms.append((word, token.tag_))
    return terms


def _similarity(prediction: Doc, reference: Doc, pos: str) -> float:
    # The official match is directional: each predicted term picks its best match.
    left, right = _terms(prediction, pos), _terms(reference, pos)
    if not left or not right:
        return 0.0
    candidates = [(tag, sense) for word, tag in right for sense in wn.synsets(word, pos)]
    total = 0.0
    for word, tag in left:
        matches = (_lin(a, b) for a in wn.synsets(word, pos) for t, b in candidates if t == tag)
        total += max(matches, default=0.0)
    return total / max(len(left), len(right))


def _order(left: list, right: list) -> float:
    common = set(left).intersection(right)
    if not common:
        return 0.0
    return sum(left.index(w) == right.index(w) for w in common) / len(common)


def _content_words(doc: Doc) -> list[str]:
    return [t.text for t in doc if t.is_alpha and t.text not in _STOP]


class EligibilityScorer:
    """Compute the competition eligibility component for one article."""

    def __init__(self) -> None:
        self.nlp = spacy.load("en_core_web_sm")
        wn.ensure_loaded()

    def _score_section(self, prediction: str, reference: str) -> float:
        if not prediction or not reference:
            return float(prediction == reference)
        pred, ref = self.nlp(prediction.lower()), self.nlp(reference.lower())
        nouns = _similarity(pred, ref, "n")
        verbs = _similarity(pred, ref, "v")
        a, b = _content_words(pred), _content_words(ref)
        order = 0.6 * _order(a, b) + 0.4 * _order(list(pairwise(a)), list(pairwise(b)))
        x = nouns ** 0.6
        y = (verbs + order) ** 0.24
        return min(1.0, round((x + y) / ((1 + x) * 0.9423095377910689), 3))

    def score(self, prediction: str, reference: str) -> float:
        """Average inclusion and exclusion scores, including missing sections."""
        pairs = zip(split_criteria(prediction), split_criteria(reference))
        return sum(self._score_section(pred, ref) for pred, ref in pairs) / 2
