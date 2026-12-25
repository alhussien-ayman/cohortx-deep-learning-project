"""Model inputs for study type and ages. Training and inference both build them here."""
from __future__ import annotations

import re

from shared.postprocess import normalize_age
from shared.retrieve import Retriever
from shared.schema import Article, Passage, Sentence

MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
REVISION = "afacb1883d9f62557c2473f0ddbc5007e54d0c6f"      # the same weights in safetensors format
HEAD_TOKENS, STUDY_TOKENS, AGE_TOKENS = 360, 512, 192
MAX_CANDIDATES = 40                                        # per article, criteria sections first

_AGE = re.compile(r"\bage[ds]?\b|\bold(?:er)?\b|\byounger\b|\badults?\b|\bchildren\b", re.I)
_NUMBER = re.compile(r"(?<![\w.,/])(\d{1,3}(?:\.\d+)?)(?![\d%]|[.,]\d|\s*(?:%|mg|ml|mm|cm|kg|patients|participants|subjects|°))", re.I)
_UNIT = re.compile(r"^[\s-]*(?:(?:-|to|and)\s*\d{1,3}[\s-]*)?(years?|yrs?|y|months?|weeks?|days?)\b", re.I)
_CRITERIA = re.compile(r"inclusion|exclusion|eligib|criteria|participants|patients|population", re.I)


def article_head(article: Article) -> str:
    """Article type, first keywords, title and abstract."""
    return f"{article.article_type}. {'; '.join(article.keywords[:8])}. {article.title}. {article.abstract_text}"


def design_passages(retriever: Retriever, passages: list[Passage]) -> tuple[str, list[int]]:
    """Text and Passage.pid of the passages about study design, without overlapping windows."""
    seen, texts, pids = set(), [], []
    for hit in retriever.retrieve(passages, field="study_type", k=10, section_types={"methods", "other"}):
        p = hit.passage
        if seen.isdisjoint(p.sentence_ids):
            seen.update(p.sentence_ids)
            texts.append(f"{p.heading}: {p.text}")
            pids.append(p.pid)
    return " ".join(texts), pids


def encode_study(tokenizer, head: str, design: str) -> dict:
    offsets = tokenizer(head, add_special_tokens=False, truncation=True, max_length=HEAD_TOKENS,
                        return_offsets_mapping=True)["offset_mapping"]
    head = head[:offsets[-1][1]] if offsets else ""
    return dict(tokenizer(head, design, truncation="only_second", max_length=STUDY_TOKENS))


def age_candidates(article: Article, sentences: list[Sentence]) -> list[dict]:
    """Every number in a sentence about age, marked as `[ n ]` in its sentence."""
    found = []
    for s in sentences:
        if not _AGE.search(s.text):
            continue
        text = re.sub(r"[–—−]", "-", s.text)
        path = " > ".join(article.sections[s.section_idx].heading_path)
        for m in _NUMBER.finditer(text):
            if not 0 < float(m[1]) <= 120:
                continue
            unit = _UNIT.match(text[m.end():])
            before, after = text[max(0, m.start() - 300):m.start()], text[m.end():m.end() + 200]
            found.append({"answer": normalize_age(f"{m[1]} {unit[1] if unit else 'years'}"),
                          "number": float(m[1]), "head": f"{s.section_type}. {path[-100:]}",
                          "text": f"{before}[ {m[1]} ]{after}", "sid": s.sid,
                          "order": (not _CRITERIA.search(path), s.section_type == "results", s.sid)})
    return sorted(found, key=lambda c: c["order"])[:MAX_CANDIDATES]


def encode_age(tokenizer, candidate: dict) -> dict:
    return dict(tokenizer(candidate["head"], candidate["text"], truncation=True, max_length=AGE_TOKENS))
