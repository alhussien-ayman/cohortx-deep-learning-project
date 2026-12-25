"""Eligibility ranking and BART input packing for CohortX and external papers."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from tokenizers import Tokenizer

from shared.retrieve import BM25, FIELD_QUERIES, MedCPT, rrf_fuse
from shared.schema import Article, Passage, Section, Sentence

CRITERIA = re.compile(r'\b(?:eligibility|inclusion|exclusion|selection)\s+criter(?:ia|ion)\b', re.I)
POPULATION = re.compile(r'\b(?:participants?|patients?|subjects?|population|recruitment|enrollment)\b', re.I)
RULE = re.compile(r'\b(?:ineligible|eligible|excluded|were included|we included|had to meet|not eligible)\b', re.I)
ENROLL = re.compile(r'\b(?:recruited|enrolled|enroled|enrolment|screened|informed consent|aged)\b', re.I)


def paragraph_score(section: Section, text: str) -> int:
    """Apply the heading and recruitment rules to one paragraph or passage."""
    path = ' / '.join(section.heading_path or [section.heading])
    if CRITERIA.search(path) or re.search(r'\b(?:eligibility|inclusion|exclusion)\b', path, re.I):
        return 10
    if CRITERIA.search(text):
        return 9 if section.section_type == 'methods' else 5
    score = 4 * bool(RULE.search(text)) + 2 * bool(ENROLL.search(text))
    score += 2 * bool(POPULATION.search(path)) + int(section.section_type == 'methods')
    if section.section_type in {'results', 'discussion', 'conclusion'}:
        score -= 2
    return max(0, score)


def heading_text(passage: Passage) -> str:
    """Give lexical and dense retrieval the same heading and passage text."""
    return " ".join(MedCPT.passage_pair(passage))


class EligibilityRetriever:
    """Fit heading-aware BM25 outside one validation fold and rank within each paper."""

    def __init__(
        self,
        articles: dict[str, Article],
        passages: dict[str, list[Passage]],
        sentences: dict[str, list[Sentence]],
        folds: dict[str, int],
        tokenizer: Tokenizer,
        *,
        fold: int = 0,
        structure_weight: float = 0.10,
        max_tokens: int = 1024,
        prefix: str = "Extract eligibility criteria: ",
        device: str = "cpu",
        queries: Sequence[str] = FIELD_QUERIES["eligibility"],
        fit_passages: dict[str, list[Passage]] | None = None,
    ) -> None:
        if fold not in folds.values():
            raise ValueError(f"Unknown validation fold {fold}")
        if tokenizer.truncation is not None:
            raise ValueError("Packing requires a tokenizer with truncation disabled.")
        self.articles = articles
        self.passages = passages
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.structure_weight = structure_weight
        self.max_tokens = max_tokens
        self.prefix = prefix
        self.queries = list(queries)
        # Use the original training-fold index even when ranking external articles.
        corpus = passages if fit_passages is None else fit_passages
        self.heading_bm25 = BM25.fit(
            heading_text(p) for i, split in folds.items() if split != fold for p in corpus[i]
        )
        self.dense = MedCPT(device=device)
        self.query_vectors = self.dense.encode_queries(self.queries)

    def _lexical_ranks(self, index: BM25, texts: list[str]) -> list[list[int]]:
        rankings = []
        for query in self.queries:
            scores = index.scores(query, texts)
            order = np.argsort(-scores, kind="stable")
            rankings.append(order[scores[order] > 0].tolist())
        return rankings

    def rank_passages(self, pmcid: str) -> list[int]:
        """Fuse heading-aware BM25 and MedCPT, then boost likely eligibility sections."""
        ps = self.passages[pmcid]
        headings = self._lexical_ranks(self.heading_bm25, [heading_text(p) for p in ps])
        similarities = self.query_vectors @ self.dense.passage_embeddings(ps).T
        semantic = np.argsort(-similarities, axis=1, kind="stable").tolist()
        hybrid = rrf_fuse(headings + semantic)

        sections = self.articles[pmcid].sections
        ss = self.sentences[pmcid]
        boosted = {}
        for i, score in hybrid.items():
            section = sections[ss[ps[i].sentence_ids[0]].section_idx]
            boosted[i] = score * (1 + self.structure_weight * paragraph_score(section, ps[i].text))
        return [i for i in sorted(boosted, key=boosted.get, reverse=True) if ps[i].section_type != "title"]

    def pack_passages(self, pmcid: str, ranking: list[int], top_k: int) -> str:
        """Keep whole passages within budget and render unique sentences in article order."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        article = self.articles[pmcid]
        ps, ss = self.passages[pmcid], self.sentences[pmcid]
        sections = article.sections

        def render(ids: set[int]) -> str:
            blocks = [f"Title: {article.title}"] if article.title else []
            previous = None
            for sid in sorted(ids):
                sentence = ss[sid]
                if sentence.section_idx != previous:
                    section = sections[sentence.section_idx]
                    blocks.append(" / ".join(section.heading_path or [section.heading]))
                    previous = sentence.section_idx
                blocks[-1] += "\n" + sentence.text
            return self.prefix + "\n\n".join(blocks) if blocks else ""

        kept: set[int] = set()
        source = render(kept)
        if len(self.tokenizer.encode(source).ids) > self.max_tokens:
            raise ValueError(f"Title exceeds the input budget for PMC{pmcid}")
        for index in ranking[:top_k]:
            proposed = kept.union(ps[index].sentence_ids)
            if proposed == kept:
                continue
            text = render(proposed)
            if len(self.tokenizer.encode(text).ids) <= self.max_tokens:
                kept, source = proposed, text
        return source

    def build_input(self, pmcid: str, top_k: int = 20) -> str:
        """Build the hybrid input without consulting reference labels."""
        return self.pack_passages(pmcid, self.rank_passages(pmcid), top_k)
