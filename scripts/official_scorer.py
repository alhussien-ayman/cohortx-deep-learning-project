"""Official CohortX Task 1 scorer - faithful local mirror.

Reproduced from the released official scorer
(https://github.com/csisc/CohortX, CohortX_Task_1.ipynb). Formulas,
constants, the eligibility section splitter, rounding and clipping are
UNCHANGED; only the model/dictionary loading is made lazy, so this module
can be imported without the heavy stack. This keeps the pipeline (parse,
retrieve, predict) runnable and testable on a small machine, while scoring
runs on a machine that has the dependencies installed.

Scoring semantics (brief): the composite is the mean of six per-column
scores. `conditions`, `study_type`, `sex` are compared with sentence-
embedding similarity (BioBERT-STS, greedy one-to-one matching); ages with
number overlap ("Not Specified" vs "Not Specified" = 1.0); eligibility
with the FM3S sentence-similarity metric per inclusion/exclusion section.
So the score is continuous, not exact-match.

The Kaggle competition closed 16 Jul 2026; these scores serve the course's
local evaluation only.

Heavy requirements (needed only when scoring runs):
    pip install spacy nltk word2number sentence-transformers
    python -m spacy download en_core_web_sm
nltk downloads the wordnet corpus on first use (see ``_wn``).

Reference: csisc/CohortX - CohortX Task 1, official evaluation notebook.
"""

from __future__ import annotations

import ast
import functools
import math
import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

TARGET_COLS = [
    "conditions", "study_type", "sex",
    "minimum_age", "maximum_age", "eligibility_criteria",
]

_heavy = {"nlp": None, "model": None, "w2n": None, "wn": None,
          "stop": None, "verb_stop": None}


def resources_available() -> tuple[bool, list[str]]:
    """Check the heavy scoring stack; return (ok, missing)."""
    missing = []
    for mod in ("spacy", "nltk", "word2number", "sentence_transformers"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return (not missing), missing


def _nlp():
    if _heavy["nlp"] is None:
        import spacy
        _heavy["nlp"] = spacy.load("en_core_web_sm")
    return _heavy["nlp"]


def _model():
    if _heavy["model"] is None:
        from sentence_transformers import SentenceTransformer
        _heavy["model"] = SentenceTransformer(
            "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb")
    return _heavy["model"]


def _w2n():
    if _heavy["w2n"] is None:
        from word2number import w2n
        _heavy["w2n"] = w2n
    return _heavy["w2n"]


def _wn():
    if _heavy["wn"] is None:
        import nltk
        from nltk.corpus import wordnet as wn
        nltk.download("wordnet", quiet=True)
        _heavy["wn"] = wn
    return _heavy["wn"]


def _stop_words():
    if _heavy["stop"] is None:
        from spacy.lang.en.stop_words import STOP_WORDS as SPACY_STOP_WORDS
        stop = set(w.lower() for w in SPACY_STOP_WORDS)
        stop |= {"\u2019", "'", "``", "''", "--", "according"}
        _heavy["stop"] = stop
        _heavy["verb_stop"] = {"be", "am", "is", "are", "was", "were", "been",
                               "being", "have", "has", "had", "having", "do",
                               "does", "did", "doing", "say", "says", "said",
                               "tell", "tells", "told", "according"}
    return _heavy["stop"], _heavy["verb_stop"]


class ParticipantVisibleError(Exception):
    pass


# --------------------------------------------------------------------------- #
# WordNet helpers (Lin similarity with the official IC definition)
# --------------------------------------------------------------------------- #
_hypo_memo = {}


def hypo(root):
    """Hypo(Con): transitive descendants including ``con`` (Tarjan SCC, cycle-safe)."""
    if root in _hypo_memo:
        return _hypo_memo[root]
    index, lowlink, on_stack = {}, {}, set()
    tarjan_stack, counter, sccs = [], [0], []
    call_stack = [(root, iter(root.hyponyms()))]
    index[root] = lowlink[root] = counter[0]
    counter[0] += 1
    tarjan_stack.append(root)
    on_stack.add(root)
    while call_stack:
        node, children_iter = call_stack[-1]
        advanced = False
        for child in children_iter:
            if child in _hypo_memo:
                continue
            if child not in index:
                index[child] = lowlink[child] = counter[0]
                counter[0] += 1
                tarjan_stack.append(child)
                on_stack.add(child)
                call_stack.append((child, iter(child.hyponyms())))
                advanced = True
                break
            elif child in on_stack:
                lowlink[node] = min(lowlink[node], index[child])
        if not advanced:
            call_stack.pop()
            if call_stack:
                parent = call_stack[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                comp = set()
                while True:
                    w = tarjan_stack.pop()
                    on_stack.discard(w)
                    comp.add(w)
                    if w == node:
                        break
                sccs.append(comp)
    node_scc = {}
    for comp in sccs:
        for n in comp:
            node_scc[n] = comp
    for comp in sccs:
        result = set(comp)
        for n in comp:
            for child in n.hyponyms():
                if node_scc.get(child) is comp:
                    continue
                result |= _hypo_memo[child]
        for n in comp:
            _hypo_memo[n] = result
    return _hypo_memo[root]


def direct_hyper(con):
    """DirectHyper(Con): immediate hypernyms."""
    return con.hypernyms()


def average_depth(con):
    hs = hyper(con)
    return sum(depth(c) for c in hs) / len(hs)


def score_c(c):
    s = 0.0
    for ch in direct_hyper(c):
        s += depth(ch) / len(hypo(ch))
    return s * len(hypo(c))


@functools.lru_cache(None)
def hyper(con):
    """Hyper(Con): all ancestors including itself."""
    result = {con}
    for h in con.hypernyms():
        result |= hyper(h)
    return result


@functools.lru_cache(None)
def depth(con):
    """Maximum depth in taxonomy."""
    return max(con.max_depth(), 1)


@functools.lru_cache(None)
def lcs(c1, c2):
    commons = hyper(c1) & hyper(c2)
    if not commons:
        return None
    return max(commons, key=lambda c: depth(c))


@functools.lru_cache(None)
def IC(con):
    total = sum(score_c(c) for c in hyper(con))
    return total * average_depth(con)


def lin_similarity(c1, c2):
    l = lcs(c1, c2)
    if l is None:
        return 0.0
    ic_c1, ic_c2, ic_l = IC(c1), IC(c2), IC(l)
    denominator = ic_c1 + ic_c2
    if denominator == 0.0:
        return 0.0
    return (2 * ic_l) / denominator


# --------------------------------------------------------------------------- #
# spaCy feature extraction
# --------------------------------------------------------------------------- #
def _extract_noun_candidates(doc):
    """Simple + compound nouns (compound chunks kept only if WordNet knows them)."""
    wn = _wn()
    stop, _ = _stop_words()
    simple = []
    for t in doc:
        if t.pos_ == "NOUN" and t.is_alpha:
            w = (t.lemma_ or t.text).lower()
            if w and w not in stop:
                simple.append(w)
    compounds = []
    try:
        for chunk in doc.noun_chunks:
            parts = []
            for t in chunk:
                if not t.is_alpha:
                    continue
                w = (t.lemma_ or t.text).lower()
                if w and w not in stop:
                    parts.append(w)
            if len(parts) >= 2:
                wn_form = "_".join(parts)
                if wn.synsets(wn_form, wn.NOUN):
                    compounds.append(wn_form)
    except Exception:
        pass
    return compounds + simple


def noun_similarity(doc1, doc2):
    wn = _wn()
    nouns1 = _extract_noun_candidates(doc1)
    nouns2 = _extract_noun_candidates(doc2)
    if not nouns1 or not nouns2:
        return 0.0
    score = 0.0
    for n1 in nouns1:
        syns1 = wn.synsets(n1, wn.NOUN)
        best = 0.0
        for n2 in nouns2:
            syns2 = wn.synsets(n2, wn.NOUN)
            for s1 in syns1:
                for s2 in syns2:
                    best = max(best, lin_similarity(s1, s2))
        score += best
    return score / max(len(nouns1), len(nouns2))


def _extract_verb_candidates(doc):
    _, verb_stop = _stop_words()
    verbs = []
    for t in doc:
        if t.pos_ == "VERB" and t.is_alpha:
            lemma = (t.lemma_ or t.text).lower()
            if not lemma:
                continue
            if lemma in verb_stop or t.text.lower() in verb_stop:
                continue
            verbs.append((lemma, t.tag_))
    return verbs


def verb_similarity(doc1, doc2):
    wn = _wn()
    verbs1 = _extract_verb_candidates(doc1)
    verbs2 = _extract_verb_candidates(doc2)
    if not verbs1 or not verbs2:
        return 0.0
    score = 0.0
    for v1, tense1 in verbs1:
        syns1 = wn.synsets(v1, wn.VERB)
        best = 0.0
        for v2, tense2 in verbs2:
            if tense1 != tense2:
                continue
            syns2 = wn.synsets(v2, wn.VERB)
            for s1 in syns1:
                for s2 in syns2:
                    best = max(best, lin_similarity(s1, s2))
        score += best
    return score / max(len(verbs1), len(verbs2))


def simple_cwo(doc1, doc2):
    stop, _ = _stop_words()
    words1 = [t.text.lower() for t in doc1 if t.is_alpha and t.text.lower() not in stop]
    words2 = [t.text.lower() for t in doc2 if t.is_alpha and t.text.lower() not in stop]
    common = set(words1) & set(words2)
    if not common:
        return 0.0
    matches = sum(1 for w in common if words1.index(w) == words2.index(w))
    return matches / len(common)


def successive_cwo(doc1, doc2):
    stop, _ = _stop_words()
    words1 = [t.text.lower() for t in doc1 if t.is_alpha and t.text.lower() not in stop]
    words2 = [t.text.lower() for t in doc2 if t.is_alpha and t.text.lower() not in stop]
    if len(words1) < 2 or len(words2) < 2:
        return 0.0
    bigrams1 = list(zip(words1, words1[1:]))
    bigrams2 = list(zip(words2, words2[1:]))
    common = set(bigrams1) & set(bigrams2)
    if not common:
        return 0.0
    matches = sum(1 for bg in common if bigrams1.index(bg) == bigrams2.index(bg))
    return matches / len(common)


def cwo_similarity(doc1, doc2, alpha=0.6):
    return alpha * simple_cwo(doc1, doc2) + (1 - alpha) * successive_cwo(doc1, doc2)


def fm3s(sent1, sent2, alpha=0.6, lamb=0.6):
    """Official FM3S sentence similarity (formulas/constants unchanged)."""
    nlp = _nlp()
    doc1 = nlp(sent1.lower())
    doc2 = nlp(sent2.lower())
    ss_nouns = noun_similarity(doc1, doc2)
    ss_verbs = verb_similarity(doc1, doc2)
    ss_cwo = cwo_similarity(doc1, doc2, alpha)
    x = ss_nouns ** lamb
    y = (ss_verbs + ss_cwo) ** (lamb - lamb ** 2)
    denom = 1.0 + x
    semsim = round((x + y) / (denom * 0.9423095377910689), 3) if denom != 0.0 else 0.0
    return min(semsim, 1.0)


# --------------------------------------------------------------------------- #
# Numbers
# --------------------------------------------------------------------------- #
def extract_numbers(text):
    nlp = _nlp()
    w2n = _w2n()
    doc = nlp(text.lower())
    numbers = set()
    for token in doc:
        if token.is_digit:
            numbers.add(float(token.text))
        elif token.like_num:
            try:
                num_val = w2n.word_to_num(token.text)
                numbers.add(float(num_val))
            except ValueError:
                pass
    return sorted(numbers)


def compare_numbers(text1, text2):
    """Number-overlap score: common/max; both empty -> 1.0."""
    numbers1 = set(extract_numbers(text1))
    numbers2 = set(extract_numbers(text2))
    common_numbers = numbers1.intersection(numbers2)
    if not numbers1 and not numbers2:
        return 1.0
    elif not numbers1 or not numbers2:
        return 0.0
    elif common_numbers:
        return len(common_numbers) / max(len(numbers1), len(numbers2))
    else:
        return 0.0


# --------------------------------------------------------------------------- #
# Semantic similarity (sentence embeddings)
# --------------------------------------------------------------------------- #
def semantic_similarity(list1, list2):
    model = _model()
    embeddings1 = model.encode(list1, normalize_embeddings=True)
    embeddings2 = model.encode(list2, normalize_embeddings=True)
    sim_matrix = np.asarray(cosine_similarity(embeddings1, embeddings2))
    total = 0.0
    q = max(sim_matrix.shape)
    while sim_matrix.size > 0 and sim_matrix.shape[0] > 0 and sim_matrix.shape[1] > 0:
        row, col = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)
        total += sim_matrix[row, col]
        sim_matrix = np.delete(sim_matrix, row, axis=0)
        sim_matrix = np.delete(sim_matrix, col, axis=1)
    return total / q if q else 0.0


# --------------------------------------------------------------------------- #
# Eligibility sections + per-column scoring
# --------------------------------------------------------------------------- #
_SECTION_RE = re.compile(r"(?i)(?<![A-Za-z])(inclusion|exclusion)\s+criter(?:ia|ion)\s*[\-:]?")


def split_eligibility_sections(value):
    """Return one canonical inclusion text (t1) and exclusion text (t2)."""
    text = str(value or "").replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    hits = list(_SECTION_RE.finditer(text))
    sections = {"inclusion": "", "exclusion": ""}
    for i, hit in enumerate(hits):
        name = hit.group(1).lower()
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        body = text[hit.end():end]
        sections[name] = (sections[name] + " " + body).strip()
    if not hits:
        sections["inclusion"] = text.strip()
    for name in sections:
        sections[name] = re.sub(r"\s+", " ", sections[name]).strip()
    return sections["inclusion"], sections["exclusion"]


def score_section_pair(submission_text, solution_text):
    if not submission_text and not solution_text:
        return 1.0
    if not submission_text or not solution_text:
        return 0.0
    return float(fm3s(str(submission_text), str(solution_text)))


def score_eligibility_sections(solution_text, submission_text):
    """(FM3S(incl) + FM3S(excl)) / 2."""
    sol_incl, sol_excl = split_eligibility_sections(solution_text)
    sub_incl, sub_excl = split_eligibility_sections(submission_text)
    inclusion_score = score_section_pair(sub_incl, sol_incl)
    exclusion_score = score_section_pair(sub_excl, sol_excl)
    return (inclusion_score + exclusion_score) / 2.0


def _safe_list(value):
    """ast.literal_eval that cannot crash on free text ("Not Specified").

    The official scorer assumes the conditions column is a JSON list; this
    defensive copy treats anything unparseable as an empty list (which then
    scores 0.0) instead of raising.
    """
    try:
        v = ast.literal_eval(str(value))
        return v if isinstance(v, list) else []
    except (ValueError, SyntaxError):
        return []


def _score_column_merged(merged, col):
    """Score a column using the merged DataFrame aligned by PMCID."""
    sol_vals = merged[col + "_sol"]
    sub_vals = merged[col + "_sub"]
    if col == "conditions":
        return [
            semantic_similarity(_safe_list(sol), _safe_list(sub))
            if pd.notna(sol) and pd.notna(sub) else 0.0
            for sol, sub in zip(sol_vals, sub_vals)
        ]
    elif col in ("study_type", "sex"):
        return [semantic_similarity([str(sol)], [str(sub)])
                for sol, sub in zip(sol_vals, sub_vals)]
    elif col in ("minimum_age", "maximum_age"):
        return [compare_numbers(str(sol), str(sub))
                for sol, sub in zip(sol_vals, sub_vals)]
    elif col == "eligibility_criteria":
        return [
            score_eligibility_sections(sol, sub)
            if pd.notna(sol) and pd.notna(sub) else 0.0
            for sol, sub in zip(sol_vals, sub_vals)
        ]
    return []


def score(solution, submission, row_id_column_name="pmcids") -> float:
    """Official global score: mean over the six target columns."""
    merged = solution.merge(submission, on=row_id_column_name, suffixes=("_sol", "_sub"))
    if merged.empty:
        raise ParticipantVisibleError("No PMCIDs in common between submission and solution.")
    submission_cols = [c for c in submission.columns if c != "pmcids"]
    if set(submission_cols) != set(TARGET_COLS):
        raise ParticipantVisibleError(
            f"Missing columns are identified. The submission should include these columns: {TARGET_COLS}"
        )
    all_scores = []
    if row_id_column_name == "pmcids":
        for col in TARGET_COLS:
            sol_col, sub_col = col + "_sol", col + "_sub"
            if sol_col in merged.columns and sub_col in merged.columns:
                all_scores.extend(_score_column_merged(merged, col))
    elif row_id_column_name in TARGET_COLS:
        all_scores = _score_column_merged(merged, row_id_column_name)
    else:
        raise ParticipantVisibleError(
            f"Unsupported row id column: '{row_id_column_name}'. Expected 'pmcids' or a target column."
        )
    final_score = float(np.mean(all_scores)) if all_scores else 0.0
    return final_score if math.isfinite(final_score) else 0.0


def official_component_scores(solution_df, submission_df) -> pd.DataFrame:
    merged = solution_df.merge(submission_df, on="pmcids", suffixes=("_sol", "_sub"))
    if merged.empty:
        raise ValueError("No shared PMCIDs.")
    out = pd.DataFrame({"pmcids": merged["pmcids"].astype(str)})
    for col in TARGET_COLS:
        out[col] = _score_column_merged(merged, col)
    return out


def summarize_component_scores(score_df) -> pd.Series:
    means = score_df[TARGET_COLS].mean()
    return pd.concat([means.rename("component_score"),
                      pd.Series({"official_composite": means.mean()})])


def score_frame(solution_df, submission_df):
    scores = official_component_scores(solution_df, submission_df)
    summary = summarize_component_scores(scores)
    return scores, summary
