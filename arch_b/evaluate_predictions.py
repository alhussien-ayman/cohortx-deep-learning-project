#!/usr/bin/env python3
"""
Evaluate Architecture B predictions with the CohortX Task 1 scorer.

This script follows the scoring functions in CohortX_Task_1.ipynb:
- BioBERT sentence-embedding greedy matching for conditions, study type, sex
- spaCy/word2number numeric overlap for minimum and maximum age
- Section-separated FM3S for eligibility criteria

Expected prediction JSONL record format:
{
  "pmcid": "...",
  "status": "ok",
  "prediction": {six CohortX fields},
  "gold": {six CohortX fields}
}

Run from the repository root:
  python arch_b/evaluate_predictions.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

SCRIPT_ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--input",
    default=str(SCRIPT_ROOT / "arch_b" / "outputs" / "baseline_fold0.jsonl"),
    help="JSONL file produced by run_baseline.py or the LoRA inference script.",
)
parser.add_argument(
    "--output-dir",
    default=str(SCRIPT_ROOT / "arch_b" / "outputs" / "evaluation_baseline_fold0"),
    help="Directory for per-article and summary evaluation files.",
)
parser.add_argument(
    "--device",
    choices=["auto", "cpu", "cuda"],
    default="auto",
    help="Device for the BioBERT sentence encoder. Default: CUDA if available.",
)
parser.add_argument(
    "--failed-as-zero",
    action="store_true",
    help="Keep error-status records in the denominator and assign zero to all six fields.",
)
ARGS = parser.parse_args()

if ARGS.device == "auto":
    MODEL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
else:
    if ARGS.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable.")
    MODEL_DEVICE = ARGS.device

from pathlib import Path
import ast
import difflib
import json
import math
import re
from collections import Counter
import nltk

import numpy as np
import pandas as pd
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
TARGET_COLS = ['conditions', 'study_type', 'sex', 'minimum_age', 'maximum_age', 'eligibility_criteria']
FAILED_PMCIDS = set()
# These are the same model families used by the released scorer. The sentence encoder
# downloads once from Hugging Face when it is not already cached.
nlp = spacy.load('en_core_web_sm')
model = SentenceTransformer(
    'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb',
    device=MODEL_DEVICE,
)
print('spaCy pipeline:', nlp.meta.get('version'))
print('sentence embedding dimension:', model.get_embedding_dimension())
nltk.download('wordnet', quiet=True)


from spacy.lang.en.stop_words import STOP_WORDS as SPACY_STOP_WORDS
STOP_WORDS = set(w.lower() for w in SPACY_STOP_WORDS)
STOP_WORDS |= {"’", "'", "``", "''", "--", "according"}
VERB_STOP_WORDS = {"be","am","is","are","was","were","been","being","have","has","had","having","do","does","did","doing","say","says","said","tell","tells","told","according"}


"""
TODO: Enter any documentation that only people updating the metric should read here.
"""

import pandas as pd
import pandas.api.types
import math
import spacy
import nltk
from nltk.corpus import wordnet as wn
from nltk.stem import WordNetLemmatizer
import functools
import sys
from word2number import w2n
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class ParticipantVisibleError(Exception):
    pass

_hypo_memo = {}

def hypo(root):
    """Hypo(Con): transitive descendants including ``con``.

    Iterative (not recursive), to avoid Python's call-stack recursion-depth
    limit, and cycle-safe. WordNet's hyponym relation is usually a DAG, but
    it is documented to contain a handful of genuine cycles among verb
    synsets (e.g. a cycle involving ``inhibit.v.04``). A DFS-with-memo that
    only guards against *re-descending* into an active ancestor is not
    enough: when finalizing a node it must still union in
    ``_hypo_memo[child]`` for every one of its hyponyms, and that raises
    ``KeyError`` the instant ``child`` is an ancestor still open on the
    stack -- i.e. part of a cycle back to this node.

    This version first runs Tarjan's strongly-connected-components
    algorithm (iteratively, so traversal depth is not bounded by
    ``sys.getrecursionlimit()``) over the reachable subgraph. Every
    strongly-connected set of mutually reachable synsets -- an ordinary
    single node, or a genuine cycle -- is resolved as one unit and given
    one shared, correct closure: itself, every other member of its own
    component, and the union of the (already-resolved) closures of
    everything any member points to outside the component. Tarjan emits
    components in an order where a component's external children are
    always finalized before the component itself, so no unresolved
    forward reference is ever required.
    """
    if root in _hypo_memo:
        return _hypo_memo[root]

    index = {}
    lowlink = {}
    on_stack = set()
    tarjan_stack = []
    counter = [0]
    sccs = []

    call_stack = [(root, iter(root.hyponyms()))]
    index[root] = lowlink[root] = counter[0]; counter[0] += 1
    tarjan_stack.append(root); on_stack.add(root)

    while call_stack:
        node, children_iter = call_stack[-1]
        advanced = False
        for child in children_iter:
            if child in _hypo_memo:
                continue  # already fully resolved by a prior top-level call
            if child not in index:
                index[child] = lowlink[child] = counter[0]; counter[0] += 1
                tarjan_stack.append(child); on_stack.add(child)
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
                    continue  # internal edge within the same cycle
                result |= _hypo_memo[child]
        for n in comp:
            _hypo_memo[n] = result

    return _hypo_memo[root]

def direct_hyper(con):
    """DirectHyper(Con): immediate hypernyms"""
    return con.hypernyms()

def average_depth(con):
    hs = hyper(con)
    return sum(depth(c) for c in hs) / len(hs)

def score_c(c):
    s = 0.0
    for ch in direct_hyper(c):
        s += depth(ch) / len(hypo(ch))
    return s * len(hypo(c))

def _extract_noun_candidates(doc):
    """Extract simple + compound nouns.
    - Simple nouns: NOUN tokens (alpha) excluding stop words
    - Compound nouns: spaCy noun_chunks validated in WordNet (underscore form)
    """
    # --- simple nouns ---
    simple = []
    for t in doc:
        if t.pos_ == "NOUN" and t.is_alpha:
            w = (t.lemma_ or t.text).lower()
            if w and w not in STOP_WORDS:
                simple.append(w)

    # --- compound nouns (approximation of Stanford NP tags) ---
    compounds = []
    try:
        for chunk in doc.noun_chunks:
            parts = []
            for t in chunk:
                if not t.is_alpha:
                    continue
                w = (t.lemma_ or t.text).lower()
                if w and w not in STOP_WORDS:
                    parts.append(w)
            if len(parts) >= 2:
                wn_form = "_".join(parts)
                # keep only if WordNet recognizes it as a noun expression
                if wn.synsets(wn_form, wn.NOUN):
                    compounds.append(wn_form)
    except Exception:
        # noun_chunks may be unavailable if parser not loaded
        pass

    # FM3S uses both simple and compound nouns
    return compounds + simple


def noun_similarity(doc1, doc2):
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
    """Extract verbs with tense tags, excluding stop-verbs."""
    verbs = []
    for t in doc:
        if t.pos_ == "VERB" and t.is_alpha:
            lemma = (t.lemma_ or t.text).lower()
            if not lemma:
                continue
            if lemma in VERB_STOP_WORDS or t.text.lower() in VERB_STOP_WORDS:
                continue
            verbs.append((lemma, t.tag_))  # tag_ carries tense info (VBD, VBZ, etc.)
    return verbs


def verb_similarity(doc1, doc2):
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
                continue  # tense constraint (paper feature)
            syns2 = wn.synsets(v2, wn.VERB)
            for s1 in syns1:
                for s2 in syns2:
                    best = max(best, lin_similarity(s1, s2))
        score += best

    return score / max(len(verbs1), len(verbs2))

@functools.lru_cache(None)
def hyper(con):
    """Hyper(Con): all ancestors including itself"""
    result = set([con])
    for h in con.hypernyms():
        result |= hyper(h)
    return result

@functools.lru_cache(None)
def depth(con):
    """Maximum depth in taxonomy"""
    return max(con.max_depth(), 1)

# Corrected lcs function
@functools.lru_cache(None)
def lcs(c1, c2):
    commons = hyper(c1) & hyper(c2)
    if not commons:
        return None  # Return None if no common subsumer is found
    return max(commons, key=lambda c: depth(c))

#IC Function
@functools.lru_cache(None)
def IC(con):
    total = sum(score_c(c) for c in hyper(con))
    return total * average_depth(con)

# Corrected lin_similarity function
def lin_similarity(c1, c2):
    l = lcs(c1, c2)
    if l is None:  # Handle the case where no common subsumer was found
        return 0.0  # Assign a similarity of 0.0
    ic_c1 = IC(c1)
    ic_c2 = IC(c2)
    ic_l = IC(l)
    denominator = ic_c1 + ic_c2
    if denominator == 0.0:
        return 0.0 # Return 0.0 if both concepts have zero information content, preventing ZeroDivisionError
    # IC is assumed to be globally defined and accessible.
    return (2 * ic_l) / denominator

def simple_cwo(doc1, doc2):
    # content words only: alpha, not stop-words
    words1 = [t.text.lower() for t in doc1 if t.is_alpha and t.text.lower() not in STOP_WORDS]
    words2 = [t.text.lower() for t in doc2 if t.is_alpha and t.text.lower() not in STOP_WORDS]
    common = set(words1) & set(words2)

    if not common:
        return 0.0

    # NOTE: index() uses first occurrence; acceptable approximation for FM3S-style CWO.
    matches = sum(
        1 for w in common
        if words1.index(w) == words2.index(w)
    )
    return matches / len(common)

def successive_cwo(doc1, doc2):
    words1 = [t.text.lower() for t in doc1 if t.is_alpha and t.text.lower() not in STOP_WORDS]
    words2 = [t.text.lower() for t in doc2 if t.is_alpha and t.text.lower() not in STOP_WORDS]

    if len(words1) < 2 or len(words2) < 2:
        return 0.0

    bigrams1 = list(zip(words1, words1[1:]))
    bigrams2 = list(zip(words2, words2[1:]))

    common = set(bigrams1) & set(bigrams2)
    if not common:
        return 0.0

    # Similar idea: compare the order indices of the same bigram in both sentences
    matches = sum(
        1 for bg in common
        if bigrams1.index(bg) == bigrams2.index(bg)
    )
    return matches / len(common)

def cwo_similarity(doc1, doc2, alpha=0.6):
    return alpha * simple_cwo(doc1, doc2) + (1 - alpha) * successive_cwo(doc1, doc2)

def fm3s(sent1, sent2, alpha=0.6, lamb=0.6):
    doc1 = nlp(sent1.lower())
    doc2 = nlp(sent2.lower())

    ss_nouns = noun_similarity(doc1, doc2)
    ss_verbs = verb_similarity(doc1, doc2)
    ss_cwo = cwo_similarity(doc1, doc2, alpha)

    # Paper-inspired non-linear aggregation:
    # Z ≈ (X^λ + Y^(λ-λ²)) / (1 + X^λ), where X=SSNouns and Y=(SSVerbs+SSCWO)
    x = ss_nouns ** lamb
    y = (ss_verbs + ss_cwo) ** (lamb - lamb**2)
    denom = 1.0 + x
    semsim = round((x + y) / (denom * 0.9423095377910689), 3) if denom != 0.0 else 0.0

    return min(semsim, 1.0)

def extract_numbers(text):
    doc = nlp(text.lower())
    numbers = set()

    for token in doc:
        # Case 1: actual digits
        if token.is_digit:
            numbers.add(float(token.text))

        # Case 2: word-based numbers (thirteen, seventy-five, etc.)
        elif token.like_num:
            try:
                num_val = w2n.word_to_num(token.text)
                numbers.add(float(num_val))
            except ValueError:
                pass

    return sorted(numbers)


def compare_numbers(text1, text2):
    """Compares numbers extracted from two texts."""
    numbers1 = set(extract_numbers(text1))
    numbers2 = set(extract_numbers(text2))

    common_numbers = numbers1.intersection(numbers2)

    if not numbers1 and not numbers2:
        return 1.0
    elif not numbers1:
        return 0.0
    elif not numbers2:
        return 0.0
    elif common_numbers:
        return len(common_numbers) / max(len(numbers1), len(numbers2))
    else:
        return 0.0

def semantic_similarity(list1, list2):
    # The competition data normally represents conditions as non-empty lists.
    # Guard malformed empty outputs so evaluation fails safely and transparently.
    if len(list1) == 0 or len(list2) == 0:
        if len(list1) == 0 and len(list2) == 0:
            return 1.0
        return 0.0

    embeddings1 = model.encode(list1, normalize_embeddings=True)
    embeddings2 = model.encode(list2, normalize_embeddings=True)

    sim_matrix = cosine_similarity(embeddings1, embeddings2)

    total = 0.0
    q = max(sim_matrix.shape)

    while sim_matrix.size > 0 and sim_matrix.shape[0] > 0 and sim_matrix.shape[1] > 0:
        row, col = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)
        total += sim_matrix[row, col]

        sim_matrix = np.delete(sim_matrix, row, axis=0)
        sim_matrix = np.delete(sim_matrix, col, axis=1)

    return total / q

import numpy as np
import math
import pandas as pd
import ast

_SECTION_RE = re.compile(r'(?i)(?<![A-Za-z])(inclusion|exclusion)\s+criter(?:ia|ion)\s*[:\-]?')

def split_eligibility_sections(value):
    """Return one canonical inclusion text (t1) and exclusion text (t2)."""
    text = str(value or '').replace('\ufeff','').replace('\r\n','\n').replace('\r','\n')
    hits = list(_SECTION_RE.finditer(text))
    sections = {'inclusion': '', 'exclusion': ''}
    for i, hit in enumerate(hits):
        name = hit.group(1).lower()
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        body = text[hit.end():end]
        sections[name] = (sections[name] + ' ' + body).strip()
    if not hits:
        sections['inclusion'] = text.strip()
    for name in sections:
        sections[name] = re.sub(r'\s+', ' ', sections[name]).strip()
    return sections['inclusion'], sections['exclusion']

def score_section_pair(submission_text, solution_text):
    if not submission_text and not solution_text:
        return 1.0
    if not submission_text or not solution_text:
        return 0.0
    return float(fm3s(str(submission_text), str(solution_text)))

def score_eligibility_sections(solution_text, submission_text):
    """Compute (FM3S(t1,t1_solution) + FM3S(t2,t2_solution)) / 2."""
    sol_incl, sol_excl = split_eligibility_sections(solution_text)
    sub_incl, sub_excl = split_eligibility_sections(submission_text)
    inclusion_score = score_section_pair(sub_incl, sol_incl)
    exclusion_score = score_section_pair(sub_excl, sol_excl)
    return (inclusion_score + exclusion_score) / 2.0

def _score_column_merged(merged, col):
    """Score a column using the merged DataFrame aligned by PMCID."""
    sol_vals = merged[col + '_sol']
    sub_vals = merged[col + '_sub']
    if col == 'conditions':
        return [
            semantic_similarity(ast.literal_eval(str(sol)), ast.literal_eval(str(sub)))
            if pd.notna(sol) and pd.notna(sub) else 0.0
            for sol, sub in zip(sol_vals, sub_vals)
        ]
    elif col in ('study_type', 'sex'):
        return [semantic_similarity([str(sol)], [str(sub)]) for sol, sub in zip(sol_vals, sub_vals)]
    elif col in ('minimum_age', 'maximum_age'):
        return [compare_numbers(str(sol), str(sub)) for sol, sub in zip(sol_vals, sub_vals)]
    elif col == 'eligibility_criteria':
        return [
            score_eligibility_sections(sol, sub)
            if pd.notna(sol) and pd.notna(sub) else 0.0
            for sol, sub in zip(sol_vals, sub_vals)
        ]
    return []


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str
) -> float:
    """
    Score global = moyenne des scores sur les 6 colonnes cibles.
    Kaggle appelle cette fonction avec row_id_column_name = 'pmcids'.
    """
    TARGET_COLS = [
        "conditions", "study_type", "sex",
        "minimum_age", "maximum_age", "eligibility_criteria"
    ]

    # MERGE sur pmcids pour garantir l'alignement exact des lignes
    # (sort+zip ne fonctionne pas quand solution et submission ont des tailles différentes)
    merged = solution.merge(submission, on=row_id_column_name, suffixes=("_sol", "_sub"))

    if merged.empty:
        raise ParticipantVisibleError("No PMCIDs in common between submission and solution.")

    # Check if all columns are available
    submission_cols = [c for c in submission.columns if c != "pmcids"]

    if set(submission_cols) != set(TARGET_COLS):
       raise ParticipantVisibleError(
           f"Missing columns are identified. The submission should include these columns: {TARGET_COLS}"
       )

    all_scores = []

    if row_id_column_name == "pmcids":
        for col in TARGET_COLS:
            sol_col = col + "_sol"
            sub_col = col + "_sub"
            if sol_col in merged.columns and sub_col in merged.columns:
                all_scores.extend(_score_column_merged(merged, col))
    elif row_id_column_name in TARGET_COLS:
        all_scores = _score_column_merged(merged, row_id_column_name)
    else:
        raise ParticipantVisibleError(
            f"Colonne non supportée : '{row_id_column_name}'. "
            f"Attendu : 'pmcids' ou l'une de {TARGET_COLS}."
        )

    final_score = float(np.mean(all_scores)) if all_scores else 0.0
    return final_score if math.isfinite(final_score) else 0.0


# Performance-preserving mirror of the released scorer.
# The formulas, constants, section splitter, rounding, and clipping remain unchanged.
# Only deterministic text-level intermediates are cached; this makes repeated
# public/private/control analyses tractable without retaining spaCy Doc objects.
import functools

_released_nlp = nlp
@functools.lru_cache(maxsize=None)
def _text_features(text):
    doc = _released_nlp(str(text).lower())
    nouns = tuple(_extract_noun_candidates(doc))
    verbs = tuple(_extract_verb_candidates(doc))
    words = tuple(t.text.lower() for t in doc if t.is_alpha and t.text.lower() not in STOP_WORDS)
    bigrams = tuple(zip(words, words[1:]))
    return nouns, verbs, words, bigrams

@functools.lru_cache(maxsize=None)
def _noun_similarity_fast(text1, text2):
    nouns1, _, _, _ = _text_features(text1)
    nouns2, _, _, _ = _text_features(text2)
    if not nouns1 or not nouns2:
        return 0.0
    total = 0.0
    for n1 in nouns1:
        best = 0.0
        for n2 in nouns2:
            for s1 in wn.synsets(n1, wn.NOUN):
                for s2 in wn.synsets(n2, wn.NOUN):
                    best = max(best, lin_similarity(s1, s2))
        total += best
    return total / max(len(nouns1), len(nouns2))

@functools.lru_cache(maxsize=None)
def _verb_similarity_fast(text1, text2):
    _, verbs1, _, _ = _text_features(text1)
    _, verbs2, _, _ = _text_features(text2)
    if not verbs1 or not verbs2:
        return 0.0
    total = 0.0
    for v1, tense1 in verbs1:
        best = 0.0
        for v2, tense2 in verbs2:
            if tense1 != tense2:
                continue
            for s1 in wn.synsets(v1, wn.VERB):
                for s2 in wn.synsets(v2, wn.VERB):
                    best = max(best, lin_similarity(s1, s2))
        total += best
    return total / max(len(verbs1), len(verbs2))

@functools.lru_cache(maxsize=None)
def _cwo_fast(text1, text2, alpha=0.6):
    _, _, words1, bigrams1 = _text_features(text1)
    _, _, words2, bigrams2 = _text_features(text2)
    common_words = set(words1) & set(words2)
    simple = 0.0 if not common_words else sum(1 for w in common_words if words1.index(w) == words2.index(w)) / len(common_words)
    if len(words1) < 2 or len(words2) < 2:
        successive = 0.0
    else:
        common_bigrams = set(bigrams1) & set(bigrams2)
        successive = 0.0 if not common_bigrams else sum(1 for bg in common_bigrams if bigrams1.index(bg) == bigrams2.index(bg)) / len(common_bigrams)
    return alpha * simple + (1 - alpha) * successive

@functools.lru_cache(maxsize=None)
def fm3s(sent1, sent2, alpha=0.6, lamb=0.6):
    ss_nouns = _noun_similarity_fast(str(sent1), str(sent2))
    ss_verbs = _verb_similarity_fast(str(sent1), str(sent2))
    ss_cwo = _cwo_fast(str(sent1), str(sent2), alpha)
    x = ss_nouns ** lamb
    y = (ss_verbs + ss_cwo) ** (lamb - lamb**2)
    denom = 1.0 + x
    semsim = round((x + y) / (denom * 0.9423095377910689), 3) if denom != 0.0 else 0.0
    return min(semsim, 1.0)

_released_encode = model.encode
@functools.lru_cache(maxsize=None)
def _cached_encode(items, normalize_embeddings=True):
    return _released_encode(list(items), normalize_embeddings=normalize_embeddings)
def _encode_cached(items, normalize_embeddings=True, **kwargs):
    return _cached_encode(tuple(items), normalize_embeddings=normalize_embeddings)
model.encode = _encode_cached


# ---------------------------------------------------------------------
# Local prediction-file loading and report generation
# ---------------------------------------------------------------------

def _normalise_field_value(value, column=None):
    """Convert JSONL values to the scalar representation expected by the notebook scorer.

    The official scorer's conditions branch calls pd.notna(value) and then
    ast.literal_eval(str(value)). A Python list therefore cannot be passed
    directly to it: pd.notna(list_value) returns an array and causes an
    ambiguous-truth-value error. Store conditions as their Python literal
    string, matching the representation read from a CSV submission.
    """
    if value is None:
        return ""
    if column == "conditions" and isinstance(value, (list, tuple)):
        return repr(list(value))
    return value


def load_prediction_jsonl(path):
    records = []
    seen = set()

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            record = json.loads(line)
            pmcid = str(record.get("pmcid", "")).strip()

            if not pmcid:
                raise ValueError(f"Missing PMCID on JSONL line {line_number}")

            if pmcid in seen:
                raise ValueError(f"Duplicate PMCID in prediction file: {pmcid}")
            seen.add(pmcid)

            status = record.get("status")
            prediction = record.get("prediction")
            gold = record.get("gold")

            if not isinstance(gold, dict):
                raise ValueError(f"Gold is not a JSON object for PMCID {pmcid}")

            if status != "ok":
                if not ARGS.failed_as_zero:
                    raise ValueError(
                        f"PMCID {pmcid} has status={status!r}. "
                        "Use --failed-as-zero to include failed records with zero scores."
                    )
                FAILED_PMCIDS.add(pmcid)
                # A temporary copy of gold keeps the scorer's input format valid.
                # These rows are explicitly overwritten with six zero scores below.
                prediction = dict(gold)

            if not isinstance(prediction, dict):
                raise ValueError(f"Prediction is not a JSON object for PMCID {pmcid}")

            missing_prediction = set(TARGET_COLS) - set(prediction)
            missing_gold = set(TARGET_COLS) - set(gold)

            if missing_prediction:
                raise ValueError(
                    f"PMCID {pmcid}: prediction missing fields "
                    f"{sorted(missing_prediction)}"
                )
            if missing_gold:
                raise ValueError(
                    f"PMCID {pmcid}: gold missing fields {sorted(missing_gold)}"
                )

            pred_row = {"pmcids": pmcid}
            gold_row = {"pmcids": pmcid}

            for col in TARGET_COLS:
                pred_row[col] = _normalise_field_value(prediction[col], col)
                gold_row[col] = _normalise_field_value(gold[col], col)

            records.append((pred_row, gold_row))

    if not records:
        raise ValueError(f"No records found in {path}")

    return records


def build_frames(records):
    prediction_rows = [pair[0] for pair in records]
    gold_rows = [pair[1] for pair in records]

    prediction_df = pd.DataFrame(prediction_rows)
    gold_df = pd.DataFrame(gold_rows)

    expected_columns = ["pmcids"] + TARGET_COLS

    prediction_df = prediction_df[expected_columns]
    gold_df = gold_df[expected_columns]

    if prediction_df["pmcids"].duplicated().any():
        raise ValueError("Duplicate PMCID in prediction frame.")
    if gold_df["pmcids"].duplicated().any():
        raise ValueError("Duplicate PMCID in gold frame.")

    if set(prediction_df["pmcids"]) != set(gold_df["pmcids"]):
        raise ValueError("Prediction and gold PMCID sets do not match.")

    return gold_df, prediction_df


def evaluate(gold_df, prediction_df):
    merged = gold_df.merge(
        prediction_df,
        on="pmcids",
        suffixes=("_sol", "_sub"),
        validate="one_to_one",
    )

    if merged.empty:
        raise ValueError("No shared PMCIDs between gold and predictions.")

    score_df = pd.DataFrame({
        "pmcids": merged["pmcids"].astype(str)
    })

    for col in TARGET_COLS:
        print(f"Scoring {col} ...")
        score_df[col] = _score_column_merged(merged, col)

    # Missing model outputs receive zero for every field, while remaining in
    # the full-fold denominator. This is not an imputed model prediction.
    failed_mask = score_df["pmcids"].isin(FAILED_PMCIDS)
    if failed_mask.any():
        score_df.loc[failed_mask, TARGET_COLS] = 0.0

    score_df["record_composite"] = score_df[TARGET_COLS].mean(axis=1)

    component_means = score_df[TARGET_COLS].mean()
    official_composite = float(component_means.mean())

    # The notebook's official score() function concatenates all six
    # per-record component scores and takes one arithmetic mean.
    # With every record having all six components, this is identical
    # to the mean of the six component means above.
    official_flat_mean = float(
        np.mean([
            value
            for col in TARGET_COLS
            for value in score_df[col].tolist()
        ])
    )

    if not np.isclose(official_composite, official_flat_mean, atol=1e-12):
        raise AssertionError("Composite calculation does not match official aggregation.")

    return score_df, component_means, official_composite


def main():
    input_path = Path(ARGS.input).expanduser().resolve()
    output_dir = Path(ARGS.output_dir).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input: {input_path}")
    print(f"BioBERT encoder device: {MODEL_DEVICE}")
    print("Loading prediction records...")

    records = load_prediction_jsonl(input_path)
    gold_df, prediction_df = build_frames(records)

    print(f"Records to score: {len(gold_df)}")
    print("\nLoading the scoring models and NLP resources...")
    print("The BioBERT sentence encoder may download on its first run.")
    print("FM3S also uses the NLTK WordNet corpus.")

    start = time.time()
    score_df, component_means, official_composite = evaluate(
        gold_df,
        prediction_df,
    )
    elapsed = time.time() - start

    summary = {
        "input_file": str(input_path),
        "records_scored": int(len(score_df)),
        "failed_predictions_scored_as_zero": int(len(FAILED_PMCIDS)),
        "scoring_device": MODEL_DEVICE,
        "components": {
            col: float(component_means[col])
            for col in TARGET_COLS
        },
        "official_composite": official_composite,
        "official_composite_percent": official_composite * 100.0,
        "scoring_time_seconds": round(elapsed, 2),
        "scorer_source": "CohortX_Task_1.ipynb official scoring functions",
    }

    per_record_path = output_dir / "per_article_scores.csv"
    summary_path = output_dir / "summary.json"
    summary_csv_path = output_dir / "summary.csv"

    score_df.to_csv(per_record_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    summary_df = pd.DataFrame(
        [{"metric": key, "score": value}
         for key, value in summary["components"].items()]
        + [
            {"metric": "official_composite",
             "score": official_composite}
        ]
    )
    summary_df.to_csv(summary_csv_path, index=False)

    print("\n========== COHORTX OFFICIAL EVALUATION ==========")
    print(f"Records scored: {len(score_df)}")
    print(f"Failed predictions scored as zero: {len(FAILED_PMCIDS)}")
    print("\nComponent scores:")

    for col in TARGET_COLS:
        print(f"  {col:24s}: {component_means[col]:.6f}")

    print("\n-----------------------------------------------")
    print(f"OFFICIAL COMPOSITE: {official_composite:.6f}")
    print(f"OFFICIAL COMPOSITE: {official_composite * 100:.2f}%")
    print(f"Scoring time: {elapsed:.2f} seconds")

    print("\nSaved:")
    print(f"  {per_record_path}")
    print(f"  {summary_path}")
    print(f"  {summary_csv_path}")


if __name__ == "__main__":
    main()
