
import re
import unicodedata

from shared.schema import Passage


# ==================================================
# 1. HEADING NORMALIZATION
# ==================================================

def normalize_heading(text: str) -> str:
    """
    Normalize article headings.

    Examples:
        '4. Discussion'  -> 'discussion'
        'DISCUSSION'     -> 'discussion'
        '1.2. Methods'   -> 'methods'
    """

    text = unicodedata.normalize("NFKC", text or "")
    text = text.lower().strip()

    # Remove leading section numbers
    text = re.sub(
        r"^\d+(?:\.\d+)*\s*[\).:\-]?\s*",
        "",
        text
    )

    # Normalize separators and whitespace
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==================================================
# 2. HEADING CATEGORIES
# ==================================================

ELIGIBILITY = re.compile(
    r"\b(eligib\w*|inclusion criteria|exclusion criteria|"
    r"selection criteria|entry criteria)\b"
)

POPULATION = re.compile(
    r"\b(study population|target population|"
    r"participant characteristics|patient characteristics|"
    r"patient population|recruitment|enrollment|enrolment|"
    r"baseline characteristics)\b"
)

CONDITIONS = re.compile(
    r"\b(diseases?|conditions?|disorders?|syndromes?|"
    r"diagnosis|diagnoses)\b"
)

ADMINISTRATIVE = re.compile(
    r"\b(declaration of patient consent|ethics statement|"
    r"ethical approval|funding|acknowledg\w*|disclosure|"
    r"conflict of interest|author contributions|"
    r"data availability|references|key references)\b"
)


# ==================================================
# 3. PASSAGE SCORING
# ==================================================

def score_passage(passage: Passage) -> tuple[int, str]:
    """
    Assign a priority score based on the passage heading.

    Returns:
        (score, reason)
    """

    parts = passage.heading_path or [passage.heading]

    normalized_parts = [
        normalize_heading(part)
        for part in parts
    ]

    full_heading = " ".join(normalized_parts)

    leaf_heading = (
        normalized_parts[-1]
        if normalized_parts
        else ""
    )

    section_type = (passage.section_type or "").lower()

    # 1. Explicit eligibility information
    if ELIGIBILITY.search(full_heading):
        return 100, "Eligibility / inclusion / exclusion"

    # 2. Administrative sections
    if ADMINISTRATIVE.search(full_heading):
        return 0, "Administrative section"

    # 3. Population-related headings
    population_headings = {
        "patients",
        "participants",
        "subjects",
        "study population",
        "patient population",
        "participant population"
    }

    if (
        POPULATION.search(full_heading)
        or leaf_heading in population_headings
    ):
        return 90, "Patient / participant population"

    # 4. Disease-related headings
    if CONDITIONS.search(full_heading):
        return 85, "Disease / diagnosis / condition"

    # 5. Explicit study design and methodology headings
    design_headings = {
        "study design",
        "trial design",
        "design",
        "methods",
        "materials and methods",
        "methodology",
        "study protocol",
        "trial protocol"
    }

    if leaf_heading in design_headings:
        return 80, "Study design / methodology"

    # 6. General section priorities
    if section_type == "abstract":
        return 75, "Abstract"

    if section_type == "title":
        return 70, "Article title"

    if section_type == "methods":
        return 40, "General methods subsection"

    if section_type == "introduction":
        return 35, "Introduction"

    if section_type == "results":
        return 25, "Results"

    if section_type == "conclusion":
        return 15, "Conclusion"

    if section_type == "discussion":
        return 10, "Discussion"

    # Generic or unrecognized sections
    return 0, "Unclassified section"


# ==================================================
# 4. PASSAGE OVERLAP
# ==================================================

def overlap_ratio(p1: Passage, p2: Passage) -> float:
    """
    Calculate sentence overlap between two passages.

    Uses the smaller passage as the denominator.

    Example:
        Passage A: [1, 2, 3]
        Passage B: [2, 3, 4]

        Overlap = 2 / 3
    """

    ids1 = set(getattr(p1, "sentence_ids", None) or [])
    ids2 = set(getattr(p2, "sentence_ids", None) or [])

    if not ids1 or not ids2:
        return 0.0

    intersection = len(ids1 & ids2)

    return intersection / min(len(ids1), len(ids2))


# ==================================================
# 5. RANK AND SELECT PASSAGES
# ==================================================

def rank_passages(
    passages: list[Passage],
    top_k: int = 20
) -> list[tuple[Passage, int, str]]:
    """
    Rank passages using section-based priorities.

    Additional constraints:
        - Maximum 4 passages from the same heading path.
        - Reject highly overlapping passages.
        - Return at most top_k passages.
    """

    ranked = []

    # Calculate scores
    for passage in passages:

        score, reason = score_passage(passage)

        if score == 0:
            continue

        ranked.append((passage, score, reason))

    # Highest score first.
    # Use original article position to break ties.
    ranked.sort(
        key=lambda item: (
            -item[1],
            item[0].position,
            item[0].pid
        )
    )

    selected = []
    heading_counts = {}

    MAX_PER_HEADING = 4
    MAX_OVERLAP = 0.5

    def heading_key(passage):

        parts = passage.heading_path or [passage.heading]

        return " > ".join(
            normalize_heading(part)
            for part in parts
        )

    # Greedy selection
    for passage, score, reason in ranked:

        key = heading_key(passage)

        # Limit passages from the same section
        if heading_counts.get(key, 0) >= MAX_PER_HEADING:
            continue

        # Avoid selecting highly overlapping passages
        too_redundant = any(
            overlap_ratio(passage, existing) > MAX_OVERLAP
            for existing, _, _ in selected
        )

        if too_redundant:
            continue

        selected.append((passage, score, reason))

        heading_counts[key] = heading_counts.get(key, 0) + 1

        # Stop when we reach the requested number
        if len(selected) >= top_k:
            break

    return selected
