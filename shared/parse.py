"""Step 1 - Parse a PMC .nxml (JATS XML) file into an Article.

What we keep:
  * title, abstract (each structured part separately), keywords, article type,
    journal subject categories, trial ids (NCT...) as a feature
  * every body section with its heading and the full heading path
    (e.g. ["Methods", "Study population", "Exclusion criteria"])
  * paragraphs, where each list item becomes its own paragraph
    (eligibility criteria are very often written as lists)

What we drop:
  * citation markers ([1], (2, 3)), figures, tables, display formulas,
    supplementary material, references and back matter
  * non-content body sections (acknowledgements, funding, conflicts of interest,
    author contributions, abbreviations, data availability)

Usage:
    from shared.parse import parse_nxml
    article = parse_nxml("data/PMC_NXML_Archives/PMC10011737.nxml")
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterator, Optional

from lxml import etree

from shared.schema import Article, Section

# Elements whose text we never want (and that we do not descend into).
_SKIP_TAGS = {
    "fig", "fig-group", "table-wrap", "table-wrap-group", "table", "disp-formula",
    "tex-math", "graphic", "media", "supplementary-material", "ref-list", "fn-group",
    "label", "object-id", "alternatives",
}
# Paragraph-like containers inside a section.
_BLOCK_TAGS = {"p", "list", "boxed-text", "disp-quote", "statement", "def-list"}
# These elements delimit independent text when searching across the XML tree.
_TEXT_BLOCKS = _BLOCK_TAGS | {
    "sec", "title", "article-title", "abstract", "list-item", "kwd", "subject",
    "article-id",
}

# Body sections that never hold cohort information.
_DROP_HEADINGS = re.compile(
    r"acknowledg|funding|financial (support|disclosure)|conflicts? of interest|"
    r"competing interest|author(s')? contribution|contributors|abbreviation|"
    r"supplementary|supporting information|data availability|availability of data",
    re.I,
)

# Heading keywords -> canonical section type. Checked in this order.
_SECTION_RULES = [
    ("methods", r"method|material|patient|participant|subject|population|cohort|"
                r"study design|design|setting|eligib|inclusion|exclusion|enrol|enroll|"
                r"recruit|intervention|procedure|protocol|sample|data collection|"
                r"statistic|measure|ethic|trial registration|case (description|presentation|report)"),
    ("results", r"result|finding|outcome"),
    ("introduction", r"introduc|background|rationale|objective|aim"),
    ("discussion", r"discussion|limitation|strength"),
    ("conclusion", r"conclusion|summary|implication|perspective"),
]
_SEC_TYPE_ATTR = {
    "intro": "introduction", "methods": "methods", "materials": "methods",
    "subjects": "methods", "cases": "methods", "results": "results",
    "discussion": "discussion", "conclusions": "conclusion",
}

_NCT_RE = re.compile(r"\bNCT\s?\d{8}\b")
_EMPTY_BRACKETS = re.compile(r"\[\s*[,;–\-\s]*\]|\(\s*[,;–\-\s]*\)")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:)\]])")


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _local(el) -> str:
    """Tag name without namespace ('{ns}math' -> 'math')."""
    tag = el.tag
    return etree.QName(tag).localname if isinstance(tag, str) else ""


def _iter_text(el, skip_lists: bool = False, block_separator: str = "") -> Iterator[str]:
    """Yield the text of `el`, skipping unwanted elements but keeping their tails."""
    name = _local(el)
    if not name:                                   # comments, processing instructions
        return
    if name in _SKIP_TAGS or (name == "xref" and el.get("ref-type") in ("bibr", "fn")):
        return
    if skip_lists and name in ("list", "sec"):
        return
    separate = bool(block_separator) and name in _TEXT_BLOCKS
    if separate:
        yield block_separator
    if el.text:
        yield el.text
    for child in el:
        yield from _iter_text(child, skip_lists, block_separator)
        if child.tail:
            yield child.tail
    if separate:
        yield block_separator


def clean_text(text: str) -> str:
    """Normalise unicode and whitespace, remove leftovers of citation markers."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    text = _EMPTY_BRACKETS.sub("", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text.strip()


def _text(el, skip_lists: bool = False) -> str:
    return clean_text("".join(_iter_text(el, skip_lists))) if el is not None else ""


# --------------------------------------------------------------------------- #
# Paragraphs and sections
# --------------------------------------------------------------------------- #
def _paragraphs(container) -> list[str]:
    """Paragraphs directly inside a section (not inside its sub-sections).

    A list item becomes its own paragraph, so criteria lists stay one-per-line.
    """
    out: list[str] = []

    def visit(el) -> None:
        name = _local(el)
        if name in _SKIP_TAGS or name in ("sec", "title"):
            return
        if name == "p":
            own = _text(el, skip_lists=True)
            if own:
                out.append(own)
            for sub in el:                         # lists nested inside a paragraph
                if _local(sub) == "list":
                    visit(sub)
        elif name == "list":
            for item in el:
                if _local(item) == "list-item":
                    nested = [c for c in item if _local(c) == "list"]
                    txt = _text(item, skip_lists=True)
                    if txt:
                        out.append(txt)
                    for n in nested:
                        visit(n)
        elif name in _BLOCK_TAGS:
            for child in el:
                visit(child)

    for child in container:
        visit(child)
    return out


def classify_section(heading_path: list[str], sec_type_attr: str = "") -> str:
    """Map a heading path (top level first) to a canonical section type."""
    for part in sec_type_attr.lower().replace("|", " ").split():
        if part in _SEC_TYPE_ATTR:
            return _SEC_TYPE_ATTR[part]
    for heading in heading_path:                   # top-level heading decides first
        h = heading.lower()
        for section_type, pattern in _SECTION_RULES:
            if re.search(pattern, h):
                return section_type
    return "other"


def _walk_sections(parent, path: list[str], parent_type_attr: str, out: list[Section]) -> None:
    for sec in parent:
        if _local(sec) != "sec":
            continue
        heading = _text(sec.find("title"))
        if heading and _DROP_HEADINGS.search(heading):
            continue
        sec_path = path + [heading] if heading else list(path)
        type_attr = sec.get("sec-type", "") or parent_type_attr
        paragraphs = _paragraphs(sec)
        if paragraphs:
            out.append(Section(
                heading=heading or (path[-1] if path else ""),
                heading_path=sec_path,
                section_type=classify_section(sec_path, type_attr),
                paragraphs=paragraphs,
            ))
        _walk_sections(sec, sec_path, type_attr, out)


def _parse_abstract(abstract_el) -> list[Section]:
    sections: list[Section] = []
    subsecs = [c for c in abstract_el if _local(c) == "sec"]
    if subsecs:
        for sec in subsecs:
            heading = _text(sec.find("title")) or "Abstract"
            paragraphs = _paragraphs(sec)
            if paragraphs:
                sections.append(Section(heading, ["Abstract", heading], "abstract", paragraphs))
    else:
        paragraphs = _paragraphs(abstract_el)
        if paragraphs:
            sections.append(Section("Abstract", ["Abstract"], "abstract", paragraphs))
    return sections


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def pmcid_from_path(path: str | Path) -> str:
    """'.../PMC10011737.nxml' -> '10011737'."""
    return re.sub(r"\D", "", Path(path).stem)


def parse_nxml(path: str | Path, pmcid: Optional[str] = None) -> Article:
    """Parse one PMC .nxml file. Never raises on malformed XML (recover mode)."""
    path = Path(path)
    parser = etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False,
                             no_network=True, remove_comments=True)
    root = etree.parse(str(path), parser).getroot()
    article = Article(pmcid=pmcid or pmcid_from_path(path))
    if root is None:
        return article

    article.article_type = root.get("article-type", "")
    meta = root.find(".//front/article-meta")
    if meta is not None:
        article.title = _text(meta.find("./title-group/article-title"))
        for abstract_el in meta.findall("./abstract"):
            # skip graphical abstracts, teasers, etc.; keep the main abstract(s)
            if abstract_el.get("abstract-type", "") in ("", "structured", "summary"):
                article.abstract.extend(_parse_abstract(abstract_el))
        article.keywords = [k for k in (_text(kw) for kw in meta.iter("kwd")) if k]
        article.subjects = [s for s in (_text(sub) for sub in meta.iter("subject")) if s]

    body = root.find("./body")
    if body is not None:
        loose = _paragraphs(body)                  # text directly under <body>
        if loose:
            article.body.append(Section("Body", ["Body"], "other", loose))
        _walk_sections(body, [], "", article.body)

    # A block break ends a match even when one block ends in "NCT" and the
    # next starts with digits. Inline formatting still joins normally.
    search_text = clean_text("".join(_iter_text(root, block_separator="\0")))
    article.nct_ids = sorted({m.replace(" ", "") for m in _NCT_RE.findall(search_text)})
    return article
