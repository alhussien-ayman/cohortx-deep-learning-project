"""Step 1 - Parse a PMC .nxml (JATS XML) file into an Article.

What we keep:
  * title, abstract (each structured part separately), keywords, article type,
    journal subject categories, trial ids (NCT...) as a feature
  * every body section with its heading and the full heading path
    (e.g. ["Methods", "Study population", "Exclusion criteria"])
  * paragraphs in reading order, including lists and selected criteria tables

What we drop:
  * citation markers ([1], (2, 3)), figures, non-criteria tables, display formulas,
    supplementary material, references and back matter
  * non-content body sections (acknowledgements, funding, conflicts of interest,
    author contributions, abbreviations, data availability)

Usage:
    from shared.parse import parse_nxml
    article = parse_nxml("data/original/PMC_NXML_Archives/PMC10011737.nxml")
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterator, Optional

from lxml import etree

from shared.schema import Article, Section

# Skip these during inline flattening. Tables have a separate structured reader.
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


def _citation(node) -> bool:
    return node is not None and _local(node) == "xref" and node.get("ref-type") in ("bibr", "fn")


def _tail(child) -> str:
    """Drop a range separator only when both neighbors are removed citations."""
    tail = child.tail or ""
    if _citation(child) and _citation(child.getnext()) and re.fullmatch(r"[\s,;–—-]+", tail):
        return ""
    return tail


def _iter_text(el, skip_lists: bool = False, block_separator: str = "") -> Iterator[str]:
    """Yield the text of `el`, skipping unwanted elements but keeping their tails."""
    name = _local(el)
    if not name:                                   # comments, processing instructions
        return
    if name in _SKIP_TAGS or _citation(el):
        return
    if skip_lists and name in ("list", "sec"):
        return
    if name == "break":
        yield " "
        return
    if name == "sup":
        # Citation ranges leave separators behind after their xrefs disappear.
        content = "".join(_inner_text(el, skip_lists, block_separator))
        prev = el.getprevious()
        if re.fullmatch(r"[\s,;–—-]*", content):
            if el.find(".//xref") is not None or (_citation(prev) and _citation(el.getnext())):
                return
        parent = el.getparent()
        prefix = prev.tail if prev is not None else getattr(parent, "text", "")
        if re.search(r"(?<!\d)10$", prefix or "") and re.fullmatch(r"[+−-]?\d+", content):
            yield "^"
        yield content
        return
    separate = bool(block_separator) and name in _TEXT_BLOCKS
    if separate:
        yield block_separator
    yield from _inner_text(el, skip_lists, block_separator)
    if separate:
        yield block_separator


def _inner_text(el, skip_lists: bool, block_separator: str) -> Iterator[str]:
    """Read the contents of an element, keeping text after skipped children."""
    if el.text:
        yield el.text
    for child in el:
        yield from _iter_text(child, skip_lists, block_separator)
        if child.tail:
            yield _tail(child)


def clean_text(text: str) -> str:
    """Normalise unicode and whitespace, remove leftovers of citation markers."""
    # Mark powers of ten before compatibility normalization flattens superscripts.
    text = re.sub(r"(?<!\d)10(?=[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹])", "10^", text)
    text = unicodedata.normalize("NFKC", text)
    text = _EMPTY_BRACKETS.sub("", text)
    text = re.sub(r"\s+", " ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text.strip()


def _text(el, skip_lists: bool = False) -> str:
    return clean_text("".join(_iter_text(el, skip_lists))) if el is not None else ""


# --------------------------------------------------------------------------- #
# Paragraphs and sections
# --------------------------------------------------------------------------- #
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


def _blocks(container) -> Iterator[str | etree._Element]:
    """Yield prose and structural elements in XML order, including text after a list."""
    mixed = _local(container) in {"p", "list-item", "td", "th"}
    inline = [container.text or ""] if mixed else []
    for child in container:
        name = _local(child)
        if name == "caption" and _local(container) == "boxed-text":
            if caption := _text(child):
                yield caption
        elif name in _BLOCK_TAGS or name in {"list-item", "sec", "table-wrap"}:
            if text := clean_text("".join(inline)):
                yield text
            inline.clear()
            if name in {"sec", "table-wrap", "list"}:
                yield child
            else:
                yield from _blocks(child)
        elif mixed and name not in {"title", "caption"}:
            inline.extend(_iter_text(child))
        if mixed and child.tail:
            inline.append(_tail(child))
    if text := clean_text("".join(inline)):
        yield text


_CRITERIA_LABEL = re.compile(r"(?:inclusion|exclusion|eligibility) criteria\s*:?", re.I)


def _sections(container, path: list[str], section_type: str, type_attr: str = "",
              lead: str = "") -> Iterator[Section]:
    """Keep prose runs on either side of a subsection or labelled list separate."""
    paragraphs = [lead] if lead else []
    heading = path[-1] if path else "Body"

    def flush() -> Iterator[Section]:
        if paragraphs:
            yield Section(heading, path or ["Body"], section_type, paragraphs.copy())
            paragraphs.clear()

    def consume(parent) -> Iterator[Section]:
        for block in _blocks(parent):
            if isinstance(block, str):
                # Decorative dividers and periods left after skipped formulas.
                if not re.fullmatch(r"[.,;*\s\u200b\u200c]+", block):
                    paragraphs.append(block)
                continue
            name = _local(block)
            if name == "list":
                if paragraphs and _CRITERIA_LABEL.fullmatch(paragraphs[-1]):
                    label = paragraphs.pop()
                    yield from flush()
                    # Keep the original lead-in once and scope its heading to this list.
                    yield from _sections(block, path + [label.rstrip(":")], section_type,
                                         type_attr, lead=label)
                else:
                    yield from consume(block)
            elif name == "table-wrap":
                tables = list(_table_sections(block, path))
                if tables:
                    yield from flush()
                    yield from tables
            else:
                title = _text(block.find("title"))
                if section_type != "abstract" and _DROP_HEADINGS.search(title):
                    continue
                yield from flush()
                child_path = path + [title] if title else path
                attr = block.get("sec-type", "") or type_attr
                kind = "abstract" if section_type == "abstract" else classify_section(child_path, attr)
                yield from _sections(block, child_path, kind, attr)

    yield from consume(container)
    yield from flush()


def _table_sections(wrap, path: list[str]) -> Iterator[Section]:
    """Extract simple criteria tables only, keeping each cell with its column and row."""
    caption = _text(wrap.find("caption"))
    if re.search(r"\b(?:ancillary|tissue|study selection|articles|publications)\b", caption, re.I):
        return
    rows = wrap.findall(".//tr")
    if not rows:
        return
    headers = [_text(cell) for cell in rows[0].findall("th")]
    label = wrap.findtext("label") or wrap.get("id") or "Table"
    base = path + [label.strip(), caption]
    if [h.casefold() for h in headers] == ["term", "definition"]:
        # Diagnostic definitions support interpreting the cohort. Keep the term
        # with its definition, without assigning an inclusion/exclusion label.
        for number, row in enumerate(rows[1:], 1):
            cells = row.findall("td")
            if len(cells) != 2:
                continue
            term = _text(cells[0])
            if re.search(r"\b(?:diagnosis|diagnostic) criteria\b", term, re.I):
                yield from _sections(cells[1], base + [f"Row {number}", term], "methods")
        return
    if not re.search(r"\b(?:inclusion|exclusion|eligibility) criteria\b", caption, re.I):
        return
    if headers:
        if not all(_CRITERIA_LABEL.fullmatch(h) for h in headers):
            return
        rows = rows[1:]
    # Avoid inferring column associations for spanned cells or review search results.
    cells = [row.findall("td") for row in rows]
    if any(len(row) != (len(headers) or 1) for row in cells):
        return
    for cell in wrap.iter("th", "td"):
        if any(cell.get(attr, "1") != "1" for attr in ("rowspan", "colspan")):
            return
        if re.match(r"^(?:studies|papers|articles|trials)\b", _text(cell), re.I):
            return

    for number, row in enumerate(cells, 1):
        for col, cell in enumerate(row):
            location = base + [f"Row {number}"]
            if headers:
                location.append(headers[col])
            for section in _sections(cell, location, "methods"):
                # A <break/> can also be a line wrap inside a single rule.
                section.paragraphs = [
                    part for text in section.paragraphs
                    for part in re.split(r"\s+(?=[•●]|\(\d+\)\s)", text)
                ]
                yield section


def _parse_abstract(abstract_el) -> list[Section]:
    """Preserve direct paragraphs and structured subsections in reading order."""
    return list(_sections(abstract_el, ["Abstract"], "abstract"))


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
        article.body.extend(_sections(body, [], "other"))
    for table in root.findall("./floats-group/table-wrap"):
        article.body.extend(_table_sections(table, []))

    # A block break ends a match even when one block ends in "NCT" and the
    # next starts with digits. Inline formatting still joins normally.
    search_text = clean_text("".join(_iter_text(root, block_separator="\0")))
    article.nct_ids = sorted({m.replace(" ", "") for m in _NCT_RE.findall(search_text)})
    return article
