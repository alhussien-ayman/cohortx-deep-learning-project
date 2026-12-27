"""Clean repeated text in deployed eligibility predictions."""

import re


# Match adjacent words and short phrases without consuming numbers or operators.
_REPEAT = re.compile(r"(?<!\S)([a-z]{3,}(?: [a-z]{3,}){0,4})(?: \1)+(?=$|[ ,.;:])", re.I)
_BULLET = re.compile(r"^(?:\\?[*•-]\s+)+")
_CONSENT = re.compile(
    r"(ability to |able to )(?:give |provide )?((?:written )?informed )?consent"
)


def _clean_line(raw: str) -> str:
    line = _BULLET.sub("", " ".join(raw.split()))
    line = re.sub(r"\\+([<>])", r"\1", line)
    while _REPEAT.search(line):
        line = _REPEAT.sub(r"\1", line)
    # A decoder loop can leave interleaved modifiers after adjacent repeats collapse.
    return re.sub(r"\b(?:informed written informed|written informed written) consent\b",
                  "written informed consent", line, flags=re.I)


def _clean_section(body: str) -> str:
    """Keep the first position of each criterion, comparing only within this section."""
    lines: dict[str, tuple[int, str]] = {}
    for raw in body.splitlines():
        line = _clean_line(raw)
        key = line.rstrip(".;")
        # Units can be case-sensitive, for example mM and mm.
        if not any(char.isdigit() for char in key):
            key = key.casefold()
        if not key or key in {"*", "-", "•"}:
            continue

        # Prefer the most specific generated version of a standalone consent
        # requirement. Different subjects, negations and purposes stay separate.
        match = _CONSENT.fullmatch(key)
        specificity = 0
        if match:
            key = match[1] + "consent"
            specificity = len((match[2] or "").split())
        if key not in lines or specificity > lines[key][0]:
            lines[key] = (specificity, line)
    return "\n".join(f"* {line}" for _, line in lines.values())


def clean_prediction(text: str) -> str:
    """Deduplicate the two generated lists independently, preserving empty sections."""
    if not text.startswith("Inclusion Criteria:"):
        return text
    # Text copied from the website can have all the bullets on one line.
    if "\n" not in text and "Exclusion Criteria:" in text:
        text = text.replace("Exclusion Criteria:", "\n\nExclusion Criteria:", 1)
        text = re.sub(r"(?<!\d) +\\?[*•] +", "\n* ", text)
    inclusion, separator, exclusion = text.partition("\n\nExclusion Criteria:")
    if not separator:
        return text
    inc = _clean_section(inclusion.removeprefix("Inclusion Criteria:"))
    exc = _clean_section(exclusion)
    return "\n\n".join((f"Inclusion Criteria:\n\n{inc}".rstrip(),
                        f"Exclusion Criteria:\n\n{exc}".rstrip()))
