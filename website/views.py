"""HTML for the parsed article and the results. All article and model text is escaped."""
from __future__ import annotations

from html import escape

LABELS = {"conditions": "Conditions", "study_type": "Study type", "sex": "Sex",
          "minimum_age": "Minimum age", "maximum_age": "Maximum age"}


def article_html(parsed: dict | None) -> str:
    if not parsed:
        return "<p class='cx-empty'>Upload an NXML file, then parse it.</p>"
    a = parsed["article"]
    sections = a["abstract"] + a["body"]
    blocks = "".join(
        f"<details><summary>{escape(' > '.join(s['heading_path']))}"
        f"<span class='cx-note'> {escape(s['section_type'])}</span></summary>"
        + "".join(f"<p>{escape(p)}</p>" for p in s["paragraphs"]) + "</details>"
        for s in sections)
    keywords = f"<p>Keywords: {escape(', '.join(a['keywords']))}</p>" if a["keywords"] else ""
    return (f"<div class='cx'><h3>{escape(a['title'] or 'Untitled article')}</h3>"
            f"<p class='cx-note'>PMC{escape(a['pmcid'])}: {len(sections)} sections, "
            f"{parsed['n_sentences']} sentences, {parsed['n_passages']} passages</p>"
            f"{keywords}<div class='cx-scroll'>{blocks}</div></div>")


def _value(result: dict | None, name: str) -> str:
    if result is None:
        return "<span class='cx-note'>Not run</span>"
    value = result.get(name)
    if value is None:
        body = "<span class='cx-note'>Unavailable</span>"
    elif isinstance(value, list):
        body = "<br>".join(escape(str(v)) for v in value)
    else:
        body = escape(str(value))
    note = result["notes"].get(name, "")
    return f"<div class='cx-value'>{body}</div><div class='cx-note'>{escape(note)}</div>"


def _same(a: dict | None, b: dict | None, name: str) -> str:
    if not a or not b or a.get(name) is None or b.get(name) is None:
        return ""
    x, y = a[name], b[name]
    if isinstance(x, list):
        x, y = sorted(v.casefold() for v in x), sorted(v.casefold() for v in y)
    return "Same" if x == y else "Different"


def results_html(a: dict | None, b: dict | None) -> str:
    if not a and not b:
        return "<p class='cx-empty'>Run Arch A or Arch B to see results here.</p>"
    rows = "".join(
        f"<tr><th scope='row'>{label}</th><td>{_value(a, name)}</td><td>{_value(b, name)}</td>"
        f"<td class='cx-note'>{_same(a, b, name)}</td></tr>" for name, label in LABELS.items())
    criteria = "".join(
        f"<section><h4>{title}</h4><div class='cx-criteria cx-scroll'>{_value(r, 'eligibility_criteria')}"
        "</div></section>" for title, r in (("Arch A", a), ("Arch B", b)))
    evidence_labels = {**LABELS, "eligibility_criteria": "Eligibility criteria · retrieved passages"}
    evidence = "".join(
        f"<details><summary>{escape(evidence_labels.get(name, name))}</summary>"
        + "".join(f"<p><span class='cx-note'>{escape(p['heading'])}</span><br>{escape(p['text'])}</p>"
                  for p in passages) + "</details>"
        for name, passages in (a or {}).get("evidence", {}).items() if passages)
    if evidence:
        evidence = f"<h3>Arch A evidence passages</h3>{evidence}"
    return ("<div class='cx'><div class='cx-wide'><table><thead><tr><th>Field</th><th>Arch A</th>"
            f"<th>Arch B</th><th>Match</th></tr></thead><tbody>{rows}</tbody></table></div>"
            f"<h3>Eligibility criteria</h3><div class='cx-columns'>{criteria}</div>{evidence}</div>")


CSS = """
.cx-empty, .cx-note { color: var(--body-text-color-subdued); font-size: .9em; }
.cx-empty { padding: 1.5rem 0; }
.cx-wide { overflow-x: auto; }
.cx table { width: 100%; border-collapse: collapse; }
.cx th, .cx td { text-align: left; vertical-align: top; padding: .65rem .75rem;
                 border-bottom: 1px solid var(--border-color-primary); }
.cx-value { font-weight: 600; }
.cx-columns { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }
.cx-criteria .cx-value { white-space: pre-wrap; font-weight: 400; }
.cx-scroll { max-height: 420px; overflow-y: auto; }
.cx details { padding: .4rem 0; border-bottom: 1px solid var(--border-color-primary); }
.cx summary { cursor: pointer; }
"""
