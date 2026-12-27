"""HTML and styles for the page. All article and model text is escaped."""
from __future__ import annotations

import re
from html import escape

LABELS = {"conditions": "Conditions", "study_type": "Study type", "sex": "Sex",
          "minimum_age": "Minimum age", "maximum_age": "Maximum age"}
ARCHS = {"a": "Arch A", "b": "Arch B"}


# --------------------------------------------------------------------------- #
# Article
# --------------------------------------------------------------------------- #
GUIDE = (
    ("Conditions", "The diseases or problems the study is about", "Four T5 models suggest names, then vote"),
    ("Study type", "Interventional or observational", "PubMedBERT together with TF-IDF"),
    ("Sex", "Who can take part: all, female or male", "Keyword rules"),
    ("Minimum and maximum age", "The age limits of the participants", "Rules first, then PubMedBERT"),
    ("Eligibility criteria", "Who is included and who is excluded", "A BART model writes them from retrieved passages"),
)


def _guide() -> str:
    """What each field means and how each architecture answers it."""
    rows = "".join(f"<tr><th scope='row'>{field}<br><span class='cx-note'>{meaning}</span></th>"
                   f"<td data-arch='Arch A'>{method}</td>"
                   + (f"<td data-arch='Arch B' rowspan='{len(GUIDE)}'>One Qwen2.5 model reads the article and "
                      "writes all the fields together</td>" if i == 0 else "") + "</tr>"
                   for i, (field, meaning, method) in enumerate(GUIDE))
    return ("<table class='cx-table cx-guide'><thead><tr><th scope='col'>Field</th>"
            "<th scope='col'>How Arch A answers</th><th scope='col'>How Arch B answers</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def heading_html(parsed: dict | None) -> str:
    """Title of the open article. It stays visible above both tabs."""
    if not parsed:
        return ("<div class='cx cx-start'><h2>Choose an article to begin</h2>"
                "<p>Upload a PMC article, or try one of the examples. You will get its conditions, "
                "study type, sex, age limits and eligibility criteria, with Architecture A and "
                f"Architecture B side by side.</p>{_guide()}</div>")
    a = parsed["article"]
    count = len(a["abstract"]) + len(a["body"])
    keywords = f"<p class='cx-note'>Keywords: {escape(', '.join(a['keywords']))}</p>" if a["keywords"] else ""
    return (f"<div class='cx cx-title'><h2>{escape(a['title'] or 'Untitled article')}</h2>"
            f"<p class='cx-note'>PMC{escape(a['pmcid'])}, {count} sections, {parsed['n_sentences']} sentences, "
            f"{parsed['n_passages']} passages</p>{keywords}</div>")


def article_html(parsed: dict | None) -> str:
    if not parsed:
        return "<div class='cx'><p class='cx-empty'>The text of the article will appear here.</p></div>"
    a = parsed["article"]
    blocks = []
    for i, s in enumerate(a["abstract"] + a["body"]):
        path = s["heading_path"] or [s["heading"] or "Untitled section"]
        depth = min(len(path) - 1, 3)
        blocks.append(
            f"<details class='cx-depth-{depth}'{' open' if i == 0 else ''}>"
            f"<summary><span class='cx-summary'>{escape(path[-1])}</span></summary>"
            + "".join(f"<p>{escape(p)}</p>" for p in s["paragraphs"]) + "</details>")
    return f"<div class='cx cx-article'>{''.join(blocks)}</div>"


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
def _short_paths(text: str) -> str:
    """Keep "models/..." and drop the private folders in front of it."""
    return re.sub(r"(?:[A-Za-z]:[\\/]|/)[^\n]*?(?=models[\\/])", "", text)


def _problem(note: str) -> str:
    """Short reason for a missing field. The full message stays one click away."""
    package = re.search(r"No module named '([^']+)'", note)
    if package:
        reason = f"Python package missing: {package[1]}"
    elif re.search(r"No models in|missing checkpoints|Missing PubMedBERT|Place one complete", note, re.I):
        reason = "Model files not found on this computer"
    else:
        reason = "This part could not run"
    return (f"<div class='cx-missing'>Unavailable</div><div class='cx-note'>{escape(reason)}</div>"
            f"<details class='cx-why'><summary>Show message</summary><p>{escape(_short_paths(note))}</p></details>")


SHOWN = 6   # criteria visible before "Show more"


def _criteria(text: str) -> str:
    """Criteria text as headings and lists. The wording is not changed."""
    out, items = [], []

    def close():
        if items:
            rows = [f"<li>{escape(i)}</li>" for i in items]
            # Hiding one or two rows would not save any space.
            cut = SHOWN if len(rows) > SHOWN + 2 else len(rows)
            out.append(f"<ul>{''.join(rows[:cut])}</ul>")
            if rows[cut:]:
                out.append(f"<details class='cx-why cx-more'><summary><span class='cx-closed'>Show {len(rows) - cut} more"
                           f"</span><span class='cx-opened'>Show less</span></summary>"
                           f"<ul>{''.join(rows[cut:])}</ul></details>")
            items.clear()

    for line in re.sub(r"\\([<>\[\]*~_])", r"\1", text).splitlines():
        line = line.strip()
        heading = re.match(r"\W*((?:key )?(?:inclusion|exclusion)(?: criteria)?)\s*(?::\W*|$)(.*)", line, re.I)
        bullet = re.match(r"(?:[*•-]|\d{1,2}[.)])\s+(.*)", line)
        if not line:
            continue
        if heading:
            close()
            out.append(f"<h4>{escape(heading[1].capitalize())}</h4>")
            line = heading[2]
            if line:
                out.append(f"<p>{escape(line)}</p>")
        elif bullet:
            items.append(bullet[1])
        else:
            close()
            out.append(f"<p>{escape(line)}</p>")
    close()
    return "".join(out)


def _shared_note(run: dict) -> str:
    """The note when every field has the same one, such as a saved result. It is then shown once."""
    result = run.get("result")
    notes = set(result["notes"].values()) if result and None not in result.values() else set()
    return notes.pop() if len(notes) == 1 else ""


def _cell(run: dict, name: str) -> str:
    """run = {"result", "error", "pending"} of one architecture."""
    if run.get("pending"):
        width = 90 if name == "eligibility_criteria" else 55
        lines = 4 if name == "eligibility_criteria" else 1
        return ("<span class='cx-hidden'>Working</span>"
                + "".join(f"<div class='cx-skeleton' style='width:{width - 9 * i}%'></div>" for i in range(lines)))
    result = run.get("result")
    if result is None:
        return "<span class='cx-note'>Failed</span>" if run.get("error") else "<span class='cx-note'>Not run</span>"
    value, note = result.get(name), result["notes"].get(name, "")
    if value is None:
        return _problem(note)
    if name == "eligibility_criteria":
        text = value if isinstance(value, str) else "\n".join(f"* {v}" for v in value)
        body = f"<div class='cx-criteria'>{_criteria(text)}</div>"
    elif isinstance(value, list):
        body = "".join(f"<div class='cx-value'>{escape(str(v))}</div>" for v in value)
    else:
        body = f"<div class='cx-value'>{escape(str(value))}</div>"
    return body if _shared_note(run) else f"{body}<div class='cx-note'>{escape(note)}</div>"


def _same(a: dict | None, b: dict | None, name: str) -> str:
    if not a or not b or a.get(name) is None or b.get(name) is None:
        return ""
    x, y = a[name], b[name]
    if isinstance(x, list) and isinstance(y, list):
        x, y = sorted(v.casefold() for v in x), sorted(v.casefold() for v in y)
    if x == y:
        return "<span class='cx-same'>Same</span>"
    # Two names can mean the same condition, so only the wording is compared.
    return f"<span class='cx-diff'>{'Different wording' if name == 'conditions' else 'Different'}</span>"


def results_html(runs: dict | None) -> str:
    """runs = {"a": run, "b": run}. None means that no article is open."""
    if runs is None:
        return ""
    a, b = runs["a"], runs["b"]
    errors = "".join(
        f"<div class='cx-error' role='alert'><strong>{ARCHS[key]} did not finish.</strong> {escape(_short_paths(run['error']))}</div>"
        for key, run in runs.items() if run.get("error"))
    rows = "".join(
        f"<tr><th scope='row'>{label}</th><td data-arch='Arch A'>{_cell(a, name)}</td>"
        f"<td data-arch='Arch B'>{_cell(b, name)}</td>"
        f"<td class='cx-match'>{_same(a.get('result'), b.get('result'), name)}</td></tr>"
        for name, label in LABELS.items())
    criteria = "".join(f"<section aria-label='{ARCHS[key]}'><h4 class='cx-arch'>{ARCHS[key]}</h4>"
                       f"{_cell(run, 'eligibility_criteria')}</section>" for key, run in runs.items())
    heads = "".join(f"<th scope='col'>{ARCHS[key]}" + (f"<br><span class='cx-note'>{escape(note)}</span>"
                    if (note := _shared_note(run)) else "") + "</th>" for key, run in runs.items())
    names = {**LABELS, "eligibility_criteria": "Eligibility criteria"}
    evidence = "".join(
        f"<details><summary><span class='cx-summary'>{escape(names.get(name, name))}</span>"
        f"<span class='cx-note'>{len(passages)} passage{'s' if len(passages) != 1 else ''}</span></summary>"
        + "".join(f"<p><span class='cx-note'>{escape(p['heading'])}</span><br>{escape(p['text'])}</p>"
                  for p in passages) + "</details>"
        for name, passages in ((a.get("result") or {}).get("evidence") or {}).items() if passages)
    if evidence:
        evidence = f"<h3>Passages Arch A used</h3><div class='cx-article'>{evidence}</div>"
    return (f"<div class='cx'>{errors}<div class='cx-split'><div><table class='cx-table'><thead><tr><th scope='col'>Field</th>"
            f"{heads}<th scope='col'>Comparison</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div><div><h3>Eligibility criteria</h3>"
            f"<div class='cx-columns'>{criteria}</div></div></div>{evidence}</div>")


# --------------------------------------------------------------------------- #
# Side panel
# --------------------------------------------------------------------------- #
def status_html(message: str = "", kind: str = "idle", seconds: int | None = None) -> str:
    """kind: idle, working, done or error."""
    if not message:
        return ""
    clock = f"<span class='cx-clock' aria-hidden='true'>{seconds} s</span>" if seconds is not None else ""
    return f"<div class='cx cx-status cx-{kind}' role='status'><span>{escape(message)}</span>{clock}</div>"


def models_html(parts: list[tuple[str, str, bool]]) -> str:
    rows = "".join(f"<div><dt>{escape(name)}</dt><dd class='{'cx-same' if ready else 'cx-note'}'>{escape(text)}</dd></div>"
                   for name, text, ready in parts)
    return (f"<details class='cx cx-models'><summary><span class='cx-summary'>What can run on this computer"
            f"</span></summary><dl>{rows}</dl></details>")


CSS = """
.gradio-container {
  --cx-accent: #0f766e; --cx-accent-soft: #e3f4f1; --cx-text: #14272b; --cx-muted: #52666b;
  --cx-line: #d9e3e4; --cx-surface: #ffffff; --cx-warn: #8a4b08; --cx-bad: #a32a22; --cx-bad-soft: #fcefed;
  max-width: none !important; margin: 0 !important; padding: 0 !important;
}
.dark .gradio-container, .gradio-container.dark {
  --cx-accent: #4fd1c0; --cx-accent-soft: #143a38; --cx-text: #e4eeee; --cx-muted: #9db2b5;
  --cx-line: #2a3d41; --cx-surface: #15252a; --cx-warn: #edb46d; --cx-bad: #ffa69c; --cx-bad-soft: #3a1f1d;
}
.gradio-container ::selection { background: var(--cx-accent); color: var(--cx-surface); }
.gradio-container :is(button, a, summary, [type=radio]):focus-visible { outline: 2px solid var(--cx-accent) !important; outline-offset: 2px; }

/* Page frame */
#cx-head h1 { font-size: 1.5rem; font-weight: 600; line-height: 1.2; margin: 0; color: var(--cx-text); }
#cx-head p { text-wrap: balance; margin: .3rem 0 0; color: var(--cx-muted); }
.gradio-container .html-container { padding: 0; }
.gradio-container .fillable, .gradio-container main { max-width: none !important; padding: 0 !important; }
#cx-main { gap: 0; align-items: stretch; flex-wrap: nowrap; min-height: 100vh; }
#cx-side { flex: 0 0 372px !important; gap: 1.1rem; padding: 1.75rem 1.5rem; background: var(--cx-surface);
           border-right: 1px solid var(--cx-line); }
#cx-side > * { flex: 0 0 auto !important; }
#cx-side .form, #cx-side .form > .block { border: 0; background: none; box-shadow: none; }
#cx-side .form { gap: 1.1rem; }
#cx-side .form > .block { padding: 0; }
#cx-results { flex: 1 1 0 !important; padding: 1.75rem 2.5rem 3rem; }
#cx-side .block, #cx-results .block { overflow: visible; }
#cx-results .tabitem { padding: 1rem 0 0; }
#cx-file { min-height: 0; }
#cx-file .wrap { font-size: 1rem; line-height: 1.45; padding-top: 1.25rem; }
#cx-file .icon-wrap { width: 22px; margin-bottom: .25rem; }
#cx-status:not(:has(.cx-status)) { display: none; }
#cx-results button[role=tab] { font-size: 1rem; }
#cx-results button[role=tab][aria-selected=true] { color: var(--cx-accent); font-weight: 600; }
#cx-actions { gap: .5rem; }
#cx-actions button { transition: none; }
#cx-side .form label:has(input) { padding: .3rem .65rem; }
#cx-side .form .wrap { gap: .4rem; }
#cx-examples .wrap { flex-direction: column; gap: .4rem; }
#cx-examples label { width: 100%; }
#cx-actions button { min-height: 44px; min-width: 0; }
#cx-top { gap: 1.5rem; align-items: flex-start; justify-content: space-between; }
#cx-top > .block { flex: 1 1 0; min-width: 0; }
#cx-download { flex: 0 0 auto; width: auto; min-width: 0; min-height: 44px; font-size: 1rem; }

/* Shared text */
.cx { color: var(--cx-text); font-size: 1rem; line-height: 1.5; }
.cx p, .cx li, .cx dd, .cx dt { color: inherit; }
.cx h2 { font-size: 1.375rem; font-weight: 600; line-height: 1.3; margin: 0; color: var(--cx-text);
         text-wrap: balance; max-width: 60ch; }
.cx h3 { font-size: 1.125rem; font-weight: 600; margin: 2.25rem 0 .75rem; color: var(--cx-text); }
.cx h4 { font-size: 1rem; font-weight: 600; margin: 1.1rem 0 .35rem; color: var(--cx-text); }
.cx .cx-note { color: var(--cx-muted); font-size: .875rem; font-weight: 400; }
.cx-title p { margin: .35rem 0 0; }
.cx .cx-table.cx-guide { margin-top: 2rem; }
.cx .cx-table.cx-guide tbody th { color: var(--cx-text); font-weight: 600; }
.cx .cx-table.cx-guide thead th:nth-child(1) { width: 36%; }
.cx .cx-table.cx-guide td { padding-right: 2rem; }
.cx-start p { max-width: 62ch; margin: .6rem 0 0; color: var(--cx-muted); }
.cx-empty { color: var(--cx-muted); padding: 1rem 0; }
.cx-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }

/* Results table */
.cx .cx-table { width: 100%; border-collapse: collapse; table-layout: fixed; margin: 0; border: 0; }
.cx .cx-table th, .cx .cx-table td { border: 0; border-bottom: 1px solid var(--cx-line); text-align: left;
  vertical-align: top; padding: .8rem .75rem .8rem 0; background: none; overflow-wrap: anywhere; }
.cx .cx-table tr { background: none; border: 0; }
.cx .cx-table thead th { font-size: .875rem; font-weight: 600; color: var(--cx-text); padding-block: .5rem; }
.cx .cx-table thead th:nth-child(1) { width: 7.75rem; }
.cx .cx-table thead th:nth-child(4) { width: 6.5rem; }
.cx .cx-table tbody th { font-weight: 400; color: var(--cx-muted); }
.cx-value { font-weight: 600; font-size: 1.0625rem; font-variant-numeric: tabular-nums; }
.cx-missing { color: var(--cx-muted); }
.cx .cx-same { color: var(--cx-accent); font-weight: 600; }
.cx .cx-diff { color: var(--cx-warn); font-weight: 600; }
.cx-why summary { font-size: .875rem; color: var(--cx-accent); cursor: pointer; text-decoration: underline;
                  text-underline-offset: 3px; list-style: none; padding: .2rem 0; }
.cx-why summary::-webkit-details-marker { display: none; }
.cx-more ul { margin-top: .4rem; }
.cx-more[open] { display: flex; flex-direction: column-reverse; align-items: flex-start; }
.cx-more[open] .cx-closed, .cx-more:not([open]) .cx-opened { display: none; }
.cx-why p { font-size: .875rem; color: var(--cx-muted); margin: .25rem 0 0; }

/* Eligibility */
.cx-split > div { min-width: 0; }
.cx-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 2.5rem; }
.cx-columns section { min-width: 0; border-top: 1px solid var(--cx-line); padding-top: .7rem; }
.cx .cx-arch { margin: 0 0 .5rem; color: var(--cx-muted); font-size: .875rem; }
.cx-criteria ul { list-style: disc; padding-left: 1.15rem; margin: 0; }
.cx-criteria li { margin: 0 0 .4rem; max-width: 65ch; overflow-wrap: anywhere; }
.cx-criteria li::marker { color: var(--cx-accent); }
.cx-criteria p { margin: 0 0 .5rem; max-width: 65ch; }
.cx-criteria > h4:first-child { margin-top: 0; }
.cx-criteria + .cx-note { margin-top: .75rem; }

/* Expandable rows: article sections, evidence, models */
.cx-article details { border-bottom: 1px solid var(--cx-line); }
.cx-article summary, .cx-models summary { display: flex; align-items: baseline; gap: .6rem; cursor: pointer;
  padding: .65rem 0; list-style: none; }
.cx-article summary::-webkit-details-marker, .cx-models summary::-webkit-details-marker { display: none; }
.cx-article summary::before, .cx-models summary::before { content: ""; flex: none; width: .42rem; height: .42rem;
  border: solid var(--cx-muted); border-width: 0 1.5px 1.5px 0; transform: translateY(-.12rem) rotate(-45deg);
  transition: transform .18s cubic-bezier(.2, .8, .2, 1); }
.cx-article details[open] > summary::before, .cx-models[open] > summary::before {
  transform: translateY(-.18rem) rotate(45deg); }
.cx-article summary:hover .cx-summary, .cx-models summary:hover .cx-summary { color: var(--cx-accent); }
.cx-article details[open] > summary .cx-summary { font-weight: 600; }
.cx-article details > p { max-width: 70ch; margin: 0 0 .9rem 1.05rem; line-height: 1.6; }
.cx-depth-1 { margin-left: 1.25rem; } .cx-depth-2 { margin-left: 2.5rem; } .cx-depth-3 { margin-left: 3.75rem; }
.cx-models { font-size: .9375rem; }
.cx-models dl { margin: 0; }
.cx-models dl div { display: flex; justify-content: space-between; gap: 1rem; padding: .3rem 0; }
.cx-models dd { margin: 0; text-align: right; font-size: .875rem; }

/* Status */
.cx-status { display: flex; justify-content: space-between; gap: 1rem; border-radius: 8px;
             padding: .65rem .85rem; background: var(--cx-accent-soft); font-size: .9375rem; }
.cx-idle { background: none; padding-inline: 0; color: var(--cx-muted); }
.cx-status.cx-error, .cx-error { background: var(--cx-bad-soft); color: var(--cx-bad); }
div.cx-error:not(.cx-status) { border-radius: 8px; padding: .7rem .9rem; margin: 0 0 1rem; overflow-wrap: anywhere; }
.cx-error strong { color: inherit; }
.cx-clock { font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--cx-muted); }
.cx-skeleton { height: .95rem; border-radius: 4px; margin: .3rem 0 .55rem; background: var(--cx-line);
               animation: cx-wait 1.4s ease-in-out infinite alternate; }
@keyframes cx-wait { to { opacity: .45; } }

@media (min-width: 901px) {
  /* The controls stay in place. Only the results scroll. */
  #cx-main { height: 100vh; }
  #cx-side, #cx-results { height: 100%; overflow-y: auto; flex-wrap: nowrap; scrollbar-width: thin;
                          scrollbar-color: var(--cx-line) transparent; }
  #cx-results > * { flex-shrink: 0; }
}
@media (min-width: 1500px) {
  .cx-split { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.05fr); gap: 3.5rem; }
  .cx-split h3 { margin: 0 0 .5rem; line-height: 1.5; padding-top: .35rem; }
}
@media (max-width: 900px) {
  #cx-main { flex-direction: column; }
  #cx-main > * { width: 100%; min-width: 0 !important; }
  #cx-side { flex: none !important; padding: 1.25rem 1rem; border-right: 0; border-bottom: 1px solid var(--cx-line); }
  #cx-results { flex: none !important; padding: 1.5rem 1rem 2.5rem; }
}
@media (max-width: 640px) {
  .cx .cx-table thead { display: none; }
  .cx .cx-table, .cx .cx-table tbody { display: block; }
  .cx .cx-table tr { display: grid; grid-template-columns: 1fr 1fr; column-gap: 1rem; padding: .8rem 0;
                     border-bottom: 1px solid var(--cx-line); }
  .cx .cx-table th, .cx .cx-table td { border: 0; padding: 0; }
  .cx .cx-table tbody th { grid-column: 1; color: var(--cx-text); font-weight: 600; margin-bottom: .4rem; }
  .cx .cx-table .cx-match { grid-column: 2; grid-row: 1; text-align: right; }
  .cx .cx-table td[data-arch]::before { content: attr(data-arch); display: block; font-size: .875rem;
                                        color: var(--cx-muted); }
  .cx-columns { grid-template-columns: 1fr; gap: 1.5rem; }
}
@media (prefers-reduced-motion: reduce) {
  .cx-skeleton { animation: none; }
  .cx-article summary::before, .cx-models summary::before { transition: none; }
}
"""
