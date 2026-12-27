"""CohortX demo: upload NXML -> parse -> Arch A / Arch B -> compare.

    python website/app.py            (from the repository root)
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import gradio as gr

import backend
from views import CSS, article_html, results_html

SOURCES = ["Run the model", "Use saved result"]


def on_file_change(path):
    """A new file clears everything from the previous one."""
    off = gr.update(interactive=False)
    return (None, article_html(None), results_html(None, None), "",
            gr.update(interactive=bool(path)), off, off, gr.update(value=None, visible=False))


def failed(message):
    """Report a problem without raising, so that the controls are always unlocked afterwards."""
    gr.Warning(message, duration=None)
    return f"**Failed.** {message}"


def on_parse(path, progress=gr.Progress()):
    progress(0.2, desc="Parsing and segmenting the article")
    try:
        parsed = backend.parse(path)
    except Exception as exc:
        return None, article_html(None), results_html(None, None), failed(f"Could not parse this file. {exc}")
    # Saved results are matched by PMCID, so only trust a PMC-style file name.
    match = re.match(r"PMC(\d+)", Path(path).name, re.I)
    state = {**parsed, "saved_id": match[1] if match else "", "a": None, "b": None}
    return state, article_html(state), results_html(None, None), "Parsed. Choose an architecture to run."


def _export(state):
    folder = Path(tempfile.mkdtemp())
    path = folder / f"PMC{state['article']['pmcid'] or 'unknown'}_predictions.json"
    path.write_text(json.dumps({"pmcid": state["article"]["pmcid"], "arch_a": state["a"],
                                "arch_b": state["b"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    return gr.update(value=str(path), visible=True)


def on_arch_a(state, progress=gr.Progress()):
    try:
        result = backend.run_arch_a(state["article"], lambda f, m: progress(f, desc=m))
    except Exception as exc:
        return gr.skip(), gr.skip(), failed(f"Arch A failed. {exc}"), gr.skip()
    state = {**state, "a": result}
    missing = any(result.get(n) is None for n in ("conditions", "study_type", "eligibility_criteria"))
    status = "Arch A finished." if not missing else (
        "Arch A finished with some fields unavailable. See the notes under each field.")
    return state, results_html(state["a"], state["b"]), status, _export(state)


def on_arch_b(state, source, progress=gr.Progress()):
    progress(0.1, desc="Arch B: loading the model and generating. This can take a few minutes.")
    try:
        if source == SOURCES[1]:
            result = backend.saved_arch_b(state["saved_id"])
        else:
            result = backend.run_arch_b(state["article"])
    except Exception as exc:
        return gr.skip(), gr.skip(), failed(str(exc)), gr.skip()
    state = {**state, "b": result}
    return state, results_html(state["a"], state["b"]), "Arch B finished.", _export(state)


with gr.Blocks(title="CohortX cohort criteria extractor") as demo:
    state = gr.State(None)
    gr.Markdown("# Cohort criteria extractor\n"
                "Upload a PMC article and compare what Architecture A and Architecture B extract from it.")
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            upload = gr.File(label="1. Upload NXML file", file_types=[".nxml", ".xml"], type="filepath")
            parse_button = gr.Button("2. Parse article", interactive=False, variant="primary")
            a_button = gr.Button("3. Run Arch A", interactive=False)
            source = gr.Radio(SOURCES, value=SOURCES[0], label="Arch B source",
                              info="Saved results exist only for the fold 0 articles.")
            b_button = gr.Button("4. Run Arch B", interactive=False)
            status = gr.Markdown("")
        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("Results"):
                    results = gr.HTML(results_html(None, None))
                    download = gr.DownloadButton("Download results (JSON)", visible=False)
                with gr.Tab("Parsed article"):
                    article = gr.HTML(article_html(None))

    controls = [upload, parse_button, a_button, b_button, source]

    def lock():
        return [gr.update(interactive=False) for _ in controls] + ["Working..."]

    def unlock(path, current):
        return [gr.update(interactive=True), gr.update(interactive=bool(path)),
                gr.update(interactive=bool(current)), gr.update(interactive=bool(current)),
                gr.update(interactive=True)]

    upload.change(on_file_change, upload,
                  [state, article, results, status, parse_button, a_button, b_button, download])

    for button, function, inputs, outputs in (
        (parse_button, on_parse, [upload], [state, article, results, status]),
        (a_button, on_arch_a, [state], [state, results, status, download]),
        (b_button, on_arch_b, [state, source], [state, results, status, download]),
    ):
        # Controls stay locked during a step. One step at a time also protects GPU memory.
        button.click(lock, None, controls + [status]).then(
            function, inputs, outputs, concurrency_limit=1, concurrency_id="models",
            show_progress_on=[article if button is parse_button else results],
        ).then(unlock, [upload, state], controls)


if __name__ == "__main__":
    demo.queue().launch(css=CSS, theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
                        max_file_size="30mb")
