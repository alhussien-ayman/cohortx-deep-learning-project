"""CohortX demo: choose an article -> Arch A / Arch B -> compare.

    python website/app.py            (from the repository root)
"""
from __future__ import annotations

import json
import queue
import re
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr

import backend
from views import CSS, article_html, heading_html, models_html, results_html, status_html

SOURCES = ["Run the model", "Use saved result"]
MODEL_LOCK = threading.Lock()   # one model step at a time, also after a run is abandoned
EXAMPLES = backend.example_articles()
CHOOSE_FIRST = status_html("Choose an article first to turn on the buttons.")


# --------------------------------------------------------------------------- #
# Choosing an article
# --------------------------------------------------------------------------- #
def _runs(state, pending=()):
    if not state:
        return None
    return {k: {"result": state[k], "error": state["errors"].get(k), "pending": k in pending} for k in "ab"}


def _show(state, status):
    """Values for PAGE: everything that depends on the open article."""
    on = gr.update(interactive=bool(state))
    return (state, heading_html(state), article_html(state), results_html(_runs(state)), status,
            gr.update(value=None, visible=False), gr.update(visible=bool(state)), on, on, on)


def _open(path):
    try:
        parsed = backend.parse(path)
    except Exception as exc:
        return _show(None, status_html(f"This file could not be read. {exc} Try another NXML file.", "error"))
    # Saved results are matched by PMCID, so only trust a PMC-style file name.
    match = re.match(r"PMC(\d+)", Path(path).name, re.I)
    state = {**parsed, "saved_id": match[1] if match else "", "a": None, "b": None, "errors": {}}
    return _show(state, status_html("Article ready. Choose what to run."))


def on_upload(path):
    return (gr.update(value=None), *_open(path))


def on_example(name):
    return (gr.update(value=None), *_open(EXAMPLES[name]))


def on_clear():
    return _show(None, CHOOSE_FIRST)


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
def _export(state):
    path = Path(tempfile.mkdtemp()) / f"PMC{state['article']['pmcid'] or 'unknown'}_predictions.json"
    path.write_text(json.dumps({"pmcid": state["article"]["pmcid"], "arch_a": state["a"],
                                "arch_b": state["b"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    return gr.update(value=str(path), visible=True)


def _in_background(function):
    """Run function(report) in a thread. Yields the current step every second, then ("done" | "error", value)."""
    events, abandoned = queue.Queue(), threading.Event()

    def work():
        with MODEL_LOCK:
            if abandoned.is_set():
                return
            try:
                events.put(("done", function(lambda message: events.put(("step", message)))))
            except Exception as exc:
                events.put(("error", str(exc) or type(exc).__name__))

    threading.Thread(target=work, daemon=True).start()
    step = "Waiting for the previous run to finish"
    try:
        while True:
            try:
                kind, value = events.get(timeout=1)
            except queue.Empty:
                kind, value = "step", step
            step = value if kind == "step" else step
            yield kind, value
            if kind != "step":
                return
    finally:
        abandoned.set()


def run(which, state, source):
    """Run the chosen architectures and keep the page informed. Fills RUN_OUTPUTS."""
    saved = source == SOURCES[1]
    jobs = {
        "a": lambda report: backend.run_arch_a(state["article"], lambda _, message: report(message)),
        "b": lambda report: (report("Arch B: loading the saved result") if saved else
                             report("Arch B: loading the model and generating"),
                             backend.saved_arch_b(state["saved_id"]) if saved else
                             backend.run_arch_b(state["article"]))[1],
    }
    # A saved result is instant, so show it before the slow models.
    order = [k for k in ("ba" if saved else "ab") if k in which]
    state = {**state, "errors": {k: v for k, v in state["errors"].items() if k not in order}}
    for key in order:
        state[key] = None
    off, on, skip = gr.update(interactive=False), gr.update(interactive=True), gr.skip()
    started = time.monotonic()
    yield (state, results_html(_runs(state, order)), status_html("Starting", "working", 0),
           gr.update(visible=False), off, off, off)

    for i, key in enumerate(order):
        for kind, value in _in_background(jobs[key]):
            if kind == "step":
                clock = int(time.monotonic() - started)
                yield skip, skip, status_html(value, "working", clock), skip, skip, skip, skip
            elif kind == "done":
                state = {**state, key: value}
            else:
                state = {**state, "errors": {**state["errors"], key: value}}
        yield state, results_html(_runs(state, order[i + 1:])), skip, skip, skip, skip, skip

    seconds = int(time.monotonic() - started)
    failed = [k for k in order if k in state["errors"]]
    missing = sum(value is None for k in order if state[k] for name, value in state[k].items()
                  if name not in ("notes", "evidence"))
    if failed:
        status = status_html(" and ".join(f"Arch {k.upper()}" for k in failed)
                             + " did not finish. The reason is above the results.", "error", seconds)
    elif missing:
        status = status_html(f"Finished. {missing} field{'s' if missing > 1 else ''} could not run, "
                             "see the results.", "done", seconds)
    else:
        status = status_html("Finished.", "done", seconds)
    download = _export(state) if state["a"] or state["b"] else skip
    yield state, skip, status, download, on, on, on


def run_both(state, source):
    yield from run("ab", state, source)


def run_a(state, source):
    yield from run("a", state, source)


def run_b(state, source):
    yield from run("b", state, source)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
THEME = gr.themes.Base(
    primary_hue="teal", neutral_hue="slate", radius_size="md", text_size="lg",
    font=[gr.themes.LocalFont("Source Sans 3", weights=(400, 600)), "system-ui", "sans-serif"],
).set(
    body_background_fill="#f7faf9", body_background_fill_dark="#0f1c20",
    background_fill_primary_dark="#15252a", background_fill_secondary_dark="#15252a",
    block_background_fill="#ffffff", block_background_fill_dark="#15252a",
    border_color_primary="#d9e3e4", border_color_primary_dark="#2a3d41",
    block_label_text_color="#14272b", block_label_text_color_dark="#e4eeee",
    block_info_text_color="#52666b", block_info_text_color_dark="#9db2b5",
    button_primary_background_fill="#0f766e", button_primary_background_fill_hover="#115e59",
    button_primary_background_fill_dark="#4fd1c0", button_primary_background_fill_hover_dark="#7be0d2",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#0b2523",
    button_secondary_background_fill="#ffffff", button_secondary_background_fill_hover="#e3f4f1",
    button_secondary_background_fill_dark="#1b2f35", button_secondary_background_fill_hover_dark="#143a38",
    button_secondary_border_color="#b9c9cb", button_secondary_border_color_dark="#3a5157",
    button_border_width="1px", button_large_text_size="1.0625rem", button_large_text_weight="600",
    color_accent="#0f766e", checkbox_background_color_selected="#0f766e", checkbox_border_color_selected="#0f766e",
    checkbox_background_color_selected_dark="#4fd1c0", checkbox_border_color_selected_dark="#4fd1c0",
    checkbox_background_color="#ffffff", checkbox_background_color_dark="#0f1c20",
    checkbox_border_color="#8fa4a7", checkbox_border_color_dark="#6b8488",
    input_background_fill="#ffffff", input_background_fill_dark="#0f1c20",
    input_border_color="#b9c9cb", input_border_color_dark="#3a5157", input_border_width="1px",
    block_title_text_color="#14272b", block_title_text_color_dark="#e4eeee", block_title_text_weight="600",
)

with gr.Blocks(title="CohortX cohort criteria extractor", fill_width=True) as demo:
    state = gr.State(None)
    with gr.Row(elem_id="cx-main"):
        with gr.Column(scale=1, min_width=300, elem_id="cx-side"):
            gr.HTML("<h1>Cohort criteria extractor</h1><p>Upload a PMC article and compare what Architecture A "
                    "and Architecture B extract from it.</p>", elem_id="cx-head", padding=False)
            upload = gr.File(label="Article (NXML)", file_types=[".nxml", ".xml"], type="filepath",
                             height=132, elem_id="cx-file")
            example = gr.Radio(list(EXAMPLES), value=None, label="No file? Try an example",
                               info="Real articles from our 84 test articles, not used in training.",
                               visible=bool(EXAMPLES), elem_id="cx-examples")
            source = gr.Radio(SOURCES, value=SOURCES[0 if backend.arch_b_installed() else 1],
                              label="Arch B answer",
                              info="Saved results exist only for the examples and the other test articles.")
            status = gr.HTML(CHOOSE_FIRST, padding=False, elem_id="cx-status")
            with gr.Column(elem_id="cx-actions"):
                both_button = gr.Button("Run both", interactive=False, variant="primary")
                with gr.Row():
                    a_button = gr.Button("Arch A only", interactive=False, min_width=100)
                    b_button = gr.Button("Arch B only", interactive=False, min_width=100)
            gr.HTML(models_html(backend.installed_parts()), padding=False)
        with gr.Column(scale=3, min_width=320, elem_id="cx-results"):
            with gr.Row(elem_id="cx-top"):
                heading = gr.HTML(heading_html(None), padding=False)
                download = gr.DownloadButton("Download results", visible=False, size="md", elem_id="cx-download")
            with gr.Tabs(visible=False) as tabs:
                with gr.Tab("Results"):
                    results = gr.HTML(results_html(None), padding=False)
                with gr.Tab("Article text"):
                    article = gr.HTML(article_html(None), padding=False)

    buttons = [both_button, a_button, b_button]
    PAGE = [state, heading, article, results, status, download, tabs, *buttons]
    RUN_OUTPUTS = [state, results, status, download, *buttons]

    # One run at a time for all users protects GPU memory.
    running = [button.click(function, [state, source], RUN_OUTPUTS, concurrency_limit=1,
                            concurrency_id="models", show_progress="hidden")
               for button, function in zip(buttons, (run_both, run_a, run_b))]
    # Choosing another article stops following the current run.
    upload.upload(on_upload, upload, [example, *PAGE], cancels=running, show_progress="hidden")
    example.input(on_example, example, [upload, *PAGE], cancels=running, show_progress="hidden")
    upload.clear(on_clear, None, PAGE, cancels=running, show_progress="hidden")


if __name__ == "__main__":
    demo.queue().launch(css=CSS, theme=THEME, footer_links=[], max_file_size="30mb")
