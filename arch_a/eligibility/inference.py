"""Generate eligibility criteria for one uploaded article from a saved section run."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer
from transformers import AutoTokenizer, BartForConditionalGeneration

from arch_a.eligibility.data.dataset import Example
from arch_a.eligibility.data.retrieval import EligibilityRetriever
from arch_a.eligibility.models.sections import EncoderPrompts, generate_sections
from arch_a.eligibility.models.supervised import checkpoint_path, fit_source
from arch_a.eligibility.postprocess import clean_prediction
from shared.data import load_folds, load_passages
from shared.schema import Article, Passage, Sentence
from shared.segment import make_passages, split_sentences


def selected_run(folder: Path) -> Path:
    """Accept a run directly or one run subdirectory. Never guess between experiments."""
    if (folder / "settings.json").is_file():
        return folder
    runs = [file.parent for file in folder.glob("*/settings.json")]
    if not runs:
        raise FileNotFoundError(f"Place one complete BART or BioBART run in {folder}.")
    if len(runs) > 1:
        raise ValueError(f"Found several runs in {folder}. Keep only the selected run here.")
    return runs[0]


def _retrieve(
    article: Article, sentences: list[Sentence], passages: list[Passage],
    tokenizer: Tokenizer, settings: dict, device: str,
) -> tuple[str, list[Passage]]:
    """Rank only the upload. Fit heading-aware lexical statistics on the original training folds."""
    data = settings.get("data", settings)
    key = article.pmcid
    retriever = EligibilityRetriever(
        {key: article}, {key: passages}, {key: sentences}, load_folds(), tokenizer,
        fit_passages=load_passages(), fold=settings["fold"], device=device,
        structure_weight=data["structure_weight"], max_tokens=settings["max_source"],
        prefix=settings["input_prefix"],
    )
    # Uploaded papers must not populate the shared training embedding cache.
    with TemporaryDirectory() as cache:
        retriever.dense.cache_dir = Path(cache)
        ranking = retriever.rank_passages(key)
        source = retriever.pack_passages(key, ranking, data["top_k"])
    return source, [passages[i] for i in ranking[:data["top_k"]]]


def extract(
    article: Article, folder: Path, device: str, *,
    sentences: list[Sentence] | None = None, passages: list[Passage] | None = None,
) -> tuple[str, list[int], str]:
    """Return formatted criteria, complete retrieved passage IDs and the model name."""
    run = selected_run(folder)
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    path = checkpoint_path(run)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if not {"<INC>", "<EXC>"}.issubset(tokenizer.get_vocab()):
        raise ValueError("Use a section-generation run with <INC> and <EXC> markers.")
    packing_name = settings.get("packing_tokenizer", settings["checkpoint"])
    if packing_name == settings["checkpoint"]:
        packing = tokenizer.backend_tokenizer
    else:
        packing = AutoTokenizer.from_pretrained(
            packing_name, revision=settings["packing_revision"]
        ).backend_tokenizer
    packing.no_truncation()
    if sentences is None:
        sentences = split_sentences(article)
    if passages is None:
        passages = make_passages(article, sentences)
    source, candidates = _retrieve(article, sentences, passages, packing, settings, device)
    prompts = None
    if settings.get("encoder_prompts"):
        prompts = EncoderPrompts(settings["input_prefix"], tuple(settings["encoder_prompts"]),
                                 settings["max_source"])
        if packing_name != settings["checkpoint"]:
            example = Example(article.pmcid, "Upload", source, "")
            source = fit_source(example, tokenizer, prompts).source

    # A ranked passage can be skipped for length or clipped during BioBART re-tokenization.
    ids = [
        p.pid for p in candidates
        if p.sentence_ids and "\n".join(sentences[i].text for i in p.sentence_ids) in source
    ]
    if not ids:
        raise ValueError("No complete article passage fit the eligibility input.")
    model = BartForConditionalGeneration.from_pretrained(path, local_files_only=True).to(device).eval()
    text = generate_sections(model, tokenizer, {article.pmcid: source}, 1,
                             settings.get("generation", settings.get("decoding", {})), prompts)
    return clean_prediction(text[article.pmcid]), ids, settings["checkpoint"]
