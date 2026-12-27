"""Shared-encoder BART with independent inclusion and exclusion decoding."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers.modeling_outputs import BaseModelOutput

from arch_a.eligibility.data.dataset import Dataset, Example
from arch_a.eligibility.models.evaluation import criterion_lines, evaluate_systems
from arch_a.eligibility.models.metric import EligibilityScorer
from arch_a.eligibility.models.training import FineTuning


MARKERS = ("<INC>", "<EXC>")
# Match line headings, including named subgroups. A mention in running prose is not a heading.
_HEADING = re.compile(
    r"^[ \t]*(?:[*•-][ \t]*)?(?!\d+[.)][ \t]+\w+[ \t]+\w+[ \t]+\w+[ \t]+)"
    r"(?:[\w.:()/+-]+[ \t]+){0,4}?"
    r"(inclusion|exclusion)[ \t]+criter(?:ia|ion)\b[ \t]*"
    r"(?:[:\-][ \t]*|(?=$|\(|for\b|(?:intervention|control) arm\b|all of the\b|the patient is ineligible\b))",
    re.I | re.M,
)
_BULLET = re.compile(r"^(?:\\?[*•-]|\d{1,3}\\?[.)])\s+")
_NUMBER = re.compile(r"(?<!\w)\d+(?:\.\d+)?(?!\w)")


def section_targets(reference: str) -> tuple[str, str]:
    """Group reference lines by heading, retaining line boundaries without list numbering."""
    text = reference.replace("\ufeff", "").replace("\r", "")
    # A few registry entries join the last bullet directly to the next heading.
    text = re.sub(r"(?im)^([*•-] .+?) +(exclusion criteria:)[ \t]*$", r"\1\n\2", text)
    headers = list(_HEADING.finditer(text))
    sections = [[], []]
    if not headers:
        sections[0].append(text)
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        side = int(header[1].lower() == "exclusion")
        sections[side].append(text[header.end():end])

    def clean(blocks):
        lines = [_BULLET.sub("", line.strip()).strip() for block in blocks for line in block.splitlines()]
        return "\n".join(line for line in lines if line and line not in ("*", "-", "•"))

    return clean(sections[0]), clean(sections[1])


def register_markers(tokenizer, model) -> None:
    """Add decoder controls once, initializing them from the pretrained heading embeddings."""
    if any(token in tokenizer.get_vocab() for token in MARKERS):
        raise ValueError("Initialize section training from the original BART tokenizer.")
    words = [tokenizer.encode(s, add_special_tokens=False) for s in ("Inclusion", "Exclusion")]
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
    model.resize_token_embeddings(len(tokenizer))
    with torch.no_grad():
        weights = model.get_input_embeddings().weight
        for marker, ids in zip(MARKERS, words, strict=True):
            weights[tokenizer.convert_tokens_to_ids(marker)].copy_(weights[ids].mean(dim=0))


def _marker_ids(tokenizer) -> list[int]:
    ids = tokenizer.convert_tokens_to_ids(list(MARKERS))
    if len(set(ids)) != 2 or any(i not in tokenizer.all_special_ids or i == tokenizer.unk_token_id for i in ids):
        raise ValueError("Load the tokenizer saved with a section BART checkpoint.")
    return ids


@dataclass(frozen=True)
class EncoderPrompts:
    """Replace only the retrieval instruction, using the same transformation at inference."""

    prefix: str
    prompts: tuple[str, str]
    max_source: int

    def encode(self, tokenizer, source: str) -> list[list[int]]:
        """Keep the full retrieved text and reject changes that exceed the input budget."""
        if not self.prefix or not source.startswith(self.prefix):
            raise ValueError("The retrieved source does not start with the configured instruction.")
        if len(self.prompts) != 2 or len(set(self.prompts)) != 2:
            raise ValueError("Specify two distinct encoder instructions.")
        article = source[len(self.prefix):]
        ids = tokenizer([prompt + article for prompt in self.prompts], truncation=False, verbose=False)["input_ids"]
        if ids[0] == ids[1] or max(map(len, ids)) > self.max_source:
            raise ValueError("Use distinct prompts that fit the encoder without truncation.")
        return ids


def _exchange(tensor: torch.Tensor) -> torch.Tensor:
    """Swap adjacent inclusion and exclusion rows without crossing article boundaries."""
    return tensor.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


@dataclass(frozen=True)
class SectionTraining(FineTuning):
    """Give each article equal weight and balance its available sections."""

    inclusion_weight: float = 0.5
    number_weight: float = 2.0
    label_smoothing: float = 0.05
    unlikelihood_weight: float = 0.1
    repeat_tokens: int = 32
    ranking_weight: float = 0.5
    ranking_margin: float = 0.1

    def __post_init__(self):
        if not 0 < self.inclusion_weight < 1 or self.number_weight <= 0:
            raise ValueError("Choose an inclusion weight in (0, 1) and positive number weight.")
        if not 0 <= self.label_smoothing < 1 or self.unlikelihood_weight < 0 or self.repeat_tokens < 1:
            raise ValueError("Invalid label smoothing or repetition settings.")
        if self.ranking_weight < 0 or self.ranking_margin < 0:
            raise ValueError("Ranking weight and margin must be nonnegative.")

    def _weight(self, batch: dict) -> int:
        return batch["input_ids"].size(0) // 2

    def _loss(self, model, inputs: dict) -> torch.Tensor:
        mask = inputs["attention_mask"]
        hidden = model.get_encoder()(input_ids=inputs["input_ids"], attention_mask=mask,
                                     return_dict=True).last_hidden_state
        decoder = inputs["decoder_input_ids"]
        logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden), attention_mask=mask,
                       decoder_input_ids=decoder, use_cache=False, return_dict=True).logits
        wrong = None
        if self.ranking_weight and inputs["rank_pair"].any():
            # Score the same teacher-forced text with BOTH prompts reversed. Its history stays fixed.
            swapped = decoder.clone()
            swapped[:, 2] = _exchange(decoder[:, 2])
            wrong = model(encoder_outputs=BaseModelOutput(last_hidden_state=_exchange(hidden)),
                          attention_mask=_exchange(mask), decoder_input_ids=swapped,
                          use_cache=False, return_dict=True).logits
        return self.objective(logits, inputs["labels"], inputs["weights"], inputs["negative"],
                              wrong, inputs["rank_pair"])

    def objective(self, logits, labels, weights, negative, wrong=None, rank_pair=None) -> torch.Tensor:
        """Balance gold sections, penalize synthetic repeats and rank matched prompts above swapped ones."""
        log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
        gold = -log_probs.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        ce = (1 - self.label_smoothing) * gold - self.label_smoothing * log_probs.mean(-1)
        totals = weights.sum(dim=1)
        loss = (ce * weights).sum(dim=1) / totals.clamp_min(1e-8)
        if self.unlikelihood_weight:
            # Only the added suffix has negative targets. No gold token is penalized.
            mask = negative.ne(-100)
            log_p = log_probs.gather(-1, negative.clamp_min(0).unsqueeze(-1)).squeeze(-1)[mask]
            penalty = -torch.log((-torch.expm1(log_p)).clamp_min(1e-7))
            ul = weights.new_zeros(labels.shape).masked_scatter(mask, penalty)
            loss = loss + self.unlikelihood_weight * ul.sum(1) / mask.sum(1).clamp_min(1)
        balance = weights.new_tensor([self.inclusion_weight, 1 - self.inclusion_weight])
        active = totals.view(-1, 2).gt(0) * balance
        per_paper = (loss.view(-1, 2) * active).sum(1) / active.sum(1).clamp_min(1e-8)
        if wrong is not None and self.ranking_weight:
            # Raw mean log likelihood excludes prompts, padding and the synthetic repetition suffix.
            unmatched = F.cross_entropy(wrong.flatten(0, 1).float(), labels.flatten(),
                                        reduction="none", ignore_index=-100).view_as(labels)
            valid = labels.ne(-100)
            gap = ((unmatched - gold) * valid).sum(1) / valid.sum(1).clamp_min(1)
            penalty = F.relu(self.ranking_margin - gap).view(-1, 2).mean(1)
            per_paper = per_paper + self.ranking_weight * penalty * rank_pair
        return per_paper.mean()


class SectionBatches:
    """Pair both encoder instructions and decoder targets for each article."""

    def __init__(self, tokenizer, decoder_start: int, max_target: int, settings: SectionTraining,
                 prompts: EncoderPrompts):
        self.tokenizer = tokenizer
        self.markers = _marker_ids(tokenizer)
        self.newline, = tokenizer.encode("\n", add_special_tokens=False)
        self.start = decoder_start
        self.limit = max_target
        self.settings = settings
        self.prompts = prompts

    def _target(self, text: str, marker: int, source_numbers: set[str]) -> dict:
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        if len(ids) + 3 > self.limit:
            raise ValueError("Section exceeds decoder capacity. Check the target before training.")
        # Offset spans ensure that a split decimal receives one consistent weight across subwords.
        digits = {i for m in _NUMBER.finditer(text) if m.group() in source_numbers
                  for i in range(m.start(), m.end())}
        weights = [self.settings.number_weight if any(i in digits for i in range(a, b)) else 1.0
                   for a, b in encoded["offset_mapping"]]
        decoder = [self.start, self.tokenizer.bos_token_id, marker, *ids]
        labels = [-100, -100, *ids, self.tokenizer.eos_token_id]
        weights = [0.0, 0.0, *weights, float(bool(text))]
        negative = [-100] * len(labels)
        if self.settings.unlikelihood_weight and text:
            # Force a newline after the correct final line, then discourage copying that line again.
            # The causal mask keeps this artificial suffix invisible to every positive prediction.
            last = text.splitlines()[-1]
            repeat = self.tokenizer.encode(last, add_special_tokens=False)
            repeat = repeat[:min(self.settings.repeat_tokens, self.limit - len(decoder))]
            if repeat:
                decoder.extend([self.newline, *repeat[:-1]])
                labels.extend([-100] * len(repeat))
                weights.extend([0.0] * len(repeat))
                negative.extend(repeat)
        return dict(decoder_input_ids=decoder, labels=labels, weights=weights, negative=negative)

    def prepare(self, dataset: Dataset) -> Dataset:
        """Keep validation-loss membership fixed even when a long label could fit after splitting."""
        def pairs(examples, original):
            prepared = {}
            for e in examples:
                if e.pmcid not in original:
                    continue
                sections = section_targets(e.reference)
                if not any(sections):
                    raise ValueError(f"No usable section for PMC{e.pmcid}")
                numbers = set(_NUMBER.findall(e.source))
                targets = [self._target(text, marker, numbers)
                           for text, marker in zip(sections, self.markers, strict=True)]
                inc, exc = (set(criterion_lines(text)) for text in sections)
                prepared[e.pmcid] = dict(input_ids=self.prompts.encode(self.tokenizer, e.source),
                                         targets=targets, rank_pair=bool(inc and exc and inc.isdisjoint(exc)))
            return prepared

        return replace(dataset, train_pairs=pairs(dataset.train, dataset.train_pairs),
                       val_pairs=pairs(dataset.validation, dataset.val_pairs))

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        pad = self.tokenizer.pad_token_id
        ids = pad_sequence([torch.tensor(s) for r in rows for s in r["input_ids"]],
                           batch_first=True, padding_value=pad)
        batch = dict(input_ids=ids, attention_mask=ids.ne(pad).long(),
                     rank_pair=torch.tensor([r["rank_pair"] for r in rows]))
        for key, fill in (("decoder_input_ids", pad), ("labels", -100), ("weights", 0.), ("negative", -100)):
            values = [torch.tensor(target[key]) for row in rows for target in row["targets"]]
            batch[key] = pad_sequence(values, batch_first=True, padding_value=fill)
        return batch


@torch.inference_mode()
def generate_sections(model, tokenizer, sources: dict[str, str], batch_size: int, decoding: dict,
                      encoder_prompts: EncoderPrompts | None = None) -> dict[str, str]:
    """Match the training prompts, retaining shared encoding for older section checkpoints."""
    if decoding.get("do_sample") or decoding.get("num_return_sequences", 1) != 1:
        raise ValueError("Section evaluation requires one deterministic output per prompt.")
    markers = _marker_ids(tokenizer)
    model.eval()
    predictions = {}
    ids = list(sources)
    prompts = [[model.config.decoder_start_token_id, tokenizer.bos_token_id, m] for m in markers]
    for start in range(0, len(ids), batch_size):
        group = ids[start:start + batch_size]
        if encoder_prompts is None:
            inputs = tokenizer([sources[i] for i in group], padding=True, truncation=False, return_tensors="pt")
            inputs = inputs.to(model.device)
            hidden = model.get_encoder()(**inputs, return_dict=True).last_hidden_state.repeat_interleave(2, dim=0)
            mask = inputs.attention_mask.repeat_interleave(2, dim=0)
        else:
            rows = [torch.tensor(row) for i in group for row in encoder_prompts.encode(tokenizer, sources[i])]
            ids_batch = pad_sequence(rows, batch_first=True, padding_value=tokenizer.pad_token_id).to(model.device)
            mask = ids_batch.ne(tokenizer.pad_token_id).long()
            hidden = model.get_encoder()(input_ids=ids_batch, attention_mask=mask, return_dict=True).last_hidden_state
        outputs = model.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=hidden), attention_mask=mask,
            decoder_input_ids=torch.tensor(prompts * len(group), device=model.device),
            suppress_tokens=markers, **decoding,
        )
        texts = tokenizer.batch_decode(outputs[:, 3:], skip_special_tokens=True)
        for i, pmcid in enumerate(group):
            blocks = []
            for heading, content in zip(("Inclusion", "Exclusion"), texts[2*i:2*i+2], strict=True):
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                body = "\n".join("* " + line for line in lines)
                blocks.append(f"{heading} Criteria:\n\n{body}".strip())
            predictions[pmcid] = "\n\n".join(blocks)
    return predictions


class SectionEvaluation:
    """Use generated validation predictions for checkpoint selection in each stage."""

    def __init__(self, tokenizer, validation: list[Example], batch_size: int, decoding: dict,
                 fm3s_weight: float, repetition_penalty: float, overlap_penalty: float = 0.0,
                 encoder_prompts: EncoderPrompts | None = None):
        if not 0 <= fm3s_weight <= 1 or min(repetition_penalty, overlap_penalty) < 0 or batch_size < 1:
            raise ValueError("Check checkpoint scoring weights and generation batch size.")
        self.sources = {e.pmcid: e.source for e in validation}
        self.references = {e.pmcid: e.reference for e in validation}
        if len(self.sources) != len(validation) or not self.sources:
            raise ValueError("Validation requires unique, nonempty paper IDs.")
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.decoding = decoding
        self.fm3s_weight = fm3s_weight
        self.repetition_penalty = repetition_penalty
        self.overlap_penalty = overlap_penalty
        self.encoder_prompts = encoder_prompts
        self.scorer = EligibilityScorer()

    def predict(self, model) -> pd.DataFrame:
        """Return the standard per-paper prediction table with the original references."""
        predictions = generate_sections(model, self.tokenizer, self.sources, self.batch_size, self.decoding,
                                        self.encoder_prompts)
        results = pd.DataFrame({"prediction": predictions, "reference": self.references})
        results.index.name = "pmcid"
        results["fm3s"] = [self.scorer.score(r.prediction, r.reference) for r in results.itertuples()]
        return results

    def __call__(self, model) -> dict[str, float]:
        # Defer the additional biomedical encoder until the final checkpoint.
        _, summary = evaluate_systems(self.predict(model), {"BART": ""}, device=str(model.device),
                                      model=None, layer=0, batch_size=self.batch_size)
        metrics = summary["BART"].to_dict()
        rouge = (metrics["incl_rougeL"] + metrics["excl_rougeL"]) / 2
        repeat = (metrics["incl_repeat4"] + metrics["excl_repeat4"]) / 2
        metrics["selection"] = (self.fm3s_weight * metrics["fm3s"] + (1 - self.fm3s_weight) * rouge
                                - self.repetition_penalty * repeat - self.overlap_penalty * metrics["cross_jaccard"])
        return metrics
