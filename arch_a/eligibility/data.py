"""Basic word tokenization and vocabulary construction for eligibility text."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# Preserve decimals and keep comparison signs, minus signs and units visible.
TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+|\S")
PAD, UNK, SEP = 0, 1, 2


def build_vocab(texts: Iterable[str], max_size: int = 20_000) -> dict[str, int]:
    """Assign frequent training tokens stable IDs, including three reserved IDs."""
    if max_size < 3:
        raise ValueError("The vocabulary needs space for PAD, UNK and SEP.")
    counts = Counter(m[0].casefold() for text in texts for m in TOKEN.finditer(text))
    words = sorted(counts, key=lambda word: (-counts[word], word))
    vocab = {"<pad>": PAD, "<unk>": UNK, "<sep>": SEP}
    vocab.update((word, i) for i, word in enumerate(words[:max_size - 3], start=3))
    return vocab
