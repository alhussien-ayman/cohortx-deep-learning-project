
import random
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.data import load_passages, load_labels
from arch_b.section_retrieval import rank_passages


def main():

    passages_by_article = load_passages()
    labels = load_labels("Train")

    available_ids = [
        str(pid)
        for pid in labels["pmcids"].tolist()
        if str(pid) in passages_by_article
    ]

    # Choose a reproducible sample
    rng = random.Random(42)
    sample_ids = rng.sample(
        available_ids,
        min(5, len(available_ids))
    )

    for pmcid in sample_ids:

        passages = passages_by_article[pmcid]

        print("\n" + "=" * 75)
        print(f"ARTICLE: PMC{pmcid}")
        print(f"TOTAL PASSAGES: {len(passages)}")
        print("=" * 75)

        # Inspect the article's section structure
        heading_counts = Counter(
            " > ".join(p.heading_path)
            for p in passages
        )

        print("\nARTICLE SECTION STRUCTURE:")

        for heading, count in heading_counts.most_common(15):
            print(f"{count:4d} | {heading}")

        # Apply our current baseline
        selected = rank_passages(
            passages,
            top_k=20
        )

        print("\nSELECTED PASSAGES:")

        selected_headings = Counter(
            " > ".join(p.heading_path)
            for p, score, reason in selected
        )

        for heading, count in selected_headings.items():
            print(f"{count:4d} | {heading}")

        print(f"\nSelected: {len(selected)} / {len(passages)}")


if __name__ == "__main__":
    main()
