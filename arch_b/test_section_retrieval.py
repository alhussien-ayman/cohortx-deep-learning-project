
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.data import load_passages
from arch_b.section_retrieval import rank_passages


def main():

    # Load all prepared passages
    passages_by_article = load_passages()

    # Use the article we inspected earlier
    pmcid = "12279614"

    if pmcid not in passages_by_article:
        raise ValueError(f"Article {pmcid} not found.")

    passages = passages_by_article[pmcid]

    print(f"Article: PMC{pmcid}")
    print(f"Original passages: {len(passages)}")

    # Select the 20 highest-priority passages
    selected = rank_passages(
        passages,
        top_k=20
    )

    print(f"Selected passages: {len(selected)}")

    print("\n" + "=" * 70)
    print("RANKED PASSAGES")
    print("=" * 70)

    for rank, (p, score, reason) in enumerate(selected, start=1):

        heading = " > ".join(p.heading_path)

        print(f"\nRank: {rank}")
        print(f"Passage ID: {p.pid}")
        print(f"Score: {score}")
        print(f"Reason: {reason}")
        print(f"Heading: {heading}")
        print(f"Section type: {p.section_type}")
        print(f"Text: {p.text[:400]}")

        print("-" * 70)


if __name__ == "__main__":
    main()
