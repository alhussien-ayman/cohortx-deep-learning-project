
from pathlib import Path
import sys
from collections import Counter

# Make project modules accessible
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.data import load_passages, load_labels


def main():

    # 1. Load prepared passages
    print("Loading passages...")

    passages_by_article = load_passages()
    train_labels = load_labels("Train")

    total_passages = sum(
        len(passages)
        for passages in passages_by_article.values()
    )

    print(f"\nTotal articles: {len(passages_by_article)}")
    print(f"Total passages: {total_passages}")

    # 2. Find the most common section headings
    heading_counts = Counter()
    section_type_counts = Counter()

    for passages in passages_by_article.values():
        for p in passages:
            heading_path = " > ".join(p.heading_path)

            heading_counts[heading_path] += 1
            section_type_counts[p.section_type] += 1

    print("\n" + "=" * 60)
    print("MOST COMMON HEADING PATHS")
    print("=" * 60)

    for heading, count in heading_counts.most_common(25):
        print(f"{count:5d} | {heading}")

    print("\n" + "=" * 60)
    print("PASSAGES BY SECTION TYPE")
    print("=" * 60)

    for section_type, count in section_type_counts.most_common():
        print(f"{section_type:20s} | {count}")

    # 3. Select one training article
    training_ids = train_labels["pmcids"].astype(str).tolist()

    pmcid = next(
        (pid for pid in training_ids if pid in passages_by_article),
        None
    )

    if pmcid is None:
        raise RuntimeError("No training article found in passages.")

    passages = passages_by_article[pmcid]

    print("\n" + "=" * 60)
    print(f"INSPECTING ARTICLE: PMC{pmcid}")
    print("=" * 60)

    print(f"Number of passages: {len(passages)}")

    # 4. Group passages by their original heading
    grouped = {}

    for p in passages:
        heading_path = tuple(p.heading_path)
        grouped.setdefault(heading_path, []).append(p)

    print(f"\nNumber of distinct heading paths: {len(grouped)}")

    for heading_path, group in grouped.items():

        heading = " > ".join(heading_path)

        print("\n" + "-" * 60)
        print(f"HEADING: {heading}")
        print(f"SECTION TYPE: {group[0].section_type}")
        print(f"NUMBER OF PASSAGES: {len(group)}")

        # Display one representative passage
        p = group[0]

        print(f"PASSAGE ID: {p.pid}")
        print(f"TEXT: {p.text[:500]}")

    print("\nInspection complete!")


if __name__ == "__main__":
    main()
