"""Local inputs for the eligibility experiments."""

from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
COHORTX_DIR = DATASET_DIR / "cohortx"
PUBMED_EXTERNAL_DIR = DATASET_DIR / "pubmed_external"
