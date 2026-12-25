"""Download the CohortX Task 1 competition data from Kaggle into data/original/.

Before running:
  1. Accept the competition rules on
     https://www.kaggle.com/competitions/cohort-x-task-1/rules
  2. Put your Kaggle API token in ~/.kaggle/kaggle.json
     (Kaggle -> Settings -> API -> Create New Token).

Usage (from the repo root):
    python scripts/download_data.py

Result:
    data/original/Task_1.xlsx
    data/original/PMC_NXML_Archives/PMC*.nxml
"""
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "cohort-x-task-1"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "original"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (DATA_DIR / "Task_1.xlsx").exists() and (DATA_DIR / "PMC_NXML_Archives").exists():
        print(f"Data already present in {DATA_DIR}, nothing to do.")
        return

    print(f"Downloading '{COMPETITION}' into {DATA_DIR} ...")
    result = subprocess.run(
        [sys.executable, "-m", "kaggle", "competitions", "download",
         "-c", COMPETITION, "-p", str(DATA_DIR)],
        capture_output=True, text=True,
    )
    print(result.stdout, end="")
    if result.returncode != 0:
        msg = result.stdout + result.stderr
        if "403" in msg or "access" in msg.lower() or "rules" in msg.lower():
            sys.exit("\nKaggle refused the download (403). Open "
                     f"https://www.kaggle.com/competitions/{COMPETITION}/rules\n"
                     "while logged in with the account of your kaggle.json, click "
                     "'I Understand and Accept', then run this script again.")
        sys.exit(f"\nKaggle download failed:\n{msg}")

    for zip_path in DATA_DIR.glob("*.zip"):
        print(f"Unzipping {zip_path.name} ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(DATA_DIR)
        zip_path.unlink()

    n_files = len(list((DATA_DIR / "PMC_NXML_Archives").glob("*.nxml")))
    print(f"Done: Task_1.xlsx + {n_files} .nxml files in {DATA_DIR}")


if __name__ == "__main__":
    main()
