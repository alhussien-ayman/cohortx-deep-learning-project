"""Build a portable fold 0 BART and RAFT bundle with the E12 defaults."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ELIGIBILITY = Path("arch_a/eligibility")
NOTEBOOK = ELIGIBILITY / "models/bart.ipynb"
RAFT_NOTEBOOK = ELIGIBILITY / "raft/raft.ipynb"
FILES = (
    Path("requirements.txt"),
    Path("shared/__init__.py"),
    Path("shared/data.py"),
    Path("shared/schema.py"),
    Path("data/original/Task_1.xlsx"),
    Path("data/original/folds.json"),
    ELIGIBILITY / "requirements.txt",
    ELIGIBILITY / "__init__.py",
    ELIGIBILITY / "data/__init__.py",
    ELIGIBILITY / "data/arm_c.py",
    ELIGIBILITY / "data/dataset.py",
    ELIGIBILITY / "data/inputs.py",
    ELIGIBILITY / "data/exclusions_fold0_v1.jsonl",
    ELIGIBILITY / "data/files/cohortx/retrieved_inputs_fold0.jsonl",
    ELIGIBILITY / "data/files/arm_c/Task_1.xlsx",
    ELIGIBILITY / "data/files/arm_c/retrieved_inputs_fold0.jsonl",
    ELIGIBILITY / "models/__init__.py",
    ELIGIBILITY / "models/metric.py",
    ELIGIBILITY / "models/training.py",
    NOTEBOOK,
    ELIGIBILITY / "raft/__init__.py",
    ELIGIBILITY / "raft/candidates.py",
    ELIGIBILITY / "raft/training.py",
    RAFT_NOTEBOOK,
)


def package_bart(output: Path, root: Path = ROOT) -> Path:
    """Archive only runtime files and leave the previous bundle intact on failure."""
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "bart_fold0.zip"
    with TemporaryDirectory(dir=output) as directory:
        staged = Path(directory) / destination.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as bundle:
            for relative in FILES:
                path = root / relative
                if relative.suffix == ".ipynb":
                    notebook = json.loads(path.read_text(encoding="utf-8"))
                    for cell in notebook["cells"]:
                        if cell["cell_type"] == "code":
                            cell.update(outputs=[], execution_count=None)
                    bundle.writestr(relative.as_posix(), json.dumps(notebook, indent=1, ensure_ascii=False))
                else:
                    bundle.write(path, relative)
        return staged.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ELIGIBILITY / "exports")
    print(package_bart(parser.parse_args().output))
