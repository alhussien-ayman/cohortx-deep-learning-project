"""Match the PubMed External workbook to retrieved papers for BART training."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from arch_a.eligibility.data.inputs import RetrievedInput


class PubMedExternal:
    """Apply the same trial and publication filters to PubMed External inputs."""

    def __init__(self, directory: Path) -> None:
        sheets = pd.read_excel(directory / "Task_1.xlsx", sheet_name=["Train", "Metadata"],
                               dtype={"pmcids": str}, keep_default_na=False)
        self.targets = sheets["Train"].set_index("pmcids").eligibility_criteria
        self.meta = sheets["Metadata"].set_index("pmcids")
        self.ids = set(self.meta.index)
        if (not self.targets.index.is_unique or not self.meta.index.is_unique
                or set(self.targets.index) != self.ids or not self.meta.nct_id.is_unique
                or "" in self.ids or self.meta.nct_id.eq("").any()):
            raise ValueError("Check PubMed External paper and trial IDs in Train and Metadata.")

    def candidates(
        self,
        sources: dict[str, RetrievedInput],
        *,
        excluded: set[str],
    ) -> Iterator[tuple[str, RetrievedInput, str]]:
        """Screen in workbook order before checking target completeness and length."""
        if set(sources) != self.ids:
            raise ValueError("PubMed External sources must match the workbook PMCIDs.")
        meta = self.meta
        flags = ["multiple_reports", "secondary_analysis", "mentions_known_trial"]
        keep = meta[flags].eq(False).all(axis=1) & meta.nct_in_text.eq(True)
        keep &= meta.review_status.str.strip().str.lower().isin(["pending", "approved"])

        for pmcid, trial in meta.loc[keep, "nct_id"].items():
            source = sources[pmcid]
            if pmcid in excluded or tuple(source.nct_ids) != (trial,):
                continue
            if source.overlaps_cohortx:
                continue
            yield pmcid, source, self.targets.at[pmcid]
