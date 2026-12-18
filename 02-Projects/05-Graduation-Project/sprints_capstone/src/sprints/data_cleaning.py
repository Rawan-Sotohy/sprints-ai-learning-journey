"""Loading, repairing, validating and cleaning the raw learner CSV (raw file is never modified)."""
from __future__ import annotations
import csv, logging
from pathlib import Path
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
QUIZ_COLS = [f"week_{i}_quiz" for i in range(1, 6)]
EXPECTED = ["learner_id", "cohort_city", *QUIZ_COLS, "project_score", "forum_feedback_text", "dropped_out"]


def load_raw(path: str | Path) -> tuple[pd.DataFrame, list[dict]]:
    """Parse the CSV with the csv module so malformed rows can be repaired and reported.

    Rule: a row with exactly one surplus field is repaired by removing one *empty* field located
    right before the free-text column (all numeric fields in those rows are blank anyway, so the
    choice of which blank is surplus cannot change any value). Other malformed rows raise.
    """
    issues: list[dict] = []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == EXPECTED, f"Unexpected header: {header}"
        for lineno, r in enumerate(reader, start=2):
            if len(r) == len(header) + 1 and r[-3] == "" and r[-4] == "":
                del r[-3]
                issues.append({"line": lineno, "learner_id": r[0], "issue": "extra empty field removed"})
            elif len(r) != len(header):
                raise ValueError(f"line {lineno}: {len(r)} fields")
            rows.append(r)
    df = pd.DataFrame(rows, columns=header)
    return df, issues


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Type correction + validation. No statistics are fitted here (no leakage)."""
    out = df.copy()
    out = out.replace({"": np.nan})
    for c in [*QUIZ_COLS, "project_score"]:
        out[c] = pd.to_numeric(out[c], errors="raise")
    out["dropped_out"] = out["dropped_out"].map({"True": True, "False": False})
    assert out["dropped_out"].notna().all(), "dropped_out has unmapped values"
    out["dropped_out"] = out["dropped_out"].astype(int)
    out["forum_feedback_text"] = out["forum_feedback_text"].fillna("").str.strip()
    out = out.drop_duplicates(subset="learner_id").reset_index(drop=True)
    validate(out)
    return out


def validate(df: pd.DataFrame) -> None:
    assert df["learner_id"].is_unique
    for c in [*QUIZ_COLS, "project_score"]:
        s = df[c].dropna()
        assert ((s >= 0) & (s <= 100)).all(), f"{c} out of [0,100]"
    assert set(df["dropped_out"].unique()) <= {0, 1}


def load_clean(path: str | Path) -> pd.DataFrame:
    df, _ = load_raw(path)
    return clean(df)
