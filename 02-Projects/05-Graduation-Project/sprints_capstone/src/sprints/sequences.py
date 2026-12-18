"""Build correctly ordered 5-week sequences for the LSTM. Row i of X always belongs to learner ids[i]."""
from __future__ import annotations
import numpy as np, pandas as pd
from .data_cleaning import QUIZ_COLS


def build_sequences(df: pd.DataFrame, fill: float | None = None):
    """Return X (N,5,2): [score/100 (missing->fill), observed mask]; y = project_score/100; ids.
    `fill` must come from TRAINING rows only; default 0.0 is a constant (no data-dependent statistic)."""
    fill = 0.0 if fill is None else fill
    q = df[QUIZ_COLS].to_numpy(float)
    mask = (~np.isnan(q)).astype(np.float32)
    x = np.stack([np.nan_to_num(q, nan=fill) / 100.0, mask], axis=-1).astype(np.float32)
    y = (df["project_score"].to_numpy(float) / 100.0)
    return x, y, df["learner_id"].tolist()
