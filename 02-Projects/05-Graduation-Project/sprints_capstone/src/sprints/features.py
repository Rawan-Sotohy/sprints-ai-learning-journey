"""Feature engineering and leakage-safe preprocessing for the dropout classifier."""
from __future__ import annotations
import numpy as np, pandas as pd
from .data_cleaning import QUIZ_COLS

SENT_THRESH = 0.1  # TextBlob polarity thresholds shared with the agent


def polarity(text: str) -> float:
    from textblob import TextBlob
    return float(TextBlob(text).sentiment.polarity) if text else 0.0


def engineer(df: pd.DataFrame, max_week: int = 5) -> pd.DataFrame:
    """Row-wise (stateless) features: safe to compute before splitting because no cross-row statistic is used."""
    cols = QUIZ_COLS[:max_week]
    q = df[cols].to_numpy(float)
    miss = np.isnan(q)
    f = pd.DataFrame(index=df.index)
    for i, c in enumerate(cols):
        f[c] = q[:, i]
        f[f"{c}_missing"] = miss[:, i].astype(float)
    f["n_missing"] = miss.sum(1)
    # number of consecutive missing weeks at the end of the observed window
    trail = []
    for m in miss:
        k = 0
        for v in m[::-1]:
            if not v: break
            k += 1
        trail.append(k)
    f["trailing_missing"] = trail
    f["mean_score"] = np.nanmean(q, axis=1)
    f["min_score"] = np.nanmin(q, axis=1)
    f["last_score"] = [r[~m][-1] for r, m in zip(q, miss)]
    f["first_score"] = [r[~m][0] for r, m in zip(q, miss)]
    f["delta_last_first"] = f["last_score"] - f["first_score"]
    f["forum_polarity"] = df["forum_feedback_text"].map(polarity)
    return f


class Preprocessor:
    """Median-impute (quiz columns) + standardise. fit() on TRAIN rows only."""
    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.cols = list(X.columns)
        self.median = X.median()
        Xi = X.fillna(self.median)
        self.mu, self.sd = Xi.mean(), Xi.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return ((X[self.cols].fillna(self.median) - self.mu) / self.sd).to_numpy(np.float32)

    def state(self) -> dict:
        return {"cols": self.cols, "median": self.median.to_dict(), "mu": self.mu.to_dict(), "sd": self.sd.to_dict()}

    @classmethod
    def from_state(cls, s: dict) -> "Preprocessor":
        p = cls(); p.cols = s["cols"]
        p.median, p.mu, p.sd = (pd.Series(s[k]) for k in ("median", "mu", "sd"))
        return p
