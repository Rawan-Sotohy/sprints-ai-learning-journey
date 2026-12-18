"""TextBlob sentiment with documented thresholds."""
from __future__ import annotations
from textblob import TextBlob
NEG_T, POS_T = -0.1, 0.1


def analyze(text: str) -> dict:
    """polarity in [-1,1]. < -0.1 negative, > 0.1 positive, else neutral (ambiguous/neutral stays neutral)."""
    pol = float(TextBlob(text).sentiment.polarity)
    label = "negative" if pol < NEG_T else "positive" if pol > POS_T else "neutral"
    return {"polarity": round(pol, 4), "label": label}
