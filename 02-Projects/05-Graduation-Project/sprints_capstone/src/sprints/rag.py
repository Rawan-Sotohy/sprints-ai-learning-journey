"""Minimal RAG retriever: chunk -> TF-IDF (sklearn, word 1-2grams) -> cosine top-k. Extractive grounded answers only."""
from __future__ import annotations
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
ROOT = Path(__file__).resolve().parents[2]


def chunk(text: str, max_words: int = 80) -> list[str]:
    sents, out, cur = re.split(r"(?<=[.!?])\s+|\n+", text), [], []
    for s in sents:
        if not s.strip(): continue
        cur.append(s.strip())
        if sum(len(c.split()) for c in cur) >= max_words: out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return out


class Retriever:
    def __init__(self, kb_dir: Path = ROOT / "data/knowledge_base", min_score: float = 0.12):
        self.min_score = min_score; self.chunks, self.sources = [], []
        for f in sorted(Path(kb_dir).glob("*.txt")) + sorted(Path(kb_dir).glob("*.md")):
            for c in chunk(f.read_text(encoding="utf-8")): self.chunks.append(c); self.sources.append(f.name)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.M = self.vec.fit_transform(self.chunks)

    def search(self, query: str, k: int = 3) -> list[dict]:
        s = cosine_similarity(self.vec.transform([query]), self.M)[0]
        top = s.argsort()[::-1][:k]
        return [{"score": float(s[i]), "source": self.sources[i], "text": self.chunks[i]} for i in top]

    def answer(self, query: str) -> dict:
        hits = self.search(query)
        if not hits or hits[0]["score"] < self.min_score:
            return {"grounded": False, "answer": None, "hits": hits}
        best = hits[0]
        return {"grounded": True, "answer": f"From {best['source']}: {best['text']}", "hits": hits}
