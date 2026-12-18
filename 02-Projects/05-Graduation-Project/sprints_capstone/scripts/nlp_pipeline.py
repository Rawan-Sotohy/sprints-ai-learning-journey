"""NLP utilities: spaCy NER (curriculum modules + dates), Word2Vec / FastText training. Run: python scripts/nlp_pipeline.py"""
from __future__ import annotations
import re, sys, json
from pathlib import Path
import spacy
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))

# Module vocabulary: the 4 sprint names come from the kickoff deck; the tool/topic terms are those that
# actually appear in the learners' forum posts in the CSV. This is NOT an official Sprints catalogue.
MODULE_TERMS = {
    "Practical Data Analytics": ["practical data analytics", "sprint 1"],
    "Intro to Machine Learning": ["intro to machine learning", "supervised learning", "traditional ml", "gradient descent"],
    "Deep Learning": ["deep learning", "pytorch", "lstm", "forget gate", "tensors"],
    "NLP & Generative AI": ["nlp", "generative ai", "word2vec", "gensim", "textblob", "spacy", "rag", "n8n"],
    "SQL": ["sql advanced", "sql"],
    "pandas": ["pandas"], "Matplotlib": ["matplotlib"], "Jupyter": ["jupyter"], "NLTK": ["nltk"],
}
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
DATE_PATTERNS = [rf"\b{MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?\b", r"\b(?:last|next|this) (?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b",
                 r"\bthe \d{1,2}(?:st|nd|rd|th)\b", r"\bweek \d\b"]


def build_nlp() -> spacy.language.Language:
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    pats = [{"label": "MODULE", "pattern": [{"LOWER": w} for w in t.split()], "id": mod}
            for mod, terms in MODULE_TERMS.items() for t in terms]
    pats += [{"label": "DATE", "pattern": [{"TEXT": {"REGEX": p}}]} for p in []]
    ruler.add_patterns(pats)
    return nlp


def extract_entities(nlp, text: str) -> dict:
    """Return {'modules': [...canonical...], 'dates': [...]}. Dates = spaCy DATE ents + regex patterns above."""
    doc = nlp(text)
    mods = sorted({(e.ent_id_ or e.text) for e in doc.ents if e.label_ == "MODULE"})
    dates = {m.group(0) for p in DATE_PATTERNS[:3] for m in re.finditer(p, text)}
    dates |= {e.text for e in doc.ents if e.label_ == "DATE" and not re.fullmatch(r"week \d|\d+", e.text.lower())}
    return {"modules": mods, "dates": sorted(dates)}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9&+']+", text.lower())


def train_embeddings(sentences: list[list[str]], dim=50, window=3, epochs=200, seed=42):
    from gensim.models import Word2Vec, FastText
    kw = dict(vector_size=dim, window=window, min_count=1, epochs=epochs, seed=seed, workers=1)
    w2v = Word2Vec(sentences, sg=1, **kw)          # skip-gram: better for tiny corpora/rare words
    ft = FastText(sentences, sg=1, min_n=3, max_n=5, bucket=20000, **kw)
    return w2v, ft
