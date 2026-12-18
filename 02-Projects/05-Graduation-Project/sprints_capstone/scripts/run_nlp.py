"""Run NER evaluation + Word2Vec/FastText training. Outputs: models/word2vec.model, models/fasttext.model, data/processed_embeddings.bin, outputs/nlp_results.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from sprints.data_cleaning import load_clean
from nlp_pipeline import build_nlp, extract_entities, tokenize, train_embeddings

# Hand-annotated by the author from reading the 25 forum posts (date mentions only; 'Week N' is not counted as a date).
GOLD_DATES = {"LRN-1001": ["Oct 12"], "LRN-1004": ["Nov 5"], "LRN-1006": ["last Tuesday"], "LRN-1011": ["the 14th"], "LRN-1017": ["Nov 22nd"]}

if __name__ == "__main__":
    df = load_clean(ROOT / "data/sprints_learner_data.csv"); nlp = build_nlp()
    tp = fp = fn = 0; rows = []
    for r in df.itertuples():
        pred = set(extract_entities(nlp, r.forum_feedback_text)["dates"]); gold = set(GOLD_DATES.get(r.learner_id, []))
        tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        if pred != gold: rows.append((r.learner_id, sorted(pred), sorted(gold)))
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    ner = {"date_precision": P, "date_recall": R, "date_f1": 2 * P * R / max(P + R, 1e-9), "tp": tp, "fp": fp, "fn": fn, "mismatches": rows}
    # corpus = kickoff-deck text + learner forum posts (NO curriculum text was supplied -> see README limitations)
    kb = [p.read_text() for p in sorted((ROOT / "data/knowledge_base").glob("*.txt"))]
    import re
    sents = [tokenize(s) for t in kb + df.forum_feedback_text.tolist() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(tokenize(s)) > 2]
    w2v, ft = train_embeddings(sents)
    w2v.save(str(ROOT / "models/word2vec.model")); ft.save(str(ROOT / "models/fasttext.model"))
    w2v.wv.save_word2vec_format(str(ROOT / "data/processed_embeddings.bin"), binary=True)
    oov = "pytorches"; q = "pytorch"
    emb = {"n_sentences": len(sents), "vocab": len(w2v.wv), "dim": 50, "window": 3, "algo": "skip-gram", "epochs": 200, "min_count": 1,
           "similar_w2v_pytorch": w2v.wv.most_similar("pytorch", topn=5), "similar_ft_pytorch": ft.wv.most_similar("pytorch", topn=5),
           "oov_word": oov, "oov_in_w2v": oov in w2v.wv.key_to_index, "oov_in_ft_vocab": oov in ft.wv.key_to_index,
           "ft_oov_similar": ft.wv.most_similar(oov, topn=3), "ft_oov_to_pytorch_cos": float(ft.wv.similarity(oov, q))}
    try: w2v.wv[oov]; emb["w2v_oov_vector"] = True
    except KeyError: emb["w2v_oov_vector"] = False
    (ROOT / "outputs/nlp_results.json").write_text(json.dumps({"ner": ner, "embeddings": emb}, indent=2, default=float))
    print(json.dumps({"ner": ner, "embeddings": emb}, indent=1, default=float))
