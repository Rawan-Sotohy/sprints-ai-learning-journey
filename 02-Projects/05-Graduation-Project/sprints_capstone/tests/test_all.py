import json, sqlite3, subprocess, numpy as np, pytest, torch
from pathlib import Path
from conftest import ROOT
from sprints.data_cleaning import load_raw, clean, load_clean, QUIZ_COLS
from sprints.features import engineer, Preprocessor
from sprints.models import RiskFFN, ScoreLSTM
from sprints.sequences import build_sequences
from sprints.sentiment import analyze
from sprints.rag import Retriever
from sprints.routing import route, validate
CSV = ROOT / "data/sprints_learner_data.csv"

@pytest.fixture(scope="module")
def df(): return load_clean(CSV)

def test_raw_repair_and_shape(df):
    raw, issues = load_raw(CSV)
    assert {i["learner_id"] for i in issues} == {"LRN-1008", "LRN-1023"} and df.shape == (25, 10)
    assert df.learner_id.is_unique and df.dropped_out.sum() == 8

def test_missing_values_not_imputed_in_cleaning(df): assert df[QUIZ_COLS].isna().sum().sum() == 20

def test_preprocessor_fit_on_train_only(df):
    F = engineer(df); tr = F.iloc[:15]; p = Preprocessor().fit(tr)
    assert p.median["week_1_quiz"] == tr["week_1_quiz"].median()
    X = p.transform(F.iloc[15:]); assert not np.isnan(X).any() and X.shape[1] == F.shape[1]

def test_sql_schema_and_queries():
    con = sqlite3.connect(":memory:"); con.executescript((ROOT / "database/setup_and_queries.sql").read_text())
    assert con.execute("select count(*) from learners").fetchone()[0] == 25
    assert con.execute("select count(*) from quiz_scores").fetchone()[0] == 105
    with pytest.raises(sqlite3.IntegrityError): con.execute("insert into quiz_scores values ('NOPE',1,50)")
    con.execute("PRAGMA foreign_keys=ON")
    with pytest.raises(sqlite3.IntegrityError): con.execute("insert into quiz_scores values ('LRN-1001',9,50)")

def test_model_serialization_and_inference():
    ck = torch.load(ROOT / "models/risk_classifier.pth", weights_only=False); m = RiskFFN(ck["in_dim"]); m.load_state_dict(ck["state_dict"]); m.eval()
    assert torch.sigmoid(m(torch.zeros(3, ck["in_dim"]))).shape == (3,)
    ck2 = torch.load(ROOT / "models/sequence_predictor.pth", weights_only=False); l = ScoreLSTM(ck2["input_dim"], ck2["hidden"]); l.load_state_dict(ck2["state_dict"])
    assert l(torch.zeros(2, 5, 2)).shape == (2,)

def test_lstm_sequences(df):
    lab = df[df.project_score.notna()].reset_index(drop=True); X, y, ids = build_sequences(lab)
    assert X.shape == (18, 5, 2) and ids == lab.learner_id.tolist()
    i = ids.index("LRN-1001"); assert np.allclose(X[i, :, 0] * 100, [85, 80, 75, 70, 60]) and X[i, :, 1].all()
    j = ids.index("LRN-1004"); assert X[j, 1, 1] == 0 and X[j, 1, 0] == 0

def test_ner():
    from nlp_pipeline import build_nlp, extract_entities
    r = extract_entities(build_nlp(), "The module on Oct 12 was too fast; SQL Advanced and PyTorch, lecture last Tuesday")
    assert "Oct 12" in r["dates"] and "last Tuesday" in r["dates"] and {"SQL", "Deep Learning"} <= set(r["modules"])

def test_word2vec_loading():
    from gensim.models import Word2Vec, KeyedVectors
    m = Word2Vec.load(str(ROOT / "models/word2vec.model")); assert len(m.wv.most_similar("pytorch", topn=3)) == 3
    kv = KeyedVectors.load_word2vec_format(str(ROOT / "data/processed_embeddings.bin"), binary=True); assert kv.vector_size == 50

def test_sentiment():
    assert analyze("This is the worst experience")["label"] == "negative" and analyze("Great instructor, loved it!")["label"] == "positive"
    assert analyze("Where is the submission link")["label"] == "neutral"

def test_rag_retrieval():
    r = Retriever(); a = r.answer("Which deliverables are required: report, deck, demo?"); assert a["grounded"] and "kickoff" in a["hits"][0]["source"]
    assert not r.answer("recipe for koshari with tomato sauce")["grounded"]

def test_routing_and_validation():
    r = Retriever()
    assert route({"learner_id": 102, "message": "I need help understanding the NLP module"}, r)["action"] == "automated_response"
    e = route({"learner_id": 5, "message": "This is the worst experience, I hate it"}, r); assert e["action"] == "human_escalation" and e["reason"] == "negative_sentiment"
    assert route({"learner_id": 5, "message": "koshari recipe"}, r)["action"] == "human_escalation"
    for bad in [None, {}, {"learner_id": 1}, {"message": "x"}, {"learner_id": 1, "message": ""}, {"learner_id": True, "message": "x"}, [1]]:
        assert route(bad, r)["status"] == 400

def test_workflow_json_structure():
    w = json.loads((ROOT / "n8n_workflows/learner_success_agent.json").read_text()); names = {n["name"] for n in w["nodes"]}
    types = {n["type"] for n in w["nodes"]}
    assert "n8n-nodes-base.webhook" in types and "n8n-nodes-base.respondToWebhook" in types
    assert {"Sentiment (TextBlob)", "RAG retrieve", "Log escalation (ticket)", "Respond 400"} <= names
    assert all(c["node"] in names for v in w["connections"].values() for o in v["main"] for c in o)

def test_required_files_nonempty():
    for f in ["data/sprints_learner_data.csv", "data/processed_embeddings.bin", "database/schema_design.erd", "database/setup_and_queries.sql",
              "models/risk_classifier.pth", "models/sequence_predictor.pth", "models/word2vec.model", "n8n_workflows/learner_success_agent.json",
              "scripts/train_pytorch.py", "scripts/nlp_pipeline.py"]:
        assert (ROOT / f).stat().st_size > 0, f

def test_original_csv_unmodified():
    import hashlib; assert hashlib.md5(CSV.read_bytes()).hexdigest() == hashlib.md5(Path("/mnt/user-data/uploads/sprints_learner_data-csv.csv").read_bytes()).hexdigest()
