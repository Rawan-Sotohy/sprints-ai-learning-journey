import nbformat as nbf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
M = nbf.v4.new_markdown_cell; C = nbf.v4.new_code_cell
SETUP = "import sys, json, warnings; warnings.filterwarnings('ignore')\nfrom pathlib import Path\nROOT = Path('..').resolve()\nsys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]\nimport pandas as pd, numpy as np, matplotlib.pyplot as plt\nfrom IPython.display import Image, display\nfrom sprints.data_cleaning import load_raw, clean, QUIZ_COLS"
def save(name, cells):
    nb = nbf.v4.new_notebook(); nb.cells = cells; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, ROOT / "notebooks" / name)

save("01_eda_and_sql_sprint1.ipynb", [
 M("# Sprint 1 — EDA, cleaning and SQL\nSource of truth: `data/sprints_learner_data.csv` (original file, never modified). **Finding:** the file has **25 learners** (the kickoff deck mentions 2,000) and **no governorate, date, module-level or engagement-log columns**; `cohort_city` is the only geographic field."),
 C(SETUP), C("raw, issues = load_raw(ROOT/'data/sprints_learner_data.csv')\nprint('malformed rows repaired:', issues)\ndf = clean(raw)\nprint(df.shape); display(df.dtypes.to_frame('dtype').T)\ndisplay(df.isna().mean().mul(100).round(1).to_frame('% missing').T)\nprint('duplicates:', df.learner_id.duplicated().sum()); print(df.dropped_out.value_counts().to_dict())\ndisplay(df.describe().round(1))"),
 M("## Cleaning decisions\n* Two rows (LRN-1008, LRN-1023) have one surplus empty field; it is removed (all affected numeric fields are blank so no value changes).\n* Missing weekly quiz scores are **kept as NaN** in the cleaned data; imputation (train-median + missing flags) happens only inside the model pipeline, fitted on training rows.\n* `project_score` is missing for 7 learners (5 of the 7 are drop-outs) → not imputed; used only as the LSTM target."),
 M("## SQL (SQLite)"),
 C("import sqlite3\nfrom sprints.db import build_database\ncon = build_database(df)\nq = open(ROOT/'database/queries.sql').read()\nfor block in [b for b in q.split('-- Q')[1:]]:\n    title, sql = block.split('\\n',1)\n    print('Q'+title); display(pd.read_sql(sql.strip().rstrip(';'), con).head(8))"),
 M("## Visual analytics"),
 C("for f in ['missing','dropout_by_city','dropout_by_last_week','score_dist','engagement_vs_outcome']: display(Image(str(ROOT/f'outputs/figures/{f}.png')))"),
 M("**Limitations:** dropout-by-governorate is shown by `cohort_city` with 1–7 learners per city (not statistically meaningful); there is no timeline field, so the *last week with a quiz score* is used as a proxy. Mean scores of dropouts fall week over week while completers stay flat/rise."),
])
save("02_ml_dl_modeling_sprint2_3.ipynb", [
 M("# Sprints 2–3 — Dropout FFN and LSTM\n**Target:** `dropped_out` (True = High Risk). 25 rows → 15/5/5 stratified train/val/test, so the test set has only 5 learners (2 High Risk): **a test F1 on 5 rows is extremely noisy**. We therefore also report repeated stratified cross-validation."),
 C(SETUP + "\nfrom train_pytorch import run_classifier, run_lstm\nfrom sprints.data_cleaning import load_clean\ndf = load_clean(ROOT/'data/sprints_learner_data.csv')"),
 C("res = run_classifier(df)   # preprocessing fit on train only; threshold fixed at 0.5; test used once\nprint(res['split_sizes'], res['split_high_risk'], 'epochs', res['epochs_run'])\nfor k in ['val','test','test_logreg_baseline']: print(k, {a: round(b,3) for a,b in res[k].items() if isinstance(b,float)}, 'FN =', res[k]['fn'])\nprint('CV (5 weeks):', {k: round(v,3) for k,v in res['cv_all_5_weeks'].items() if k!='per_repeat_f1'})\nprint('CV (weeks 1-3 early warning):', {k: round(v,3) for k,v in res['cv_early_warning_weeks_1_3'].items() if k!='per_repeat_f1'})\nprint(res['test_predictions'])"),
 M("**Acceptance criterion (F1 ≥ 0.82 on the untouched test set): see the printed test F1 above — it is below 0.82.** The test set was not used for tuning; with 5 rows one missed High Risk learner moves F1 by ~0.33. Cross-validated F1 using all 5 weeks is high, but this is partly because dropouts simply stop producing quiz scores (`n_missing`, `trailing_missing` features are outcome-coincident). The weeks 1–3 variant is the honest early-warning estimate."),
 M("## LSTM — five weekly quiz scores → final project score\nInput `(batch, 5, 2)` = score/100 and an observed-mask per week; hidden size 16; output 1 (project score/100, regression). Only 18 learners have a project score → leave-one-out CV."),
 C("out = run_lstm(df)\nfor k in ['lstm_loo','mean_baseline_loo','linear_on_mean_quiz_loo']: print(k, {a: round(b,3) for a,b in out[k].items()})\npd.DataFrame(out['predictions']).round(1)"),
 M("**Result honesty:** the LSTM beats the mean baseline but is *worse* than a one-feature linear regression on the mean quiz score (LOO MAE), as expected for n=18; the LSTM adds no demonstrated value on this data.\n\n### LSTM theory\n* **Forget gate** f_t = σ(W_f[h_{t-1},x_t]+b_f) decides which parts of the cell state c_{t-1} to keep. **Input gate** i_t (with candidate c̃_t=tanh(·)) decides what new information to write. **Output gate** o_t decides what part of tanh(c_t) is exposed as hidden state h_t.\n* **Cell state** c_t = f_t⊙c_{t-1} + i_t⊙c̃_t is the long-term memory path; **hidden state** h_t = o_t⊙tanh(c_t) is the per-step summary passed to the head. In our model the final h_5 summarises weeks 1–5, so an early drop in week 2 is still available at week 5 (mitigating data loss over the sequence).\n* **Vanishing gradients:** in a plain RNN the gradient is a product of Jacobians (often <1) over time steps and shrinks exponentially. In an LSTM the cell-state path is additive; ∂c_t/∂c_{t-1}=f_t, so when f_t≈1 gradients flow almost unchanged. With only 5 steps vanishing gradients are not the practical bottleneck here — this is explanatory, not something our data demonstrates."),
 M("## Latent space (PCA)"),
 C("display(Image(str(ROOT/'outputs/figures/latent_pca.png'))); print(json.load(open(ROOT/'outputs/pca.json')))"),
 M("PCA of the engineered features shows High Risk learners clustered at one side, with some overlap. This is an **unsupervised 2-D projection**: it does not equal the classifier's decision boundary (which is non-linear in the full 17-D feature space), and visual separation is not proof of accuracy. With 25 points, cluster structure is anecdotal."),
 C("display(Image(str(ROOT/'outputs/figures/confusion_test.png'))); display(Image(str(ROOT/'outputs/figures/lstm_pred.png')))"),
])
save("03_nlp_processing_sprint4.ipynb", [
 M("# Sprint 4 — NLP, Word2Vec/FastText, RAG, sentiment, routing\n**Corpus limitation:** no curriculum documents were supplied. The only text available is the kickoff deck (9 slides) and 25 forum posts. Word2Vec/RAG below use these and cannot be considered a real curriculum model."),
 C(SETUP + "\nfrom nlp_pipeline import *\nfrom sprints.data_cleaning import load_clean\ndf = load_clean(ROOT/'data/sprints_learner_data.csv'); nlp = build_nlp()"),
 M("## NER (spaCy `en_core_web_sm` + EntityRuler for MODULE)"),
 C("for t in df.forum_feedback_text[[0,3,5,10,16]]: print(extract_entities(nlp,t),'<-',t)\nprint(json.load(open(ROOT/'outputs/nlp_results.json'))['ner'])"),
 M("Date extraction was scored on a gold set **hand-annotated by the author** (5 date mentions): P=R=1.0, but n=5. Module extraction is dictionary-based (names from deck + forum posts, not an official catalogue) and has no independent labels."),
 M("## Word2Vec vs FastText"),
 C("from gensim.models import Word2Vec, FastText\nw2v = Word2Vec.load(str(ROOT/'models/word2vec.model')); ft = FastText.load(str(ROOT/'models/fasttext.model'))\nprint('vocab', len(w2v.wv), '| skip-gram, dim 50, window 3, 200 epochs')\nprint('w2v pytorch ->', w2v.wv.most_similar('pytorch', topn=4)); print('ft  pytorch ->', ft.wv.most_similar('pytorch', topn=4))\nprint('OOV \"pytorches\" in w2v vocab:', 'pytorches' in w2v.wv.key_to_index); print('FastText OOV neighbours:', ft.wv.most_similar('pytorches', topn=3))"),
 M("Neighbours of *pytorch* in W2V are weak (e.g. generic words) because the corpus is ~90 sentences — expected. **Word2Vec** learns one vector per word from context windows and has no vector for unseen words. **FastText** represents a word as the sum of character n-gram (3–5) vectors, so it handles OOV/typos/inflections (`pytorches`≈`pytorch`, cosine 0.98) and shares morphology, at the cost of larger models and noisier vectors for short/rare words."),
 M("## Sentiment + RAG + routing"),
 C("from sprints.rag import Retriever; from sprints.routing import route\nr = Retriever(); print(len(r.chunks), 'chunks from', len(set(r.sources)), 'files; TF-IDF (1-2grams) cosine; min_score', r.min_score)\nfor m in [{'learner_id':102,'message':'I need help understanding the NLP module'},{'learner_id':103,'message':'This is the worst experience, nothing works'},{'learner_id':104,'message':'recipe for koshari'},{'learner_id':105}]:\n    o = route(m, r); print(m, '->', o['action'], o.get('reason'), o.get('sentiment'))"),
 C("# TextBlob sanity check vs the dropout label on the 25 forum posts\nfrom sprints.sentiment import analyze\ns = df.forum_feedback_text.map(lambda t: analyze(t)['label'] if t else 'empty')\ndisplay(pd.crosstab(s, df.dropped_out))"),
 M("## Latency (local Python sidecar, 200 requests/scenario)"),
 C("print(json.dumps(json.load(open(ROOT/'outputs/latency.json')), indent=1))"),
 M("Latency covers the sidecar processing chain only (sentiment + retrieval/escalation over HTTP on localhost); it excludes n8n's own overhead because no n8n instance was available here. The 3.5 s criterion cannot be certified end-to-end without running n8n."),
])
print("ok")
