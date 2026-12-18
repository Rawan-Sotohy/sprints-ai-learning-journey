# Sprints AI-Powered Learner Success & Support Agent (capstone)

Honest, reproducible implementation on the supplied starter assets. **Read first:** the CSV has **25 learners** (deck says 2,000) and no governorate/date/module/engagement columns; no curriculum text was supplied. All results are therefore small-sample and documented as such. See `DATA_DICTIONARY.md`, `CHANGELOG.md`, `docs/Sprints_Model_Evaluation_Report.pdf`.

## Headline results (from `outputs/*.json`)
| Item | Result |
|---|---|
| Dropout FFN, untouched test (n=5, 2 High Risk) | F1 **0.667**, High-Risk recall 0.50, precision 1.0, accuracy 0.80, 1 FN → **F1 ≥ 0.82 NOT met on the test set** |
| Same model, repeated stratified CV (all 5 weeks) | F1 0.936 ± 0.016, recall 1.0 (partly outcome-coincident features) |
| Early-warning (weeks 1–3) CV | F1 0.757, recall 0.81 |
| LSTM → project score (LOO, n=18) | MAE 6.5, R² 0.82 (a 1-feature linear baseline is better: MAE 4.3) |
| Agent processing latency (local sidecar, 200 req) | mean ≈2.4–2.7 ms, p99 ≤ 4.5 ms (excludes n8n overhead) |

## Structure
`data/` CSV (original), `processed_embeddings.bin`, `knowledge_base/` · `database/` schema.sql, queries.sql, `setup_and_queries.sql`, `schema_design.erd` · `models/` `.pth` + word2vec/fasttext · `notebooks/` 3 executed notebooks · `src/sprints/` modules (data_cleaning, features, models, train, evaluate, sequences, db, sentiment, rag, routing) · `scripts/` train_pytorch.py, nlp_pipeline.py, run_nlp.py, agent_service.py, latency_test.py, build_*.py · `n8n_workflows/` · `docs/` · `tests/`.

## Setup & run
```bash
pip install -r requirements.txt && python -m textblob.download_corpora lite
python scripts/build_db.py          # SQLite db + setup_and_queries.sql
python scripts/train_pytorch.py     # FFN + LSTM, writes models/*.pth and outputs/metrics.json
python scripts/run_nlp.py           # NER eval, Word2Vec/FastText, processed_embeddings.bin
python scripts/make_figures.py
python scripts/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
python -m pytest tests -q
```
## n8n agent
1. `python scripts/agent_service.py 8000` (Python sidecar: TextBlob, TF-IDF RAG, SQLite ticket log — n8n's JS runtime can't run these).
2. Start n8n with `AGENT_SERVICE_URL=http://127.0.0.1:8000` and `N8N_BLOCK_ENV_ACCESS_IN_NODE=false`; import `n8n_workflows/learner_success_agent.json`; activate.
3. Test (production URL `/webhook/learner-success`):
```bash
curl -X POST localhost:5678/webhook/learner-success -H 'Content-Type: application/json' -d '{"learner_id":102,"message":"I need help understanding the NLP module"}'   # automated_response
curl -X POST ... -d '{"learner_id":103,"message":"This is the worst experience, I want to quit"}'   # human_escalation + ticket_id
curl -X POST ... -d '{"learner_id":103}'   # 400 validation_error
```
Flow: Webhook → Validate → (400) / Normalize → TextBlob sentiment → Negative? → escalate | RAG retrieve → Grounded? → auto response | escalate → Respond.
Thresholds: polarity < −0.1 negative, > 0.1 positive. Escalations are rows in `support_escalations`.

## Limitations (verified status)
* **Not executed in real n8n** (no instance in the build environment): JSON structure validated by tests; Code nodes simulated in Node with stubbed globals; the same logic is tested in Python (`tests/`). Latency was measured on the sidecar only.
* RAG knowledge base is only the 9 kickoff-deck slides (no curriculum supplied); answers are extractive, no LLM.
* Word2Vec/FastText trained on ~87 sentences (deck + forum posts): demonstrates mechanics, not meaningful semantics.
* TextBlob polarity is weakly related to dropout in this data (5 of 8 dropouts' posts are not negative).
* Demo MP4 not recorded; see `docs/DEMO_SCRIPT.md`. Hand-annotated date gold set (5 mentions) was labelled by the author.
