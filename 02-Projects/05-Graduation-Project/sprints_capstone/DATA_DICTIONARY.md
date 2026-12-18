# DATA_DICTIONARY

Source: `data/sprints_learner_data.csv` — **25 rows × 10 columns** (the kickoff deck says 2,000 rows; the supplied file has 25). Meanings below are inferred from column names and values; no official dictionary was supplied. Two rows (LRN-1008, LRN-1023) had one surplus empty field and were repaired (see CHANGELOG).

| Column | Type | Meaning | % missing | Modelling use |
|---|---|---|---|---|
| learner_id | text | Unique learner identifier (LRN-xxxx) | 0% | Key only; not a feature |
| cohort_city | text | City of the learner's cohort (12 values; the only geographic field — no governorate column) | 0% | Not used as feature (1–7 learners/city; would memorise) |
| week_1_quiz | float | Weekly quiz score, 0–100 | 4% | Feature (+missing flag); LSTM input |
| week_2_quiz | float | Weekly quiz score, 0–100 | 12% | Feature (+missing flag); LSTM input |
| week_3_quiz | float | Weekly quiz score, 0–100 | 16% | Feature (+missing flag); LSTM input |
| week_4_quiz | float | Weekly quiz score, 0–100 | 24% | Feature (+missing flag); LSTM input |
| week_5_quiz | float | Weekly quiz score, 0–100 | 24% | Feature (+missing flag); LSTM input |
| project_score | float | Final project score 0–100 | 28% | LSTM target only; excluded from classifier (outcome-coincident) |
| forum_feedback_text | text | Free-text learner feedback/question | 0% | TextBlob polarity feature; NER/RAG test text; all 25 non-empty |
| dropped_out | bool | True = learner dropped out (used as High Risk label) | 0% | Classifier target |

**Labels:** dropped_out=True for 8/25 (32%). **Duplicates:** 0. **Absent but mentioned in the brief:** governorate, dates/cohort timeline, module-level grades, support tickets, engagement/interaction logs, curriculum text.

**Leakage notes:** `project_score` is missing for 5 of 8 dropouts (and 2 of 17 completers) (learners who left have no final project), so it would leak the label; `n_missing`/`trailing_missing` quiz features are outcome-coincident (dropouts stop producing scores) and inflate full-window results — see the weeks 1–3 early-warning evaluation.
