"""SQLite connection + schema loading (database connection logic only)."""
from __future__ import annotations
import sqlite3
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "database" / "sprints.db"


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(str(path)); con.execute("PRAGMA foreign_keys = ON"); return con


def build_database(df: pd.DataFrame, path: Path | str = DB_PATH, schema_sql: Path = ROOT / "database/schema.sql") -> sqlite3.Connection:
    """Create schema (DDL only) and load the cleaned dataframe. Reproducible: db is rebuilt from scratch."""
    Path(path).unlink(missing_ok=True)
    con = connect(path); con.executescript(schema_sql.read_text())
    cities = sorted(df.cohort_city.unique())
    con.executemany("INSERT INTO cohorts(city) VALUES (?)", [(c,) for c in cities])
    cid = dict(con.execute("SELECT city, cohort_id FROM cohorts").fetchall())
    con.executemany("INSERT INTO modules(name, sprint_no) VALUES (?,?)", [
        ("Practical Data Analytics", 1), ("Intro to Machine Learning", 2), ("Deep Learning", 3), ("NLP & Generative AI", 4)])
    for r in df.itertuples():
        con.execute("INSERT INTO learners VALUES (?,?,?)", (r.learner_id, cid[r.cohort_city], int(r.dropped_out)))
        for w in range(1, 6):
            v = getattr(r, f"week_{w}_quiz")
            if v == v: con.execute("INSERT INTO quiz_scores VALUES (?,?,?)", (r.learner_id, w, float(v)))
        if r.project_score == r.project_score:
            con.execute("INSERT INTO project_results VALUES (?,?)", (r.learner_id, float(r.project_score)))
        if r.forum_feedback_text:
            con.execute("INSERT INTO forum_posts(learner_id, body) VALUES (?,?)", (r.learner_id, r.forum_feedback_text))
    con.commit(); return con
