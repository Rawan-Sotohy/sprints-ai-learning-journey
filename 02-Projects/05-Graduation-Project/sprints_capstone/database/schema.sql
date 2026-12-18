-- SQLite DDL (shared by setup_and_queries.sql and src/sprints/db.py)
PRAGMA foreign_keys = ON;
CREATE TABLE cohorts (cohort_id INTEGER PRIMARY KEY, city TEXT NOT NULL UNIQUE);
CREATE TABLE modules (module_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, sprint_no INTEGER NOT NULL CHECK (sprint_no BETWEEN 1 AND 4));
CREATE TABLE learners (
  learner_id TEXT PRIMARY KEY,
  cohort_id  INTEGER NOT NULL REFERENCES cohorts(cohort_id),
  dropped_out INTEGER NOT NULL CHECK (dropped_out IN (0,1)));
CREATE TABLE quiz_scores (
  learner_id TEXT NOT NULL REFERENCES learners(learner_id),
  week_no INTEGER NOT NULL CHECK (week_no BETWEEN 1 AND 5),
  score REAL NOT NULL CHECK (score BETWEEN 0 AND 100),
  PRIMARY KEY (learner_id, week_no));           -- a missing week = no row (not a fabricated 0)
CREATE TABLE project_results (
  learner_id TEXT PRIMARY KEY REFERENCES learners(learner_id),
  project_score REAL NOT NULL CHECK (project_score BETWEEN 0 AND 100));
CREATE TABLE forum_posts (                       -- free-text feedback; closest available proxy for support tickets
  post_id INTEGER PRIMARY KEY, learner_id TEXT NOT NULL REFERENCES learners(learner_id), body TEXT NOT NULL);
CREATE TABLE support_escalations (               -- written by the agent at runtime
  escalation_id INTEGER PRIMARY KEY, learner_id TEXT, message TEXT NOT NULL, sentiment REAL, reason TEXT NOT NULL,
  priority TEXT NOT NULL DEFAULT 'normal', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX idx_learners_cohort ON learners(cohort_id);
CREATE INDEX idx_forum_learner ON forum_posts(learner_id);
