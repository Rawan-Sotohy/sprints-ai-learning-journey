-- ===== 3. ANALYTICAL QUERIES =====
-- Q1 Dropout rate by cohort city
SELECT c.city, COUNT(*) AS learners, SUM(l.dropped_out) AS dropouts, ROUND(100.0*SUM(l.dropped_out)/COUNT(*),1) AS dropout_pct
FROM learners l JOIN cohorts c USING(cohort_id) GROUP BY c.city ORDER BY dropout_pct DESC, learners DESC;

-- Q2 Historical interaction extraction: full weekly quiz history per learner (ordered)
SELECT learner_id, GROUP_CONCAT(week_no || ':' || score, ' | ') AS weekly_history
FROM (SELECT * FROM quiz_scores ORDER BY learner_id, week_no) GROUP BY learner_id;

-- Q3 Learner performance: average quiz score, weeks attempted, project score
SELECT l.learner_id, ROUND(AVG(q.score),1) AS avg_quiz, COUNT(q.week_no) AS weeks_with_score, p.project_score
FROM learners l LEFT JOIN quiz_scores q USING(learner_id) LEFT JOIN project_results p USING(learner_id)
GROUP BY l.learner_id ORDER BY avg_quiz DESC;

-- Q4 Engagement: learners missing at least one week (missing weeks are absent rows)
SELECT l.learner_id, 5 - COUNT(q.week_no) AS missing_weeks, l.dropped_out
FROM learners l LEFT JOIN quiz_scores q USING(learner_id) GROUP BY l.learner_id HAVING missing_weeks > 0 ORDER BY missing_weeks DESC;

-- Q5 Dropout analytics: average score per week by outcome
SELECT q.week_no, l.dropped_out, ROUND(AVG(q.score),1) AS avg_score, COUNT(*) AS n
FROM quiz_scores q JOIN learners l USING(learner_id) GROUP BY q.week_no, l.dropped_out ORDER BY q.week_no, l.dropped_out;

-- Q6 Score decline (week 1 -> last observed week) for learners with >=3 scores, largest decline first
WITH first_last AS (
  SELECT learner_id,
    (SELECT score FROM quiz_scores a WHERE a.learner_id=q.learner_id ORDER BY week_no ASC LIMIT 1)  AS first_score,
    (SELECT score FROM quiz_scores a WHERE a.learner_id=q.learner_id ORDER BY week_no DESC LIMIT 1) AS last_score,
    COUNT(*) AS n
  FROM quiz_scores q GROUP BY learner_id)
SELECT learner_id, first_score, last_score, last_score-first_score AS change FROM first_last WHERE n>=3 ORDER BY change ASC LIMIT 10;

-- Q7 Support-ticket proxy: forum posts from learners who later dropped out
SELECT f.learner_id, f.body FROM forum_posts f JOIN learners l USING(learner_id) WHERE l.dropped_out=1;

-- Q8 Posts mentioning help-seeking keywords (simple keyword triage)
SELECT learner_id, body FROM forum_posts WHERE body LIKE '%help%' OR body LIKE '%confus%' OR body LIKE '%struggl%' OR body LIKE '%lost%';

-- Q9 Escalations logged by the agent (empty until the agent runs)
SELECT escalation_id, learner_id, reason, priority, created_at FROM support_escalations ORDER BY created_at DESC;
