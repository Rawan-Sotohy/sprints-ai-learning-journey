"""Generate all figures into outputs/figures from real data/metrics."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from sprints.data_cleaning import load_clean, QUIZ_COLS
from sprints.features import engineer, Preprocessor
F = ROOT / "outputs/figures"; F.mkdir(parents=True, exist_ok=True)
df = load_clean(ROOT / "data/sprints_learner_data.csv"); M = json.load(open(ROOT / "outputs/metrics.json"))
C = {0: "#2a9d8f", 1: "#e76f51"}

def save(n): plt.tight_layout(); plt.savefig(F / n, dpi=130); plt.close()

# 1 missing values
miss = df[[*QUIZ_COLS, "project_score"]].isna().mean() * 100
plt.figure(figsize=(6, 3.2)); miss.plot.barh(color="#457b9d"); plt.xlabel("% missing"); plt.title("Missing values per column (n=25)"); save("missing.png")
# 2 dropout by city (cohort_city is the only geographic field; no timeline column exists)
g = df.groupby("cohort_city").dropped_out.agg(["sum", "count"]).sort_values("count", ascending=False)
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.bar(g.index, g["count"], color="#a8dadc", label="learners"); ax.bar(g.index, g["sum"], color="#e76f51", label="dropped out")
ax.set_title("Dropout by cohort city (small n per city)"); ax.legend(); plt.xticks(rotation=45, ha="right"); save("dropout_by_city.png")
# 3 timeline proxy: last observed quiz week
q = df[QUIZ_COLS].to_numpy(float); last = [int(np.where(~np.isnan(r))[0].max()) + 1 for r in q]
t = pd.crosstab(pd.Series(last, name="last week with a quiz score"), df.dropped_out.map({0: "completed", 1: "dropped"}))
t.plot.bar(figsize=(5.5, 3.2), color=["#2a9d8f", "#e76f51"]); plt.title("Last week with a quiz score (no calendar dates in data)"); plt.xticks(rotation=0); save("dropout_by_last_week.png")
# 4 score distributions
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2)); allq = pd.Series(q.ravel()).dropna()
ax[0].hist(allq, bins=10, color="#457b9d"); ax[0].set_title("Weekly quiz scores (all observed)")
ax[1].hist(df.project_score.dropna(), bins=8, color="#8d99ae"); ax[1].set_title("Project score (n=18)"); save("score_dist.png")
# 5 engagement vs outcome: weekly means by class + observed-weeks count
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for k in (0, 1): ax[0].plot(range(1, 6), df[df.dropped_out == k][QUIZ_COLS].mean(), marker="o", color=C[k], label=["completed", "dropped"][k])
ax[0].set_xlabel("week"); ax[0].set_ylabel("mean quiz"); ax[0].legend(); ax[0].set_title("Mean quiz score by outcome")
ax[1].boxplot([df[df.dropped_out == k][QUIZ_COLS].notna().sum(1) for k in (0, 1)], tick_labels=["completed", "dropped"]); ax[1].set_title("# weeks with a quiz score"); save("engagement_vs_outcome.png")
# 6 latent space (PCA of ENGINEERED features; visualisation only, NOT the decision boundary)
Fe = engineer(df); Z = Preprocessor().fit(Fe).transform(Fe)  # exploratory EDA only; classifier preprocessing is fit on train split
from sklearn.decomposition import PCA
p = PCA(2, random_state=42).fit(Z); P = p.transform(Z)
plt.figure(figsize=(5.2, 4))
for k in (0, 1): plt.scatter(*P[df.dropped_out == k].T, c=C[k], label=["Low risk (completed)", "High risk (dropped)"][k], s=45)
plt.xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.0f}%)"); plt.ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.0f}%)"); plt.legend(); plt.title("PCA latent space (not the classifier boundary)"); save("latent_pca.png")
json.dump({"pc_var": p.explained_variance_ratio_.tolist()}, open(ROOT / "outputs/pca.json", "w"))
# 7 confusion matrix (test) + 8 LSTM actual vs predicted
t = M["classifier"]["test"]; cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
plt.figure(figsize=(3.6, 3.2)); plt.imshow(cm, cmap="Blues"); [plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14) for i in range(2) for j in range(2)]
plt.xticks([0, 1], ["Low", "High"]); plt.yticks([0, 1], ["Low", "High"]); plt.xlabel("predicted"); plt.ylabel("actual"); plt.title("Test confusion matrix (n=5)"); save("confusion_test.png")
pr = pd.DataFrame(M["lstm"]["predictions"]); plt.figure(figsize=(4.4, 4)); plt.scatter(pr.actual, pr.lstm, c="#457b9d"); plt.plot([0, 100], [0, 100], "k--", lw=1)
plt.xlabel("actual project score"); plt.ylabel("LSTM prediction (leave-one-out)"); plt.title("LSTM: predicted vs actual"); save("lstm_pred.png")
# 9 architecture + ERD diagrams
def boxes(items, name, size, arrows=()):
    fig, ax = plt.subplots(figsize=size); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    for (x, y, w, h, txt, col) in items:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=col, ec="#333")); ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8)
    for (a, b, c, d) in arrows: ax.annotate("", xy=(c, d), xytext=(a, b), arrowprops=dict(arrowstyle="->", color="#333"))
    save(name)
y = 40; steps = ["HTTP Webhook", "Validate", "Normalize", "TextBlob\nSentiment", "RAG\nRetrieval", "Routing"]
it = [(2 + i * 15.5, y, 12, 18, s, "#a8dadc") for i, s in enumerate(steps)] + [(60, 8, 18, 18, "Automated\nresponse", "#b7e4c7"), (82, 8, 16, 18, "Human\nescalation\n(ticket log)", "#f4a261"), (30, 78, 40, 16, "Python sidecar (TextBlob, TF-IDF RAG, SQLite)", "#e9ecef")]
ar = [(14 + i * 15.5, y + 9, 17.5 + i * 15.5 - 3, y + 9) for i in range(5)] + [(88, 40, 69, 26), (92, 40, 90, 26), (50, 78, 55, 58)]
boxes(it, "architecture.png", (10, 3.6), ar)
E = [(2, 55, 24, 36, "cohorts\n─────────\nPK cohort_id\ncity", "#e9ecef"), (38, 55, 26, 36, "learners\n─────────\nPK learner_id\nFK cohort_id\ndropped_out", "#a8dadc"),
     (74, 55, 24, 36, "modules\n─────────\nPK module_id\nname\nsprint_no", "#e9ecef"), (2, 5, 28, 36, "quiz_scores\n─────────\nPK learner_id+week_no\nFK learner_id\nscore", "#e9ecef"),
     (36, 5, 28, 36, "project_results\n─────────\nPK/FK learner_id\nproject_score", "#e9ecef"), (70, 5, 28, 36, "forum_posts\n─────────\nPK post_id\nFK learner_id\nbody", "#e9ecef")]
boxes(E, "erd.png", (9, 4.2), [(26, 73, 38, 73), (50, 55, 16, 41), (51, 55, 50, 41), (56, 55, 84, 41)])
print(sorted(p.name for p in F.glob("*.png")))
