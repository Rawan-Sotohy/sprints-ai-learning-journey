"""Train + evaluate the Sprint 2 dropout FFN and Sprint 3 score LSTM. Run: python scripts/train_pytorch.py"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression, LinearRegression
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from sprints.data_cleaning import load_clean
from sprints.features import engineer, Preprocessor
from sprints.train import train_ffn, predict_proba, train_lstm, set_seed
from sprints.evaluate import classification_report_dict, regression_report
from sprints.sequences import build_sequences
SEED = 42


def run_classifier(df):
    y = df["dropped_out"].to_numpy()
    F = engineer(df)
    idx = np.arange(len(df))
    tv, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    tr, va = train_test_split(tv, test_size=0.25, stratify=y[tv], random_state=SEED)
    split = {"train": [df.learner_id[i] for i in tr], "val": [df.learner_id[i] for i in va], "test": [df.learner_id[i] for i in te]}
    pre = Preprocessor().fit(F.iloc[tr])                      # fit on TRAIN only
    Xtr, Xva, Xte = (pre.transform(F.iloc[i]) for i in (tr, va, te))
    model, hist = train_ffn(Xtr, y[tr], Xva, y[va], seed=SEED)
    res = {"split_sizes": {k: len(v) for k, v in split.items()},
           "split_high_risk": {k: int(y[i].sum()) for k, i in zip(("train", "val", "test"), (tr, va, te))},
           "epochs_run": len(hist), "split_ids": split}
    res["val"] = classification_report_dict(y[va], predict_proba(model, Xva))
    res["test"] = classification_report_dict(y[te], predict_proba(model, Xte))   # threshold fixed at 0.5, never tuned on test
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, y[tr])
    res["test_logreg_baseline"] = classification_report_dict(y[te], lr.predict_proba(Xte)[:, 1])
    res["test_predictions"] = [dict(learner_id=df.learner_id[i], y=int(y[i]), prob=float(p)) for i, p in zip(te, predict_proba(model, Xte))]
    torch.save({"state_dict": model.state_dict(), "in_dim": Xtr.shape[1], "preprocessor": pre.state(), "threshold": 0.5, "seed": SEED}, ROOT / "models/risk_classifier.pth")
    # Repeated stratified CV: far more reliable than a 5-row test set
    def cv(max_week):
        Fw = engineer(df, max_week); oof = []
        for rep, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED).split(idx, y)):
            p = Preprocessor().fit(Fw.iloc[a]); m, _ = train_ffn(p.transform(Fw.iloc[a]), y[a], None, None, epochs=150, patience=10**6, seed=SEED + rep)
            oof.append((rep // 4, b, predict_proba(m, p.transform(Fw.iloc[b]))))
        reps = []
        for r in range(10):
            ii = np.concatenate([b for rr, b, _ in oof if rr == r]); pp = np.concatenate([p for rr, _, p in oof if rr == r])
            reps.append(classification_report_dict(y[ii], pp))
        f1 = np.array([r["f1"] for r in reps]); rec = np.array([r["recall_high_risk"] for r in reps])
        return dict(f1_mean=f1.mean(), f1_std=f1.std(), recall_mean=rec.mean(), recall_std=rec.std(), auc_mean=float(np.mean([r["roc_auc"] for r in reps])), per_repeat_f1=f1.tolist())
    res["cv_all_5_weeks"] = cv(5)
    res["cv_early_warning_weeks_1_3"] = cv(3)
    return res


def run_lstm(df):
    lab = df[df.project_score.notna()].reset_index(drop=True)
    X, y, ids = build_sequences(lab)
    assert X.shape == (len(lab), 5, 2) and ids == lab.learner_id.tolist()
    preds, base, lin = [], [], []
    for i in range(len(lab)):                                  # leave-one-out
        tr = np.arange(len(lab)) != i
        m, _ = train_lstm(X[tr], y[tr], seed=SEED)
        with torch.no_grad(): preds.append(float(m(torch.tensor(X[i:i+1])))) 
        base.append(float(y[tr].mean()))
        feat = np.nanmean(lab[[f"week_{k}_quiz" for k in range(1, 6)]].to_numpy(float), axis=1)[:, None] / 100
        lin.append(float(LinearRegression().fit(feat[tr], y[tr]).predict(feat[i:i+1])[0]))
    out = {"n_labeled": len(lab), "lstm_loo": regression_report(y * 100, np.array(preds) * 100),
           "mean_baseline_loo": regression_report(y * 100, np.array(base) * 100),
           "linear_on_mean_quiz_loo": regression_report(y * 100, np.array(lin) * 100),
           "predictions": [dict(learner_id=i, actual=float(a * 100), lstm=float(p * 100)) for i, a, p in zip(ids, y, preds)]}
    m, hist = train_lstm(X, y, seed=SEED)                      # final weights: fit on all 18 labelled rows (no held-out claim)
    torch.save({"state_dict": m.state_dict(), "input_dim": 2, "hidden": 16, "output_dim": 1, "target": "project_score/100", "trained_on": ids}, ROOT / "models/sequence_predictor.pth")
    out["final_train_mse"] = hist[-1]
    return out


if __name__ == "__main__":
    df = load_clean(ROOT / "data/sprints_learner_data.csv")
    res = {"classifier": run_classifier(df), "lstm": run_lstm(df)}
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/metrics.json").write_text(json.dumps(res, indent=2, default=float))
    c = res["classifier"]
    print("split", c["split_sizes"], c["split_high_risk"], "epochs", c["epochs_run"])
    print("VAL ", {k: round(v, 3) if isinstance(v, float) else v for k, v in c["val"].items()})
    print("TEST", {k: round(v, 3) if isinstance(v, float) else v for k, v in c["test"].items()})
    print("TEST logreg", {k: round(v, 3) if isinstance(v, float) else v for k, v in c["test_logreg_baseline"].items()})
    print("CV5", {k: round(v, 3) for k, v in c["cv_all_5_weeks"].items() if k != "per_repeat_f1"})
    print("CV3", {k: round(v, 3) for k, v in c["cv_early_warning_weeks_1_3"].items() if k != "per_repeat_f1"})
    print("LSTM", {k: v for k, v in res["lstm"].items() if k not in ("predictions",)})
