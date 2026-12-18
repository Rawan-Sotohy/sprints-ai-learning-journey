"""Classification / regression metrics."""
from __future__ import annotations
import numpy as np
from sklearn import metrics as m


def classification_report_dict(y, prob, thr=0.5) -> dict:
    y = np.asarray(y); pred = (np.asarray(prob) >= thr).astype(int)
    cm = m.confusion_matrix(y, pred, labels=[0, 1])
    out = dict(n=int(len(y)), n_high_risk=int(y.sum()), threshold=thr,
               accuracy=m.accuracy_score(y, pred),
               precision=m.precision_score(y, pred, zero_division=0),
               recall_high_risk=m.recall_score(y, pred, zero_division=0),
               f1=m.f1_score(y, pred, zero_division=0),
               f1_macro=m.f1_score(y, pred, average="macro", zero_division=0),
               tn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), tp=int(cm[1, 1]))
    if len(set(y)) == 2:
        out["roc_auc"] = m.roc_auc_score(y, prob)
        out["avg_precision"] = m.average_precision_score(y, prob)
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def regression_report(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return dict(n=int(len(y)), mae=float(np.mean(np.abs(y - p))), rmse=float(np.sqrt(np.mean((y - p) ** 2))),
                r2=float(m.r2_score(y, p)))
