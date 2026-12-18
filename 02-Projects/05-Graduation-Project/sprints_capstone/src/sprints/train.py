"""Training loops: dropout FFN (Sprint 2) and score LSTM (Sprint 3)."""
from __future__ import annotations
import copy, random
import numpy as np, torch
from torch import nn
from .models import RiskFFN, ScoreLSTM


def set_seed(s: int = 42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def train_ffn(Xtr, ytr, Xva, yva, epochs=400, lr=5e-3, patience=40, seed=42, wd=1e-3):
    """Class-imbalance handled with pos_weight; early stopping on validation loss; restores best weights."""
    set_seed(seed)
    model = RiskFFN(Xtr.shape[1])
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    best, best_state, bad, hist = 1e9, None, 0, []
    for ep in range(epochs):
        model.train(); opt.zero_grad(); l = lossf(model(xt), yt); l.backward(); opt.step()
        if Xva is not None:
            model.eval()
            with torch.no_grad():
                vl = lossf(model(torch.tensor(Xva)), torch.tensor(yva, dtype=torch.float32)).item()
        else:
            vl = l.item()
        hist.append((l.item(), vl))
        if vl < best - 1e-4: best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); model.eval()
    return model, hist


def predict_proba(model, X) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy()


def train_lstm(Xtr, ytr, epochs=300, lr=1e-2, seed=42):
    set_seed(seed)
    model = ScoreLSTM(Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    hist = []
    for _ in range(epochs):
        model.train(); opt.zero_grad(); l = nn.functional.mse_loss(model(xt), yt); l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); hist.append(l.item())
    model.eval()
    return model, hist
