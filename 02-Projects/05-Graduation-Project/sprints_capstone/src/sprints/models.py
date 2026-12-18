"""PyTorch model definitions (kept separate from training/eval as required by the brief)."""
from __future__ import annotations
import torch
from torch import nn


class RiskFFN(nn.Module):
    """Feed-forward network: in -> 16 -> 8 -> 1 logit (High Risk = dropped_out)."""
    def __init__(self, in_dim: int, h1: int = 16, h2: int = 8, p: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


class ScoreLSTM(nn.Module):
    """LSTM over 5 weekly steps. input_dim=2 (score/100, observed-mask), hidden=16, output=1 (project_score/100)."""
    def __init__(self, input_dim: int = 2, hidden: int = 16):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
    def forward(self, x):
        _, (h_n, _) = self.lstm(x)       # h_n: (1, B, hidden) = final hidden state
        return self.head(h_n[-1]).squeeze(-1)
