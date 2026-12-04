"""Interpretable heuristic baseline AND production fallback scorer.

Rule: a TRANSFER/CASH_OUT that is large and empties the origin account is
flagged. The amount cut-off is learned from the training partition only.
It needs no fitted model, so it keeps working if the ML model fails to load or score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C


class HeuristicRule:
    def __init__(self, amount_threshold: float = 0.0, prior: float = 0.004,
                 hit_score: float = 0.90):
        self.amount_threshold, self.prior, self.hit_score = amount_threshold, prior, hit_score

    def fit(self, train_df: pd.DataFrame) -> "HeuristicRule":
        risky = train_df[train_df.type.isin(C.RISKY_TYPES)]
        self.amount_threshold = float(risky.amount.quantile(0.50))  # median risky amount
        self.prior = float(train_df[C.TARGET].mean())
        return self

    def flags(self, df: pd.DataFrame) -> np.ndarray:
        amt = pd.to_numeric(df["amount"], errors="coerce")
        old = pd.to_numeric(df["oldbalance_org"], errors="coerce")
        new = pd.to_numeric(df["newbalance_orig"], errors="coerce")
        return (df["type"].isin(C.RISKY_TYPES) & (amt >= self.amount_threshold)
                & (new == 0) & (old > 0)).to_numpy()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """P(fraud): high constant on rule hit, training prior otherwise."""
        return np.where(self.flags(df), self.hit_score, self.prior)

    def to_dict(self) -> dict:
        return {"amount_threshold": self.amount_threshold, "prior": self.prior,
                "hit_score": self.hit_score}

    @classmethod
    def from_dict(cls, d: dict) -> "HeuristicRule":
        return cls(**d)
