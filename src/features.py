"""Stateless feature derivation + fitted preprocessing pipeline.

Everything that learns from data (winsorising bounds, imputation medians, scaler
statistics, one-hot categories) lives inside the sklearn Pipeline and is fitted
ONLY on the training partition (see ``fit_preprocessor``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config as C

RAW_NUMERIC = ["amount", "oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]
NUMERIC = [
    "amount", "log_amount", "hour_of_day", "dest_is_merchant",
    "oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest",
    "orig_balance_error", "dest_balance_error", "amount_to_orig_balance", "drains_account",
]
CATEGORICAL = ["type"]


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, stateless feature engineering (safe to apply anywhere)."""
    out = pd.DataFrame(index=df.index)
    amt = pd.to_numeric(df["amount"], errors="coerce")
    oo = pd.to_numeric(df["oldbalance_org"], errors="coerce")
    no = pd.to_numeric(df["newbalance_orig"], errors="coerce")
    od = pd.to_numeric(df["oldbalance_dest"], errors="coerce")
    nd = pd.to_numeric(df["newbalance_dest"], errors="coerce")
    out["type"] = df["type"].astype("object")
    out["amount"] = amt
    out["log_amount"] = np.log1p(amt.clip(lower=0))
    out["hour_of_day"] = (pd.to_numeric(df["step"], errors="coerce") - 1) % 24
    out["dest_is_merchant"] = pd.to_numeric(df["dest_is_merchant"], errors="coerce")
    out["oldbalance_org"], out["newbalance_orig"] = oo, no
    out["oldbalance_dest"], out["newbalance_dest"] = od, nd
    out["orig_balance_error"] = oo - amt - no          # != 0 when ledger inconsistent
    out["dest_balance_error"] = od + amt - nd
    out["amount_to_orig_balance"] = amt / (oo + 1.0)
    out["drains_account"] = ((no == 0) & (oo > 0)).astype(float).where(oo.notna() & no.notna())
    return out[CATEGORICAL + NUMERIC]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric columns to [q_low, q_high] learned on the training data."""

    def __init__(self, q_low: float = 0.001, q_high: float = 0.999):
        self.q_low, self.q_high = q_low, q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.q_low, axis=0)
        self.hi_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names)


def build_preprocessor() -> Pipeline:
    num = Pipeline([
        ("winsor", Winsorizer()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
    return Pipeline([("derive", FunctionTransformer(derive_features)), ("columns", ct)])


def fit_preprocessor(train_df: pd.DataFrame) -> Pipeline:
    """Fit on TRAIN ONLY. Callers must use .transform() on val/test/inference."""
    return build_preprocessor().fit(train_df)


def transformed_feature_names(pre: Pipeline) -> list[str]:
    ct = pre.named_steps["columns"]
    names = list(NUMERIC)
    cats = ct.named_transformers_["cat"].named_steps["onehot"].categories_[0]
    return names + [f"type={c}" for c in cats]
