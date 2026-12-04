"""Drift monitoring: PSI + Kolmogorov-Smirnov on features and model scores.

A reference snapshot is built from the TRAINING partition at train time and stored
in artifacts/drift_reference.json. In production the same functions run on a daily
window of scored traffic (see docs in README / report section 6).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config as C
from src.features import derive_features

NUMERIC_MONITORED = ["amount", "oldbalance_org", "newbalance_orig", "oldbalance_dest",
                     "newbalance_dest", "hour_of_day", "orig_balance_error", "amount_to_orig_balance"]
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_ALERT = 0.10
MISSING_ALERT = 0.05  # fraction of NaN in a monitored field


def _psi(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p, cur_p = np.clip(ref_p, EPS, None), np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def _bin_props(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    x = x[~np.isnan(x)]
    idx = np.searchsorted(edges, x, side="left")
    return np.bincount(idx, minlength=len(edges) + 1) / max(len(x), 1)


def build_reference(df: pd.DataFrame, scores: np.ndarray, n_sample: int = 5000, seed: int = C.SEED) -> dict:
    feats = derive_features(df)
    feats["score"] = scores
    rng = np.random.default_rng(seed)
    ref = {"numeric": {}, "categorical": {}, "n_rows": int(len(df))}
    for col in NUMERIC_MONITORED + ["score"]:
        x = feats[col].to_numpy(float)
        x = x[~np.isnan(x)]
        edges = np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9)))
        ref["numeric"][col] = {
            "edges": edges.tolist(), "props": _bin_props(x, edges).tolist(),
            "sample": rng.choice(x, size=min(n_sample, len(x)), replace=False).tolist(),
            "missing_rate": float(feats[col].isna().mean()),
        }
    vc = feats["type"].value_counts(normalize=True)
    ref["categorical"]["type"] = {k: float(v) for k, v in vc.items()}
    return ref


def save_reference(ref: dict, path=C.ARTIFACT_DIR / "drift_reference.json"):
    with open(path, "w") as f:
        json.dump(ref, f)


def load_reference(path=C.ARTIFACT_DIR / "drift_reference.json") -> dict:
    with open(path) as f:
        return json.load(f)


def _status(psi: float, ks: float | None = None) -> str:
    if psi >= PSI_ALERT or (ks is not None and ks >= KS_ALERT and psi >= PSI_WARN):
        return "ALERT"
    return "WARN" if psi >= PSI_WARN else "OK"


def drift_report(ref: dict, df: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Compare a production window against the training reference."""
    feats = derive_features(df)
    feats["score"] = scores
    rows = []
    for col, r in ref["numeric"].items():
        x = feats[col].to_numpy(float)
        edges = np.asarray(r["edges"])
        psi = _psi(np.asarray(r["props"]), _bin_props(x, edges))
        xs = x[~np.isnan(x)]
        ks = ks_2samp(r["sample"], xs) if len(xs) else None
        miss = float(np.isnan(x).mean())
        status = _status(psi, ks.statistic if ks else None)
        if miss - r["missing_rate"] >= MISSING_ALERT:
            status = "ALERT"
        rows.append({"feature": col, "psi": round(psi, 4),
                     "ks_stat": round(float(ks.statistic), 4) if ks else np.nan,
                     "missing_rate": round(miss, 4), "status": status})
    # categorical PSI with an explicit OTHER bucket for unseen categories
    ref_c = ref["categorical"]["type"]
    cats = sorted(set(ref_c) | set(feats["type"].dropna().unique()))
    cur = feats["type"].value_counts(normalize=True)
    ref_p = np.array([ref_c.get(c, 0.0) for c in cats])
    cur_p = np.array([float(cur.get(c, 0.0)) for c in cats])
    psi = _psi(ref_p, cur_p)
    unseen = sorted(set(cats) - set(ref_c))
    rows.append({"feature": "type" + (f" (unseen: {','.join(unseen)})" if unseen else ""),
                 "psi": round(psi, 4), "ks_stat": np.nan, "missing_rate": float(feats["type"].isna().mean()),
                 "status": "ALERT" if unseen else _status(psi)})
    return pd.DataFrame(rows)


def overall_status(rep: pd.DataFrame) -> str:
    if (rep.status == "ALERT").any():
        return "ALERT"
    return "WARN" if (rep.status == "WARN").any() else "OK"
