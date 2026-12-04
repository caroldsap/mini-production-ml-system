"""Drift monitoring demo: compare production-like windows to the training reference.

    python -m src.drift_demo   -> reports/drift_report.json, reports/figures/drift_psi.png
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import data_pipeline as dp
from src import monitoring as mon


def shocked(df: pd.DataFrame, seed=7) -> pd.DataFrame:
    """Synthetic incident: inflation (x2 amounts), new product type, upstream feed drops balances."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["amount"] *= 2.0
    d.loc[rng.random(len(d)) < 0.05, "type"] = "CRYPTO"
    drop = rng.random(len(d)) < 0.20
    d.loc[drop, ["oldbalance_org", "newbalance_orig"]] = np.nan
    return d


def main():
    pre = joblib.load(C.ARTIFACT_DIR / "preprocessor.joblib"); model = joblib.load(C.ARTIFACT_DIR / "model.joblib")
    ref = mon.load_reference()
    _, val, test = dp.temporal_split(dp.load_transactions())
    windows = {"validation (days 22-25)": val, "test (days 26-30)": test, "injected incident": shocked(test)}
    out, frames = {}, {}
    for name, w in windows.items():
        scores = model.predict_proba(pre.transform(w))[:, 1]
        rep = mon.drift_report(ref, w, scores)
        frames[name] = rep
        out[name] = {"overall": mon.overall_status(rep), "features": rep.to_dict("records"),
                     "mean_score": float(scores.mean()),
                     "review_rate": float((scores >= json.load(open(C.ARTIFACT_DIR / "metadata.json"))["threshold"]).mean())}
        print(f"\n== {name}: {out[name]['overall']}  review_rate={out[name]['review_rate']:.3%}")
        print(rep.to_string(index=False))
    with open(C.REPORT_DIR / "drift_report.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    feats = [r["feature"] for r in frames["test (days 26-30)"].to_dict("records")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); w = 0.27
    for i, (name, rep) in enumerate(frames.items()):
        ax.bar(np.arange(len(rep)) + (i - 1) * w, rep.psi.clip(upper=2.0), w, label=name)
    ax.axhline(mon.PSI_WARN, color="orange", ls="--", lw=1); ax.axhline(mon.PSI_ALERT, color="red", ls="--", lw=1)
    ax.text(-0.45, mon.PSI_WARN + 0.03, "warn 0.10", fontsize=7, color="orange", ha="left")
    ax.text(-0.45, mon.PSI_ALERT + 0.03, "alert 0.25", fontsize=7, color="red", ha="left")
    ax.set_xticks(range(len(feats)), [f.split(" ")[0] for f in feats], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("PSI vs training (clipped at 2)"); ax.set_title("Feature drift against training reference", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(C.FIG_DIR / "drift_psi.png", dpi=170)


if __name__ == "__main__":
    main()
