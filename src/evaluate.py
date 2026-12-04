"""Metric calculations and plots.

Metric justification (fraud, ~0.4% positives):
* Accuracy is meaningless (99.6% by predicting "legit").
* PR-AUC (average precision) is threshold-free and driven by the minority class.
* Recall @ Precision>=80%: ops view - how much fraud we catch while at most one in
  five alerts is a false alarm (analyst capacity).
* F1-macro at the operating threshold: balanced view of both classes.
* Cost: false negatives cost the transaction amount, false positives a fixed review cost.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from src import config as C


def pick_threshold(y, p, target_precision=C.TARGET_PRECISION) -> float:
    """Highest-recall threshold with precision >= target (computed on VALIDATION)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.flatnonzero(prec[:-1] >= target_precision)
    if ok.size == 0:  # fall back to best F1
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        return float(thr[int(np.argmax(f1))])
    best = ok[np.argmax(rec[:-1][ok])]
    return float(thr[best])


def pick_cost_threshold(y, p, amount, fp_cost=C.FP_COST) -> float:
    """Threshold minimising expected cost (FN = amount lost, FP = review cost) on VALIDATION."""
    cands = np.unique(np.quantile(p, np.linspace(0.50, 0.9999, 600)))
    costs = [cost(y, (p >= t).astype(int), amount, fp_cost) for t in cands]
    return float(cands[int(np.argmin(costs))])


def pick_capacity_threshold(p, rate=C.REVIEW_CAPACITY) -> float:
    """Score threshold that flags the top `rate` share of VALIDATION traffic for manual review."""
    return float(np.quantile(p, 1.0 - rate))


def recall_at_precision(y, p, target=C.TARGET_PRECISION) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target
    return float(rec[ok].max()) if ok.any() else 0.0


def cost(y, pred, amount, fp_cost=C.FP_COST) -> float:
    y, pred, amount = map(np.asarray, (y, pred, amount))
    fn = ((y == 1) & (pred == 0))
    fp = ((y == 0) & (pred == 1))
    return float(amount[fn].sum() + fp_cost * fp.sum())


def compute_metrics(y, p, threshold, amount) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_p80": recall_at_precision(y, p),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost": cost(y, pred, amount),
        "cost_no_model": cost(y, np.zeros_like(y), amount),
    }


def plot_pr_curves(y, scores: dict, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for name, p in scores.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})", lw=1.8)
    ax.axhline(np.mean(y), color="grey", ls=":", lw=1, label=f"prevalence={np.mean(y):.3%}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall curves (test, days 26-30)"); ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def plot_confusion(m: dict, path, title="Confusion matrix (test, operating threshold)"):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(np.log1p(cm), cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=10,
                color="white" if np.log1p(v) > np.log1p(cm).max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred legit", "pred fraud"]); ax.set_yticks([0, 1], ["legit", "fraud"])
    ax.set_title(title, fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)
