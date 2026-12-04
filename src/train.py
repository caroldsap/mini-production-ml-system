"""Train baselines + gradient-boosted model, tune threshold, serialize artifacts.

Run:  python -m src.train
"""
from __future__ import annotations

import itertools
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src import config as C
from src import data_pipeline as dp
from src import evaluate as ev
from src import monitoring as mon
from src.baseline import HeuristicRule
from src.features import fit_preprocessor, transformed_feature_names

log = logging.getLogger("train")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    C.ARTIFACT_DIR.mkdir(exist_ok=True); C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    if not C.DATA_PATH.exists():
        log.info("dataset missing -> generating synthetic PaySim-like data")
        C.DATA_DIR.mkdir(exist_ok=True)
        dp.generate_synthetic().to_csv(C.DATA_PATH, index=False)

    df = dp.load_transactions()
    train, val, test = dp.temporal_split(df)
    splits = [dp.summarize_split(n, d) for n, d in [("train", train), ("val", val), ("test", test)]]
    log.info("splits: %s", splits)

    # ---- leak-free preprocessing: FIT ON TRAIN ONLY ----------------------------
    pre = fit_preprocessor(train)
    Xtr, Xva, Xte = (pre.transform(d) for d in (train, val, test))
    ytr, yva, yte = (d[C.TARGET].to_numpy() for d in (train, val, test))
    feat_names = transformed_feature_names(pre)

    # ---- baselines --------------------------------------------------------------
    rule = HeuristicRule().fit(train)
    p_rule_va, p_rule_te = rule.predict_proba(val), rule.predict_proba(test)

    logit = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    logit.fit(Xtr, ytr)
    p_lr_va, p_lr_te = logit.predict_proba(Xva)[:, 1], logit.predict_proba(Xte)[:, 1]

    # ---- gradient boosting with class-weighted loss, tuned on VALIDATION ---------
    # explicit positive-class weight (cost-sensitive loss) instead of oversampling
    grid = list(itertools.product([5, 20, 100], [7, 15], [1.0, 5.0, 10.0]))  # pos_weight, leaves, l2
    best = (-1, None, None)
    for pw, leaves, l2 in grid:
        m = HistGradientBoostingClassifier(
            learning_rate=0.1, max_leaf_nodes=leaves, min_samples_leaf=20, max_iter=150,
            l2_regularization=l2, class_weight={0: 1.0, 1: float(pw)}, early_stopping=False,
            random_state=C.SEED)
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        log.info("pos_weight=%d leaves=%d l2=%.0f  val PR-AUC=%.4f", pw, leaves, l2, ap)
        if ap > best[0]:
            best = (ap, (pw, leaves, l2), m)
    val_ap, hp, model = best
    p_gb_va, p_gb_te = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
    log.info("selected hyper-parameters pos_weight=%s leaves=%s l2=%s (val PR-AUC %.4f)", *hp, val_ap)

    # ---- operating thresholds picked on VALIDATION, evaluated on TEST --------------
    results = {}
    for name, (pv, pt) in {"heuristic_rule": (p_rule_va, p_rule_te),
                           "logistic_regression": (p_lr_va, p_lr_te),
                           "hist_gradient_boosting": (p_gb_va, p_gb_te)}.items():
        if name == "heuristic_rule":
            thr_cost = thr_p80 = 0.5
        else:
            thr_cost = ev.pick_capacity_threshold(pv)                            # "review" tier (2% analyst capacity)
            thr_p80 = ev.pick_threshold(yva, pv)                                 # "block" tier
        results[name] = {
            "val": ev.compute_metrics(yva, pv, thr_cost, val.amount.to_numpy()),
            "test": ev.compute_metrics(yte, pt, thr_cost, test.amount.to_numpy()),
            "test_precision_policy": ev.compute_metrics(yte, pt, thr_p80, test.amount.to_numpy()),
        }
        t, b = results[name]["test"], results[name]["test_precision_policy"]
        log.info("%-24s test PR-AUC=%.3f | capacity thr: P=%.3f R=%.3f F1m=%.3f cost=%.0f | P80 thr: P=%.3f R=%.3f",
                 name, t["pr_auc"], t["precision"], t["recall"], t["f1_macro"], t["cost"],
                 b["precision"], b["recall"])

    thr = results["hist_gradient_boosting"]["test"]["threshold"]
    thr_block = results["hist_gradient_boosting"]["test_precision_policy"]["threshold"]

    # ---- permutation importance on validation sample ------------------------------
    rng = np.random.default_rng(C.SEED)
    sel = rng.choice(len(Xva), size=min(20_000, len(Xva)), replace=False)
    pi = permutation_importance(model, Xva[sel], yva[sel], scoring="average_precision",
                                n_repeats=3, random_state=C.SEED, n_jobs=1)
    imp = (pd.DataFrame({"feature": feat_names, "importance": pi.importances_mean})
           .sort_values("importance", ascending=False).head(10))
    imp.to_csv(C.REPORT_DIR / "permutation_importance.csv", index=False)

    # ---- figures -------------------------------------------------------------------
    ev.plot_pr_curves(yte, {"heuristic rule": p_rule_te, "logistic (balanced)": p_lr_te,
                            "HistGradientBoosting": p_gb_te}, C.FIG_DIR / "pr_curves.png")
    ev.plot_confusion(results["hist_gradient_boosting"]["test"], C.FIG_DIR / "confusion.png", "Review tier (top-2% capacity threshold), test")
    ev.plot_confusion(results["hist_gradient_boosting"]["test_precision_policy"], C.FIG_DIR / "confusion_block.png", "Block tier (precision>=80% threshold), test")

    # ---- serialize -------------------------------------------------------------------
    joblib.dump(pre, C.ARTIFACT_DIR / "preprocessor.joblib", compress=3)
    joblib.dump(model, C.ARTIFACT_DIR / "model.joblib", compress=3)
    joblib.dump(logit, C.ARTIFACT_DIR / "baseline_logistic.joblib", compress=3)
    ref = mon.build_reference(train, model.predict_proba(Xtr)[:, 1])
    mon.save_reference(ref)
    meta = {
        "model_version": C.MODEL_VERSION, "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "threshold": thr, "threshold_block": thr_block, "target_precision": C.TARGET_PRECISION, "fp_cost": C.FP_COST,
        "hyperparameters": {"positive_class_weight": hp[0], "max_leaf_nodes": hp[1], "l2_regularization": hp[2], "learning_rate": 0.1, "max_iter": 150, "min_samples_leaf": 20},
        "train_window_steps": [1, C.TRAIN_END_STEP], "splits": splits,
        "heuristic_rule": rule.to_dict(), "known_types": C.KNOWN_TYPES,
        "winsor_bounds": dict(zip(["amount", "log_amount", "hour_of_day", "dest_is_merchant",
                                   "oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest",
                                   "orig_balance_error", "dest_balance_error", "amount_to_orig_balance",
                                   "drains_account"],
                                  zip(pre.named_steps["columns"].named_transformers_["num"].named_steps["winsor"].lo_.tolist(),
                                      pre.named_steps["columns"].named_transformers_["num"].named_steps["winsor"].hi_.tolist()))),
        "metrics": results,
    }
    with open(C.ARTIFACT_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(C.REPORT_DIR / "metrics.json", "w") as f:
        json.dump({"splits": splits, "metrics": results, "hyperparameters": meta["hyperparameters"],
                   "val_pr_auc_selected": val_ap}, f, indent=2)
    log.info("artifacts written to %s", C.ARTIFACT_DIR)


if __name__ == "__main__":
    main()
