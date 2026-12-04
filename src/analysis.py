"""Operating-point sensitivity: review capacity vs recall / cost.

    python -m src.analysis -> reports/policy_sensitivity.csv
Thresholds are always chosen on VALIDATION and then evaluated on TEST.
"""
import joblib
import pandas as pd

from src import config as C
from src import data_pipeline as dp
from src import evaluate as ev


def main():
    pre = joblib.load(C.ARTIFACT_DIR / "preprocessor.joblib"); model = joblib.load(C.ARTIFACT_DIR / "model.joblib")
    _, val, test = dp.temporal_split(dp.load_transactions())
    pv = model.predict_proba(pre.transform(val))[:, 1]; pt = model.predict_proba(pre.transform(test))[:, 1]
    rows = []
    for cap in (0.005, 0.01, 0.02, 0.05, 0.10):
        t = ev.pick_capacity_threshold(pv, cap)
        m = ev.compute_metrics(test.is_fraud.values, pt, t, test.amount.values)
        rows.append({"review_capacity_pct": 100 * cap, "threshold": round(t, 4),
                     "test_review_rate_pct": round(100 * (m["tp"] + m["fp"]) / len(test), 2),
                     "precision": round(m["precision"], 3), "recall": round(m["recall"], 3),
                     "test_cost_millions": round(m["cost"] / 1e6, 2)})
    # unconstrained cost-optimum for reference (FP cost = 25)
    t = ev.pick_cost_threshold(val.is_fraud.values, pv, val.amount.values)
    m = ev.compute_metrics(test.is_fraud.values, pt, t, test.amount.values)
    rows.append({"review_capacity_pct": "unconstrained cost-min", "threshold": round(t, 4),
                 "test_review_rate_pct": round(100 * (m["tp"] + m["fp"]) / len(test), 2),
                 "precision": round(m["precision"], 3), "recall": round(m["recall"], 3),
                 "test_cost_millions": round(m["cost"] / 1e6, 2)})
    out = pd.DataFrame(rows)
    out.to_csv(C.REPORT_DIR / "policy_sensitivity.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
