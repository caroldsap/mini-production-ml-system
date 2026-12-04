"""Robustness / edge-case evaluation of the online path -> reports/robustness.json

    python -m src.robustness
"""
from __future__ import annotations

import json
import logging

from src import config as C
from src.serving.app import create_app
from src.serving.scorer import FraudScorer

BASE = {"transaction_id": "T-edge", "step": 610, "type": "TRANSFER", "amount": 250000.0,
        "oldbalance_org": 250000.0, "newbalance_orig": 0.0, "oldbalance_dest": 0.0,
        "newbalance_dest": 250000.0, "dest_is_merchant": False}


def run() -> list[dict]:
    logging.disable(logging.CRITICAL)
    app = create_app(); c = app.test_client()
    rows = []

    def rec(name, resp, expect):
        j = resp.get_json()
        rows.append({"case": name, "http": resp.status_code, "expected": expect,
                     "passed": resp.status_code == expect,
                     "decision": j.get("decision"), "p": j.get("fraud_probability"),
                     "mode": j.get("scoring_mode"),
                     "note": ("; ".join(j["warnings"])[:110] if j.get("warnings") else
                              (j["error"] if "error" in j else ""))})

    def post(**over):
        d = {**BASE, **over}
        return c.post("/predict", json=d)

    rec("valid, all fields", post(), 200)
    rec("all 4 balance fields null", post(oldbalance_org=None, newbalance_orig=None,
                                          oldbalance_dest=None, newbalance_dest=None, dest_is_merchant=None), 200)
    rec("optional fields omitted", c.post("/predict", json={k: BASE[k] for k in
                                                           ("transaction_id", "step", "type", "amount")}), 200)
    rec("unseen type 'CRYPTO'", post(type="CRYPTO"), 200)
    rec("lower-case type 'transfer'", post(type="transfer"), 200)
    rec("extreme outlier amount 9e12", post(amount=9e12, oldbalance_org=9e12), 200)
    rec("amount above hard cap 1e14", post(amount=1e14), 422)
    rec("negative amount", post(amount=-10), 422)
    rec("amount = string 'abc'", post(amount="abc"), 422)
    rec("amount = NaN literal", c.post("/predict", data='{"transaction_id":"x","step":1,"type":"PAYMENT","amount":NaN}',
                                       content_type="application/json"), 422)
    rec("missing required 'amount'", c.post("/predict", json={k: v for k, v in BASE.items() if k != "amount"}), 422)
    rec("unknown extra field", post(foo=1), 422)
    rec("step = 0", post(step=0), 422)
    rec("empty transaction_id", post(transaction_id=""), 422)
    rec("JSON array instead of object", c.post("/predict", json=[BASE]), 422)
    rec("malformed JSON body", c.post("/predict", data="{not json", content_type="application/json"), 400)
    rec("no Content-Type / plain text", c.post("/predict", data="hello"), 400)
    rec("oversize body (>16 KB)", c.post("/predict", json={**BASE, "transaction_id": "x" * 20000}), 413)
    rec("GET on /predict", c.get("/predict"), 405)
    rec("unknown route", c.get("/nope"), 404)

    # --- model failure -> heuristic fallback --------------------------------------
    scorer = app.scorer
    orig = scorer.model.predict_proba
    scorer.model.predict_proba = lambda X: (_ for _ in ()).throw(RuntimeError("injected failure"))
    rec("INJECTED model exception (rule hit)", post(), 200)
    rec("INJECTED model exception (benign tx)", post(type="PAYMENT", amount=50.0, oldbalance_org=900.0,
                                                    newbalance_orig=850.0, oldbalance_dest=0.0, newbalance_dest=0.0,
                                                    dest_is_merchant=True), 200)
    scorer.model.predict_proba = orig

    # --- model artifacts missing at start-up ----------------------------------------
    import shutil, tempfile
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(C.ARTIFACT_DIR / "metadata.json", d)
        app2 = create_app(artifact_dir=d); c2 = app2.test_client()
        h = c2.get("/health").get_json()
        resp = c2.post("/predict", json=BASE)
        rec(f"model artifacts missing; /health={h['status']}", resp, 200)
    logging.disable(logging.NOTSET)
    with open(C.REPORT_DIR / "robustness.json", "w") as f:
        json.dump(rows, f, indent=2)
    return rows


if __name__ == "__main__":
    out = run()
    for r in out:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['http']}  {r['case']:<48} {r['decision']} {r['mode']} {r['note']}")
    print(f"{sum(r['passed'] for r in out)}/{len(out)} passed")
