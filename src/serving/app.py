"""Online scoring service (Flask + Pydantic).

    python -m src.serving.app --port 5055
    curl -s localhost:5055/health
    curl -s -X POST localhost:5055/predict -H 'Content-Type: application/json' -d @example.json
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import deque

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from pydantic import ValidationError

from src import config as C
from src.serving.schemas import TransactionRequest
from src.serving.scorer import FraudScorer

log = logging.getLogger("fraud.api")


def create_app(artifact_dir=C.ARTIFACT_DIR, scorer: FraudScorer | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # a transaction is < 1 KB; refuse junk early
    app.json.sort_keys = False
    scorer = scorer or FraudScorer(artifact_dir)
    stats = {"requests": 0, "ok": 0, "client_errors": 0, "server_errors": 0, "fallback": 0,
             "unseen_type": 0, "decisions": {"allow": 0, "review": 0, "block": 0}}
    lat = deque(maxlen=10_000)
    scores = deque(maxlen=10_000)
    app.scorer, app.stats = scorer, stats

    def _err(code: int, kind: str, detail=None):
        stats["client_errors" if code < 500 else "server_errors"] += 1
        return jsonify({"error": kind, "detail": detail}), code

    @app.get("/health")
    def health():
        ok = scorer.model_loaded
        body = {"status": "ok" if ok else "degraded", "model_loaded": ok,
                "model_version": scorer.version, "scoring_mode": "model" if ok else "fallback"}
        return jsonify(body), 200

    @app.get("/metrics")
    def metrics():
        a = np.asarray(lat) if lat else np.zeros(1)
        s = np.asarray(scores) if scores else np.zeros(1)
        return jsonify({**stats, "latency_ms": {"p50": float(np.percentile(a, 50)),
                                                "p95": float(np.percentile(a, 95)),
                                                "p99": float(np.percentile(a, 99)),
                                                "window": len(lat)},
                        "score_mean": float(s.mean()), "score_p99": float(np.percentile(s, 99))})

    @app.post("/predict")
    def predict():
        t0 = time.perf_counter()
        stats["requests"] += 1
        payload = request.get_json(silent=True)
        if payload is None:
            return _err(400, "invalid_json", "body must be a JSON object with Content-Type: application/json")
        try:
            tx = TransactionRequest.model_validate(payload)
        except ValidationError as e:
            detail = [{"field": ".".join(map(str, x["loc"])), "msg": x["msg"], "type": x["type"]}
                      for x in e.errors(include_url=False, include_context=False, include_input=False)]
            return _err(422, "validation_error", detail)
        row = tx.model_dump()
        try:
            warnings = scorer.row_warnings(row)
            frame = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in row.items()}])
            res = scorer.score_frame(frame).iloc[0]
        except Exception as exc:  # noqa: BLE001 - even the fallback failed
            log.exception("scoring unavailable")
            return _err(503, "scoring_unavailable", f"{type(exc).__name__}")
        ms = (time.perf_counter() - t0) * 1000
        lat.append(ms); scores.append(float(res.fraud_probability))
        stats["ok"] += 1; stats["decisions"][res.decision] += 1
        stats["fallback"] += int(res.scoring_mode == "fallback")
        stats["unseen_type"] += int(any(w.startswith("unseen") for w in warnings))
        if res.scoring_mode == "fallback":
            warnings.append("model unavailable: heuristic fallback used")
        log.info(json.dumps({"event": "predict", "tx": tx.transaction_id, "p": round(float(res.fraud_probability), 5),
                             "decision": res.decision, "mode": res.scoring_mode, "ms": round(ms, 2)}))
        return jsonify({"transaction_id": tx.transaction_id,
                        "fraud_probability": round(float(res.fraud_probability), 6),
                        "decision": res.decision, "scoring_mode": res.scoring_mode,
                        "model_version": scorer.version, "warnings": warnings,
                        "latency_ms": round(ms, 3)})

    @app.errorhandler(404)
    def _404(_): return _err(404, "not_found")

    @app.errorhandler(405)
    def _405(_): return _err(405, "method_not_allowed")

    @app.errorhandler(413)
    def _413(_): return _err(413, "payload_too_large")

    @app.errorhandler(500)
    def _500(_): return _err(500, "internal_error")

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5055)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    log.setLevel(logging.WARNING)  # set INFO to log every request
    create_app().run(host=a.host, port=a.port, threaded=True)
