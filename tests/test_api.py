import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json["status"] == "ok" and r.json["model_loaded"] is True


def test_predict_ok_shape(client, good_payload):
    r = client.post("/predict", json=good_payload)
    assert r.status_code == 200
    j = r.json
    assert 0.0 <= j["fraud_probability"] <= 1.0
    assert j["decision"] in {"allow", "review", "block"} and j["scoring_mode"] == "model"
    assert j["transaction_id"] == "T-1"


@pytest.mark.parametrize("body,code", [
    ({"foo": 1}, 422), ({"transaction_id": "x", "step": 1, "type": "PAYMENT", "amount": -3}, 422),
])
def test_bad_payloads_get_clean_errors(client, body, code):
    r = client.post("/predict", json=body)
    assert r.status_code == code and r.json["error"] == "validation_error"


def test_malformed_json_is_400(client):
    assert client.post("/predict", data="{oops", content_type="application/json").status_code == 400


def test_unseen_type_is_escalated_not_allowed(client, good_payload):
    r = client.post("/predict", json={**good_payload, "type": "CRYPTO", "amount": 5.0,
                                      "oldbalance_org": 1000.0, "newbalance_orig": 995.0})
    assert r.status_code == 200 and r.json["decision"] in {"review", "block"}
    assert any("unseen" in w for w in r.json["warnings"])


def test_model_failure_degrades_to_heuristic(app, client, good_payload):
    orig = app.scorer.model.predict_proba
    app.scorer.model.predict_proba = lambda X: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        r = client.post("/predict", json=good_payload)
    finally:
        app.scorer.model.predict_proba = orig
    assert r.status_code == 200 and r.json["scoring_mode"] == "fallback"
    assert r.json["decision"] in {"allow", "review"}  # fallback never auto-blocks


def test_metrics_endpoint(client, good_payload):
    client.post("/predict", json=good_payload)
    m = client.get("/metrics").json
    assert m["requests"] >= 1 and "p99" in m["latency_ms"]
