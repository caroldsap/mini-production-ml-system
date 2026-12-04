"""Batch vs online parity, artifact round-trip and CLI behaviour."""
import numpy as np
import pandas as pd

from src import config as C
from src import data_pipeline as dp
from src.serving import predict_batch
from src.serving.scorer import FraudScorer


def _unseen(n=300):
    te = dp.temporal_split(dp.load_transactions())[2]
    return te.drop(columns=["is_fraud"]).head(n)


def test_online_and_batch_scores_are_identical():
    s = FraudScorer()
    df = _unseen()
    batch = s.score_frame(df).fraud_probability.to_numpy()
    single = np.array([s.score_frame(df.iloc[[i]]).fraud_probability.iloc[0] for i in range(20)])
    assert np.allclose(batch[:20], single, atol=1e-9)


def test_artifacts_roundtrip_and_reproduce_test_metrics():
    import json
    meta = json.load(open(C.ARTIFACT_DIR / "metadata.json"))
    s = FraudScorer()
    te = dp.temporal_split(dp.load_transactions())[2]
    from sklearn.metrics import average_precision_score
    ap = average_precision_score(te.is_fraud, s.score_frame(te).fraud_probability)
    assert abs(ap - meta["metrics"]["hist_gradient_boosting"]["test"]["pr_auc"]) < 1e-6


def test_batch_cli_keeps_ids_and_rejects_bad_rows(tmp_path):
    df = _unseen(200).astype({"transaction_id": "string"})
    df.loc[3, "amount"] = -1            # invalid
    df.loc[5, "transaction_id"] = ""    # missing id
    df.loc[7, "type"] = "NEWTYPE"       # unseen -> scored, escalated
    df.loc[9, ["oldbalance_org", "newbalance_orig"]] = np.nan
    src, out, rej = tmp_path / "in.csv", tmp_path / "out.csv", tmp_path / "rej.csv"
    df.to_csv(src, index=False)
    summary = predict_batch.run(src, out, rej, chunksize=64)
    scored = pd.read_csv(out, dtype={"transaction_id": str})
    rejected = pd.read_csv(rej)
    assert summary["rows_in"] == 200 and summary["rows_scored"] == 198 and summary["rows_rejected"] == 2
    assert set(rejected.reject_reason) == {"invalid amount", "missing transaction_id"}
    assert scored.transaction_id.is_unique and df.transaction_id[7] in set(scored.transaction_id)
    assert scored.fraud_probability.between(0, 1).all()
    assert scored.set_index("transaction_id").loc[df.transaction_id[7], "decision"] in {"review", "block"}
