# Mini Production ML System - Real-time Transaction Fraud Detection

BITS Pilani WILP - ML Model Engineering, Graded Assignment 1 (Option B).
End-to-end: leak-free temporal split -> preprocessing pipeline -> baselines + gradient boosting
-> serialized artifacts -> Flask REST API **and** batch CLI -> latency/throughput profiling -> drift monitoring.

## Quick start (Python 3.13; any 3.11+ should work)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_pipeline          # writes data/transactions.csv (synthetic, PaySim schema)
#   or, with the real Kaggle PaySim file:  python -m src.data_pipeline --paysim PS_20174392719_1491204439457_log.csv
python -m src.train                  # trains, tunes, writes artifacts/ + reports/
python -m pytest -q                  # 27 tests (schemas, leakage, API, batch, parity)
```

## Online path (Flask)

```bash
OMP_NUM_THREADS=1 python -m src.serving.app --port 5055
curl -s localhost:5055/health
curl -s -X POST localhost:5055/predict -H 'Content-Type: application/json' -d '{
  "transaction_id":"T1","step":610,"type":"TRANSFER","amount":250000,
  "oldbalance_org":250000,"newbalance_orig":0,"oldbalance_dest":0,"newbalance_dest":250000,
  "dest_is_merchant":false}'
curl -s localhost:5055/metrics       # request counts, p50/p95/p99, fallback count, decisions
```

Response: `fraud_probability`, `decision` (`allow` | `review` | `block`), `scoring_mode`
(`model` | `fallback`), `model_version`, `warnings`, `latency_ms`. Malformed input -> `422`
(field-level errors) / `400` (bad JSON) / `413` (> 16 KB). Missing optional balances are imputed
and reported in `warnings`; unseen transaction types are escalated to `review`.

## Batch path (CLI)

```bash
python -m src.serving.predict_batch --input new_transactions.csv --output scored.csv
# required columns: transaction_id,type,amount ; optional: step,oldbalance_org,newbalance_orig,
#                   oldbalance_dest,newbalance_dest,dest_is_merchant
# invalid rows -> scored.rejects.csv with reject_reason ; progress + summary JSON logged to stderr
```

## Profiling, robustness, drift

```bash
python -m src.serving.benchmark   # reports/benchmark.json + figures/latency_hist.png
python -m src.robustness          # 23 edge cases through the API -> reports/robustness.json
python -m src.drift_demo          # PSI / KS vs training reference -> reports/drift_report.json
python -m src.analysis            # review-capacity sensitivity -> reports/policy_sensitivity.csv
python report/build_report.py --repo-url https://github.com/<you>/mini-production-ml-system
```

## Layout

```
src/config.py            cut-offs, thresholds policy, paths
src/data_pipeline.py     synthetic PaySim-like generator, PaySim loader, temporal split
src/features.py          stateless feature derivation + fitted Pipeline (winsorise/impute/scale/one-hot)
src/baseline.py          heuristic rule = baseline AND production fallback
src/train.py             fit on train only, tune on val, pick thresholds on val, serialize
src/evaluate.py          PR-AUC, Recall@Precision, F1-macro, cost, plots
src/monitoring.py        PSI + KS drift against artifacts/drift_reference.json
src/serving/             app.py (Flask), schemas.py (Pydantic), scorer.py, predict_batch.py, benchmark.py
tests/                   schema, leakage, API, batch/online parity
artifacts/               preprocessor.joblib, model.joblib, baseline_logistic.joblib, metadata.json, drift_reference.json
```

## Notes

* The dataset is **synthetic** with the PaySim column schema (`src/data_pipeline.py`); the real PaySim CSV
  drops in via `--paysim`. Absolute metrics will differ on real data.
* Decision policy: `block` if p >= precision-80% threshold, `review` if p >= threshold flagging the
  top 2% of validation traffic (analyst capacity), else `allow`. Both thresholds are chosen on validation.
* Production serving should run several worker processes behind a real WSGI server (e.g. gunicorn);
  the bundled `app.run` is the Flask development server used for the benchmark.
