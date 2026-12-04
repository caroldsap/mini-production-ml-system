"""Batch scoring CLI: unseen CSV in -> scored CSV (with record IDs) out.

    python -m src.serving.predict_batch --input new_tx.csv --output scored.csv [--rejects rejects.csv]

Required columns: transaction_id, type, amount. Optional: step, oldbalance_org,
newbalance_orig, oldbalance_dest, newbalance_dest, dest_is_merchant (missing -> imputed).
Invalid rows are written to the rejects file with a reason; they never crash the job.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.serving.scorer import CANONICAL_NUMERIC, FraudScorer

log = logging.getLogger("predict_batch")
REQUIRED = ["transaction_id", "type", "amount"]


def clean_chunk(chunk: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coerce types, split into (valid, rejected-with-reason)."""
    chunk = chunk.copy()
    for col in CANONICAL_NUMERIC:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce") if col in chunk else np.nan
    chunk["type"] = chunk["type"].astype("string").str.strip().str.upper()
    tid = chunk["transaction_id"].astype("string").str.strip()
    reason = pd.Series("", index=chunk.index)
    reason[tid.isna() | (tid == "")] = "missing transaction_id"
    reason[(reason == "") & chunk["type"].isna()] = "missing type"
    amt = chunk["amount"]
    reason[(reason == "") & (amt.isna() | ~np.isfinite(amt) | (amt < 0) | (amt > C.MAX_AMOUNT))] = "invalid amount"
    for col in ["oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]:
        chunk.loc[(chunk[col] < 0) | (chunk[col] > C.MAX_AMOUNT) | ~np.isfinite(chunk[col]), col] = np.nan
    chunk["transaction_id"] = tid
    bad = reason != ""
    rejected = chunk[bad].assign(reject_reason=reason[bad])
    return chunk[~bad], rejected


def run(input_path, output_path, rejects_path=None, chunksize=100_000, artifact_dir=C.ARTIFACT_DIR) -> dict:
    t0 = time.perf_counter()
    scorer = FraudScorer(artifact_dir)
    t_load = time.perf_counter() - t0
    header = pd.read_csv(input_path, nrows=0).columns
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise SystemExit(f"input is missing required columns: {missing}")
    out_path, first = Path(output_path), True
    n_in = n_ok = n_rej = n_fallback = 0
    t_score = 0.0
    counts = {"allow": 0, "review": 0, "block": 0}
    rej_path = Path(rejects_path) if rejects_path else out_path.with_suffix(".rejects.csv")
    rej_first = True
    for i, chunk in enumerate(pd.read_csv(input_path, chunksize=chunksize, dtype={"transaction_id": "string"})):
        valid, rejected = clean_chunk(chunk)
        n_in += len(chunk); n_rej += len(rejected)
        if len(rejected):
            rejected.to_csv(rej_path, mode="w" if rej_first else "a", header=rej_first, index=False)
            rej_first = False
        if len(valid):
            ts = time.perf_counter()
            res = scorer.score_frame(valid)
            t_score += time.perf_counter() - ts
            out = pd.concat([valid[["transaction_id"]], res.round({"fraud_probability": 6})], axis=1)
            out.to_csv(out_path, mode="w" if first else "a", header=first, index=False)
            first = False
            n_ok += len(valid); n_fallback += int((res.scoring_mode == "fallback").sum())
            for k, v in res.decision.value_counts().items():
                counts[k] += int(v)
        log.info("chunk %d: %d rows (%d scored, %d rejected)", i, len(chunk), len(valid), len(rejected))
    total = time.perf_counter() - t0
    summary = {"status": "ok" if n_fallback == 0 else "degraded", "rows_in": n_in, "rows_scored": n_ok,
               "rows_rejected": n_rej, "fallback_rows": n_fallback, "decisions": counts,
               "model_version": scorer.version, "seconds_load": round(t_load, 3),
               "seconds_scoring": round(t_score, 3), "seconds_total": round(total, 3),
               "records_per_sec_scoring": round(n_ok / t_score, 1) if t_score else None,
               "records_per_sec_end_to_end": round(n_ok / total, 1) if total else None}
    log.info("summary %s", json.dumps(summary))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--rejects")
    ap.add_argument("--chunksize", type=int, default=100_000)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", stream=sys.stderr)
    s = run(a.input, a.output, a.rejects, a.chunksize)
    print(json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
