"""Empirical latency / throughput profiling.

    python -m src.serving.benchmark            # writes reports/benchmark.json + figure

Measures: (1) in-process single-row scoring, (2) HTTP /predict latency percentiles,
sequential and with 8 concurrent clients, (3) batch throughput in records/sec.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from src import config as C
from src import data_pipeline as dp
from src.serving import predict_batch
from src.serving.scorer import FraudScorer

PORT = 5077
URL = f"http://127.0.0.1:{PORT}"


def pct(a):
    a = np.asarray(a)
    return {"n": int(a.size), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "p99": round(float(np.percentile(a, 99)), 2),
            "max": round(float(a.max()), 2)}


def payloads(n, seed=0):
    df = dp.temporal_split(dp.load_transactions())[2].drop(columns=["is_fraud"]).sample(n, replace=True, random_state=seed)
    cols = [c for c in C.CANONICAL_COLUMNS]
    out = df[cols].to_dict("records")
    for r in out:
        r["dest_is_merchant"] = bool(r["dest_is_merchant"]); r["step"] = int(r["step"])
    return out


def in_process(scorer, rows, n=2000):
    lat = []
    for r in rows[:n]:
        f = pd.DataFrame([r])
        t = time.perf_counter(); scorer.score_frame(f); lat.append((time.perf_counter() - t) * 1000)
    return pct(lat)


def http_sequential(rows, n=3000):
    s = requests.Session(); lat = []
    t0 = time.perf_counter()
    for r in rows[:n]:
        t = time.perf_counter()
        resp = s.post(f"{URL}/predict", json=r); assert resp.status_code == 200
        lat.append((time.perf_counter() - t) * 1000)
    return pct(lat), n / (time.perf_counter() - t0), lat


def http_concurrent(rows, clients=8, per_client=400):
    lat, lock = [], threading.Lock()

    def worker(chunk):
        s = requests.Session(); mine = []
        for r in chunk:
            t = time.perf_counter(); resp = s.post(f"{URL}/predict", json=r); assert resp.status_code == 200
            mine.append((time.perf_counter() - t) * 1000)
        with lock:
            lat.extend(mine)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(clients) as ex:
        list(ex.map(worker, [rows[i * per_client:(i + 1) * per_client] for i in range(clients)]))
    return pct(lat), clients * per_client / (time.perf_counter() - t0)


def batch_throughput():
    te = dp.temporal_split(dp.load_transactions())[2].drop(columns=["is_fraud"])
    big = pd.concat([te] * 4, ignore_index=True)  # ~200k rows
    big["transaction_id"] = ["B%07d" % i for i in range(len(big))]
    res = {}
    with tempfile.TemporaryDirectory() as d:
        for n in (1_000, 10_000, 50_000, len(big)):
            src = f"{d}/in_{n}.csv"; big.head(n).to_csv(src, index=False)
            s = predict_batch.run(src, f"{d}/out_{n}.csv")
            res[str(n)] = {"records_per_sec_scoring": s["records_per_sec_scoring"],
                           "records_per_sec_end_to_end": s["records_per_sec_end_to_end"],
                           "seconds_total": s["seconds_total"]}
        # true CLI invocation (fresh interpreter: includes imports + artifact load)
        t = time.perf_counter()
        subprocess.run([sys.executable, "-m", "src.serving.predict_batch", "--input", f"{d}/in_{len(big)}.csv",
                        "--output", f"{d}/cli_out.csv"], check=True, capture_output=True, cwd=C.ROOT)
        res["cli_wall_seconds_200k"] = round(time.perf_counter() - t, 2)
    return res


def main():
    rows = payloads(4000)
    scorer = FraudScorer()
    result = {"machine": {"python": platform.python_version(), "cpus": os.cpu_count(), "platform": platform.platform()}}
    result["in_process_single_row_ms"] = in_process(scorer, rows)

    env = dict(os.environ, OMP_NUM_THREADS="1")
    srv = subprocess.Popen([sys.executable, "-m", "src.serving.app", "--port", str(PORT)], cwd=C.ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                if requests.get(f"{URL}/health", timeout=1).ok: break
            except requests.RequestException:
                time.sleep(0.2)
        for r in rows[:200]:
            requests.post(f"{URL}/predict", json=r)  # warm-up (not measured)
        seq, rps, lat = http_sequential(rows)
        result["http_sequential_ms"] = seq; result["http_sequential_rps"] = round(rps, 1)
        conc, rps_c = http_concurrent(rows)
        result["http_8_clients_ms"] = conc; result["http_8_clients_rps"] = round(rps_c, 1)
        result["server_side_ms"] = {k: v for k, v in requests.get(f"{URL}/metrics").json()["latency_ms"].items()}
    finally:
        srv.terminate(); srv.wait(timeout=10)
    result["batch"] = batch_throughput()
    with open(C.REPORT_DIR / "benchmark.json", "w") as f:
        json.dump(result, f, indent=2)

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.hist(lat, bins=60, color="#3b6ea5")
    for q, c in ((50, "green"), (95, "orange"), (99, "red")):
        ax.axvline(np.percentile(lat, q), color=c, ls="--", lw=1.2, label=f"p{q}={np.percentile(lat, q):.1f} ms")
    ax.set_xlabel("client-observed latency (ms)"); ax.set_ylabel("requests")
    ax.set_title("POST /predict latency, 3000 sequential requests", fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "latency_hist.png", dpi=170)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
