"""Ingestion, synthetic data generation and leak-free temporal splitting.

The generator mimics the schema of the public PaySim dataset (Kaggle
"Synthetic Financial Datasets For Fraud Detection"). If you have the real
PaySim CSV, pass it with ``--paysim path/to/PS_...csv`` and the rest of the
system runs unchanged.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src import config as C

log = logging.getLogger(__name__)

_TYPES = np.array(C.KNOWN_TYPES)
_TYPE_P = np.array([0.34, 0.22, 0.35, 0.08, 0.01])
_AMT_PARAMS = {  # lognormal (mu, sigma) of legitimate amounts per type
    "PAYMENT": (7.8, 1.0), "CASH_IN": (11.8, 0.9), "CASH_OUT": (11.8, 0.9),
    "TRANSFER": (12.6, 1.0), "DEBIT": (6.5, 1.0),
}
_HOUR_W = np.array([1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 4, 3, 2, 1], float)
_HOUR_W /= _HOUR_W.sum()


def generate_synthetic(n: int = 300_000, seed: int = C.SEED, n_steps: int = 720) -> pd.DataFrame:
    """PaySim-like transactions with ~0.5% fraud, label noise-free but overlapping classes.

    Hard cases included on purpose: legitimate full-balance withdrawals (look like
    account takeover), "stealth" frauds with legit-sized amounts, stale balance
    fields, and a late-period shift in fraud behaviour (steps > 600).
    """
    rng = np.random.default_rng(seed)
    hour = rng.choice(24, n, p=_HOUR_W)
    day = rng.integers(0, n_steps // 24, n)
    step = day * 24 + hour + 1
    typ = rng.choice(_TYPES, n, p=_TYPE_P)

    amount = np.empty(n)
    for t, (mu, sg) in _AMT_PARAMS.items():
        m = typ == t
        amount[m] = rng.lognormal(mu, sg, m.sum())

    debit = np.isin(typ, ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"])
    old_org = np.where(
        rng.random(n) < 0.8,
        amount * (1 + rng.lognormal(0, 1.0, n)),
        amount * rng.uniform(0.3, 1.0, n),
    )
    old_org[~debit] = rng.lognormal(10.0, 2.0, (~debit).sum())
    old_org[rng.random(n) < 0.05] = 0.0
    new_org = np.where(debit, np.maximum(old_org - amount, 0.0), old_org + amount)

    merchant = np.isin(typ, ["PAYMENT", "DEBIT"])
    old_dest = np.where(rng.random(n) < 0.35, 0.0, rng.lognormal(11.0, 1.8, n))
    old_dest[merchant] = 0.0
    new_dest = np.where(np.isin(typ, ["TRANSFER", "CASH_OUT"]), old_dest + amount,
                        np.maximum(old_dest - amount, 0.0))
    new_dest[merchant] = 0.0

    # --- legitimate hard negatives: full-balance withdrawals -------------
    risky = np.isin(typ, C.RISKY_TYPES)
    hard = risky & (rng.random(n) < 0.02)
    old_org[hard] = amount[hard]
    new_org[hard] = 0.0

    # --- fraud injection (only TRANSFER / CASH_OUT) ------------------------
    night = hour < 6
    p_fraud = 0.0095 * np.where(night, 2.5, 0.8)
    fraud = risky & (rng.random(n) < p_fraud)
    late = step > 600  # behavioural shift in the test period
    idx = np.flatnonzero(fraud)
    stealth = rng.random(idx.size) < 0.25
    drain_full = rng.random(idx.size) < np.where(late[idx], 0.6, 0.75)

    f_old = rng.lognormal(12.3, 1.0, idx.size) * np.where(late[idx], 1.35, 1.0)
    f_amt = f_old * np.where(drain_full, 1.0, rng.uniform(0.6, 0.99, idx.size))
    # stealth frauds: legit-sized amounts with partial drain
    legit_like = amount[idx]
    f_amt = np.where(stealth, legit_like, f_amt)
    f_old = np.where(stealth, legit_like / rng.uniform(0.2, 0.8, idx.size), f_old)
    amount[idx] = f_amt
    old_org[idx] = f_old
    new_org[idx] = np.maximum(f_old - f_amt, 0.0)
    old_dest[idx] = np.where(rng.random(idx.size) < 0.65, 0.0, rng.lognormal(10.0, 1.5, idx.size))
    cash_out_f = typ[idx] == "CASH_OUT"
    new_dest[idx] = np.where(cash_out_f & (rng.random(idx.size) < 0.5), 0.0, old_dest[idx] + f_amt)

    # --- stale balance fields (data-quality noise) -------------------------
    stale_o = rng.random(n) < 0.04
    new_org[stale_o & debit] = old_org[stale_o & debit]
    stale_d = rng.random(n) < 0.06
    new_dest[stale_d & ~merchant] = old_dest[stale_d & ~merchant]

    df = pd.DataFrame({
        "step": step, "type": typ, "amount": amount.round(2),
        "oldbalance_org": old_org.round(2), "newbalance_orig": new_org.round(2),
        "oldbalance_dest": old_dest.round(2), "newbalance_dest": new_dest.round(2),
        "dest_is_merchant": merchant.astype(int), "is_fraud": fraud.astype(int),
    }).sort_values("step", kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", ["T%07d" % i for i in range(len(df))])
    return df


def load_paysim(path: str) -> pd.DataFrame:
    """Map the real PaySim CSV onto the canonical schema."""
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "transaction_id": ["T%07d" % i for i in range(len(raw))],
        "step": raw["step"], "type": raw["type"], "amount": raw["amount"],
        "oldbalance_org": raw["oldbalanceOrg"], "newbalance_orig": raw["newbalanceOrig"],
        "oldbalance_dest": raw["oldbalanceDest"], "newbalance_dest": raw["newbalanceDest"],
        "dest_is_merchant": raw["nameDest"].astype(str).str.startswith("M").astype(int),
        "is_fraud": raw["isFraud"],
    })
    return df.sort_values("step", kind="stable").reset_index(drop=True)


def load_transactions(path=C.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(C.CANONICAL_COLUMNS + [C.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"dataset missing columns: {sorted(missing)}")
    return df


def temporal_split(df: pd.DataFrame, train_end=C.TRAIN_END_STEP, val_end=C.VAL_END_STEP):
    """Strict time-cutoff split: train < val < test, no shuffling, no overlap."""
    train = df[df.step <= train_end]
    val = df[(df.step > train_end) & (df.step <= val_end)]
    test = df[df.step > val_end]
    assert train.step.max() < val.step.min() and val.step.max() < test.step.min()
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def summarize_split(name: str, d: pd.DataFrame) -> dict:
    return {"split": name, "rows": len(d), "frauds": int(d[C.TARGET].sum()),
            "fraud_rate_pct": round(float(100 * d[C.TARGET].mean()), 3),
            "steps": f"{d.step.min()}-{d.step.max()}"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paysim", help="path to real PaySim CSV (optional)")
    ap.add_argument("--rows", type=int, default=300_000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = load_paysim(a.paysim) if a.paysim else generate_synthetic(a.rows)
    C.DATA_DIR.mkdir(exist_ok=True)
    data.to_csv(C.DATA_PATH, index=False)
    log.info("wrote %s rows to %s (fraud rate %.3f%%)", len(data), C.DATA_PATH, 100 * data.is_fraud.mean())
