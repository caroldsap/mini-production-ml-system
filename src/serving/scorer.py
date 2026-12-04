"""Artifact loading and (vectorised) scoring with graceful degradation.

Used by both the online API and the batch CLI so the two paths cannot diverge.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.baseline import HeuristicRule

log = logging.getLogger("fraud.scorer")

CANONICAL_NUMERIC = ["step", "amount", "oldbalance_org", "newbalance_orig",
                     "oldbalance_dest", "newbalance_dest", "dest_is_merchant"]


class FraudScorer:
    def __init__(self, artifact_dir: Path | str = C.ARTIFACT_DIR):
        self.dir = Path(artifact_dir)
        self.model = self.pre = None
        self.model_error: str | None = None
        with open(self.dir / "metadata.json") as f:      # metadata + rule are tiny & always needed
            self.meta = json.load(f)
        self.rule = HeuristicRule.from_dict(self.meta["heuristic_rule"])
        self.version = self.meta["model_version"]
        self.t_review = float(self.meta["threshold"])
        self.t_block = float(self.meta["threshold_block"])
        try:
            self.pre = joblib.load(self.dir / "preprocessor.joblib")
            self.model = joblib.load(self.dir / "model.joblib")
        except Exception as exc:  # noqa: BLE001 - degrade to heuristic instead of crashing
            self.model_error = f"{type(exc).__name__}: {exc}"
            log.error("model artifacts failed to load; fallback-only mode: %s", self.model_error)

    @property
    def model_loaded(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------
    def _decide(self, p: np.ndarray) -> np.ndarray:
        return np.where(p >= self.t_block, "block", np.where(p >= self.t_review, "review", "allow"))

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring. Never raises for model errors: falls back to the heuristic.

        Fail-safe policy: a transaction type never seen in training cannot be trusted to
        the model (it would be scored as an all-zero one-hot), so 'allow' is escalated to 'review'.
        """
        res = self._score_frame(df)
        unseen = (~df["type"].isin(self.meta["known_types"])).to_numpy()
        if unseen.any():
            res.loc[unseen & (res.decision.to_numpy() == "allow"), "decision"] = "review"
        return res

    def _score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            if not self.model_loaded:
                raise RuntimeError(self.model_error or "model not loaded")
            p = self.model.predict_proba(self.pre.transform(df))[:, 1]
            if not np.isfinite(p).all():
                raise FloatingPointError("non-finite model output")
            return pd.DataFrame({"fraud_probability": p, "decision": self._decide(p),
                                 "scoring_mode": "model"}, index=df.index)
        except Exception as exc:  # noqa: BLE001
            log.warning("model scoring failed (%s: %s) -> heuristic fallback", type(exc).__name__, exc)
            p = self.rule.predict_proba(df)
            decision = np.where(self.rule.flags(df), "review", "allow")  # fallback never auto-blocks
            return pd.DataFrame({"fraud_probability": p, "decision": decision,
                                 "scoring_mode": "fallback"}, index=df.index)

    # ------------------------------------------------------------------
    def row_warnings(self, row: dict) -> list[str]:
        """Human-readable data-quality notes for a single request."""
        w = []
        if row["type"] not in self.meta["known_types"]:
            w.append(f"unseen transaction type '{row['type']}' (not in training; escalated to manual review)")
        missing = [k for k in ("oldbalance_org", "newbalance_orig", "oldbalance_dest",
                               "newbalance_dest", "dest_is_merchant") if row.get(k) is None]
        if missing:
            w.append("missing fields imputed with training medians: " + ",".join(missing))
        hi = self.meta["winsor_bounds"]
        for k in ("amount", "oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest"):
            v = row.get(k)
            if v is not None and v > hi[k][1]:
                w.append(f"{k} above training p99.9 ({hi[k][1]:.0f}); clipped before scoring")
        return w
