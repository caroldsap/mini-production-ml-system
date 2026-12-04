"""Leak-free preprocessing + temporal split guarantees."""
import numpy as np

from src import config as C
from src import data_pipeline as dp
from src.features import derive_features, fit_preprocessor


def _small():
    df = dp.generate_synthetic(n=40_000, seed=1)
    return dp.temporal_split(df)


def test_split_is_strictly_temporal_and_disjoint():
    tr, va, te = _small()
    assert tr.step.max() <= C.TRAIN_END_STEP < va.step.min()
    assert va.step.max() <= C.VAL_END_STEP < te.step.min()
    assert set(tr.transaction_id).isdisjoint(va.transaction_id) and set(va.transaction_id).isdisjoint(te.transaction_id)


def test_scaler_and_imputer_statistics_come_from_train_only():
    tr, va, te = _small()
    pre = fit_preprocessor(tr)
    num = pre.named_steps["columns"].named_transformers_["num"]
    feats = derive_features(tr)
    lo, hi = num.named_steps["winsor"].lo_, num.named_steps["winsor"].hi_
    idx = list(feats.drop(columns="type").columns).index("amount")
    assert np.isclose(lo[idx], feats["amount"].quantile(0.001), rtol=1e-6)
    assert np.isclose(hi[idx], feats["amount"].quantile(0.999), rtol=1e-6)
    # the fitted scaler must differ from one that would have seen val+test
    pre_all = fit_preprocessor(tr._append(va)._append(te)) if hasattr(tr, "_append") else None
    if pre_all is not None:
        s_all = pre_all.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_
        s_tr = num.named_steps["scale"].mean_
        assert not np.allclose(s_all, s_tr)


def test_transform_does_not_refit_state():
    tr, va, _ = _small()
    pre = fit_preprocessor(tr)
    before = pre.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_.copy()
    pre.transform(va)
    after = pre.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_
    assert np.array_equal(before, after)


def test_unseen_category_and_missing_values_do_not_break_transform():
    tr, va, _ = _small()
    pre = fit_preprocessor(tr)
    odd = va.head(5).copy()
    odd["type"] = "CRYPTO"
    odd.loc[odd.index[:2], ["oldbalance_org", "newbalance_orig"]] = np.nan
    X = pre.transform(odd)
    assert np.isfinite(X).all()
