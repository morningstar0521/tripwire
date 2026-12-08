import numpy as np
import pytest

from fixtures.make_fixture import make
from training.prep import time_split
from training.train import PARAMS, prepare, train_lgbm, train_lr, load_lgbm, save_lgbm
from tripwire_features.build import build_features


@pytest.fixture(scope="module")
def windows():
    txn, ident = make()
    df = build_features(txn.merge(ident, on="TransactionID", how="left"))
    w, _ = time_split(df)
    return w


def test_params_fixed_seed_and_pr_auc_metric():
    assert PARAMS["seed"] == 42
    assert PARAMS["metric"] == "average_precision"


def test_prepare_uses_train_categories(windows):
    data = prepare(windows)
    assert data["features"] == data["X"]["val"].columns.tolist()
    for col, values in data["categories"].items():
        assert list(data["X"]["test"][col].cat.categories) == values


def test_lgbm_is_deterministic(windows):
    data = prepare(windows)
    a = train_lgbm(data)
    b = train_lgbm(data)
    np.testing.assert_array_equal(a["booster"].predict(data["X"]["test"]), b["booster"].predict(data["X"]["test"]))


def test_lgbm_early_stops_on_val(windows):
    data = prepare(windows)
    out = train_lgbm(data, num_boost_round=300, early_stopping_rounds=20)
    assert 1 <= out["best_iteration"] <= 300
    assert 0.0 <= out["val_pr_auc"] <= 1.0


def test_lgbm_save_load_roundtrip(windows, tmp_path):
    data = prepare(windows)
    out = train_lgbm(data)
    path = tmp_path / "model.txt"
    save_lgbm(out["booster"], path)
    again = load_lgbm(path)
    np.testing.assert_allclose(again.predict(data["X"]["test"]), out["booster"].predict(data["X"]["test"]), rtol=0, atol=1e-12)


def test_lr_baseline_outputs_probabilities(windows):
    data = prepare(windows)
    out = train_lr(data)
    p = out["model"].predict_proba(data["X"]["test"])[:, 1]
    assert p.shape == (len(data["X"]["test"]),)
    assert ((p >= 0) & (p <= 1)).all()
    assert 0.0 <= out["val_pr_auc"] <= 1.0


def test_ablation_changes_feature_set(windows):
    full = prepare(windows)
    no_vel = prepare(windows, drop_velocity=True)
    assert len(no_vel["features"]) < len(full["features"])
    assert not any(c.startswith("vel_") for c in no_vel["features"])


def test_seed_changes_model_and_is_recorded(windows):
    data = prepare(windows)
    a = train_lgbm(data, seed=42)
    b = train_lgbm(data, seed=7)
    assert a["seed"] == 42 and b["seed"] == 7
    assert not np.array_equal(a["booster"].predict(data["X"]["test"]), b["booster"].predict(data["X"]["test"]))
