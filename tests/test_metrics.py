import numpy as np
import pytest

from training.metrics import fraud_amount_caught, recall_at_fpr, reliability_table, ranking_metrics


def test_recall_at_fpr_handmade():
    y = np.array([0] * 100 + [1] * 10)
    s = np.concatenate([np.linspace(0, 0.5, 100), np.linspace(0.45, 1.0, 10)])
    # 1 negative allowed at 1% FPR; positives above the top negative (0.5) are caught
    r = recall_at_fpr(y, s, 0.01)
    assert r == pytest.approx((s[100:] > s[99 - 1]).mean(), abs=0.11)
    assert 0 <= r <= 1


def test_recall_at_fpr_perfect_and_monotone():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert recall_at_fpr(y, s, 0.0) == 1.0
    rng = np.random.default_rng(0)
    y2 = (rng.random(2000) < 0.05).astype(int)
    s2 = rng.random(2000) + y2 * 0.3
    assert recall_at_fpr(y2, s2, 0.005) <= recall_at_fpr(y2, s2, 0.01) <= recall_at_fpr(y2, s2, 0.05)


def test_ranking_metrics_keys():
    y = np.array([0, 1, 0, 1, 0, 0])
    s = np.array([0.1, 0.9, 0.2, 0.7, 0.3, 0.8])
    m = ranking_metrics(y, s)
    assert set(m) == {"pr_auc", "roc_auc", "recall_at_1pct_fpr", "recall_at_0_5pct_fpr"}


def test_fraud_amount_caught():
    y = np.array([1, 1, 0, 1])
    amt = np.array([100.0, 50.0, 999.0, 50.0])
    flagged = np.array([True, False, True, True])
    assert fraud_amount_caught(y, amt, flagged) == pytest.approx(150 / 200)


def test_reliability_table_counts_and_means():
    p = np.array([0.05, 0.05, 0.15, 0.95])
    y = np.array([0, 1, 0, 1])
    t = reliability_table(y, p, bins=10)
    assert sum(b["count"] for b in t) == 4
    first = next(b for b in t if b["bin_low"] == 0.0)
    assert first["mean_predicted"] == pytest.approx(0.05)
    assert first["observed_rate"] == pytest.approx(0.5)


def test_out_of_train_range_mask():
    from training.metrics import out_of_train_range
    train = np.array([0.0, 3.0, np.nan, 13.0])
    test = np.array([5.0, 14.0, np.nan, 630.0, 13.0])
    assert out_of_train_range(train, test).tolist() == [False, True, False, True, False]
