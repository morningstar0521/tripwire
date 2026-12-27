"""Cost-threshold sensitivity: the same calibrated scores under a range of assumed review costs."""
import numpy as np
import pytest

from training import cost_sensitivity as cs
from training.threshold import ASSUMPTIONS, flag_for_review


def toy():
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.2, 0.1, 0.6, 0.01, 0.5])
    amt = np.array([100.0, 50.0, 30.0, 10.0, 500.0, 2.0])
    return y, p, amt


def test_row_matches_the_review_rule_and_counts_costs():
    y, p, amt = toy()
    row = cs.evaluate_costs(y, p, amt, c_review=5.0, c_fn=1.0)
    flagged = flag_for_review(p, amt, c_fn=1.0, c_review=5.0)
    assert row["reviews"] == int(flagged.sum())
    tp = int((flagged & (y == 1)).sum())
    assert row["recall"] == pytest.approx(tp / 3)
    assert row["precision"] == pytest.approx(tp / flagged.sum())
    missed = amt[(y == 1) & ~flagged].sum()
    assert row["cost"] == pytest.approx(missed * 1.0 + flagged.sum() * 5.0)
    assert row["cost_review_none"] == pytest.approx(amt[y == 1].sum())   # every fraud missed
    assert row["cost_review_all"] == pytest.approx(len(y) * 5.0)         # every transaction reviewed


def test_dearer_reviews_mean_fewer_reviews_and_never_more_recall():
    rng = np.random.default_rng(0)
    p = rng.beta(0.5, 8, 5000)
    y = (rng.random(5000) < p).astype(int)
    amt = rng.lognormal(4, 1, 5000)
    rows = cs.sweep(y, p, amt, c_reviews=[1, 2, 5, 10, 20, 50])
    rates = [r["review_rate"] for r in rows]
    recalls = [r["recall"] for r in rows]
    assert rates == sorted(rates, reverse=True) and recalls == sorted(recalls, reverse=True)
    for r in rows:   # the rule minimises expected cost, so it never loses to both trivial policies on average data
        assert r["cost"] <= max(r["cost_review_none"], r["cost_review_all"])


def test_default_sweep_contains_the_assumed_costs():
    assert ASSUMPTIONS["C_review"] in cs.DEFAULT_C_REVIEWS and ASSUMPTIONS["C_fn"] == 1.0


def test_report_on_the_fixture_model(processed_fixture_dir, fixture_model_dir, tmp_path):
    report = tmp_path / "cost_sensitivity.md"
    cs.main(["--processed", str(processed_fixture_dir), "--champion", str(fixture_model_dir), "--report", str(report)])
    text = report.read_text()
    assert "ASSUMPTION" in text and "| C_review |" in text
    assert text.count("\n| ") >= len(cs.DEFAULT_C_REVIEWS) + 1      # header + one row per cost
    assert "(current)" in text                                     # the assumed costs are marked
    assert "TransactionID" not in text                             # aggregates only, no rows
