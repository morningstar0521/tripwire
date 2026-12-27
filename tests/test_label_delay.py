"""Label-delay simulation: when does the recall rule fire if fraud labels mature late?"""
import numpy as np
import pytest

from monitoring import label_delay as ld
from monitoring.trigger import evaluate_recall

DAY = 86_400.0


def stream(n=4000, decay_at=0.5, seed=0):
    """Time-ordered decisions: recall 0.8 before decay_at (fraction of the window), 0.5 after."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 10 * DAY, n))
    y = (rng.random(n) < 0.1).astype(int)
    catch = np.where(t < decay_at * 10 * DAY, 0.8, 0.5)
    flagged = (y == 1) & (rng.random(n) < catch)
    return t, y, flagged


def test_matured_window_never_sees_a_label_before_it_matures():
    t, y, flagged = stream()
    delays = np.full(len(t), 2 * DAY)
    rows = ld.matured_decisions(t, y, flagged, delays, at=5 * DAY, window=100_000)
    assert len(rows) == int((t + delays <= 5 * DAY).sum())


def test_matured_window_keeps_the_most_recent_rows_like_the_live_rule():
    t, y, flagged = stream()
    delays = np.zeros(len(t))
    rows = ld.matured_decisions(t, y, flagged, delays, at=10 * DAY, window=500)
    assert len(rows) == 500
    last = np.argsort(t)[-500:]
    assert sum(lbl for _, lbl in rows) == int(y[last].sum())


def test_a_fixed_delay_shifts_the_first_firing_by_exactly_that_delay():
    t, y, flagged = stream()
    kw = dict(val_recall=0.8, window=800, min_positives=30, step=0.25 * DAY)
    fire0 = ld.first_fire(t, y, flagged, np.zeros(len(t)), **kw)
    fire3 = ld.first_fire(t, y, flagged, np.full(len(t), 3 * DAY), **kw)
    assert fire0 is not None and fire3 == pytest.approx(fire0 + 3 * DAY)


def test_no_firing_without_decay():
    t, y, _ = stream()
    flagged = y == 1                       # every fraud caught: recall 1.0, never below the 0.8 baseline
    assert ld.first_fire(t, y, flagged, np.zeros(len(t)), val_recall=0.8, window=800, min_positives=30,
                         step=0.25 * DAY) is None


def test_firing_uses_the_live_rule():
    t, y, flagged = stream()
    rows = ld.matured_decisions(t, y, flagged, np.zeros(len(t)), at=10 * DAY, window=800)
    assert ld.rule_fires(rows, val_recall=0.8, min_positives=30) == (
        evaluate_recall(rows, 0.8, None, 30).get("rule") is not None)


def test_delay_scenarios():
    rng = np.random.default_rng(1)
    is_fraud = np.ones(20_000, dtype=int)
    assert (ld.sample_delays("immediate", is_fraud, rng) == 0).all()
    assert (ld.sample_delays("fixed_7d", is_fraud, rng) == 7 * DAY).all()
    cb = ld.sample_delays("chargeback", is_fraud, rng)
    assert np.median(cb) == pytest.approx(30 * DAY, rel=0.05)
    mix = ld.sample_delays("mixed", is_fraud, rng)
    assert np.mean(mix < 7 * DAY) == pytest.approx(0.30, abs=0.03)
    assert set(ld.SCENARIOS) == {"immediate", "fixed_7d", "chargeback", "mixed"}


def test_report_on_the_fixture_model(processed_fixture_dir, fixture_model_dir, tmp_path):
    report = tmp_path / "label_delay.md"
    ld.main(["--processed", str(processed_fixture_dir), "--champion", str(fixture_model_dir), "--report", str(report),
             "--window", "60", "--min-positives", "2", "--seeds", "2"])
    text = report.read_text()
    assert "SIMULATION" in text and "| Scenario |" in text
    for name in ld.SCENARIOS:
        assert f"| {name} |" in text
    assert "TransactionID" not in text
