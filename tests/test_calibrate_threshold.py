import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from training.calibrate import choose_method
from training.models import Calibrator
from training.threshold import ASSUMPTIONS, flag_for_review, threshold_for_amount


def miscalibrated(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p_true = rng.beta(0.5, 8, n)
    y = (rng.random(n) < p_true).astype(int)
    raw = np.sqrt(p_true)  # systematically too high
    return raw, y


def test_isotonic_improves_brier_on_held_out_half():
    raw, y = miscalibrated()
    cal = Calibrator("isotonic").fit(raw[:2000], y[:2000])
    assert brier_score_loss(y[2000:], cal.predict(raw[2000:])) < brier_score_loss(y[2000:], raw[2000:])


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibrated_output_is_probability_and_monotone(method):
    raw, y = miscalibrated()
    cal = Calibrator(method).fit(raw, y)
    grid = np.linspace(0, 1, 101)
    out = cal.predict(grid)
    assert ((out >= 0) & (out <= 1)).all()
    assert (np.diff(out) >= -1e-12).all()


def test_choose_method_uses_time_halves_of_cal_only():
    raw, y = miscalibrated()
    method, report = choose_method(raw, y)
    assert method in {"isotonic", "platt"}
    assert report["fit_rows"] == 2000 and report["eval_rows"] == 2000
    assert report["chosen"] == method
    assert report["brier_second_half"][method] == min(report["brier_second_half"].values())


def test_cost_rule_matches_closed_form():
    # flag if p * a * C_fn > (1 - p) * C_review  <=>  p > C_review / (C_review + a * C_fn)
    c_fn, c_rev = 1.0, 5.0
    for a in [1.0, 10.0, 100.0, 5000.0]:
        t = threshold_for_amount(a, c_fn=c_fn, c_review=c_rev)
        assert t == pytest.approx(c_rev / (c_rev + a * c_fn))
        assert not flag_for_review(np.array([t * 0.999]), np.array([a]), c_fn=c_fn, c_review=c_rev)[0]
        assert flag_for_review(np.array([t * 1.001]), np.array([a]), c_fn=c_fn, c_review=c_rev)[0]


def test_larger_amounts_get_lower_thresholds():
    ts = [threshold_for_amount(a) for a in [5, 50, 500]]
    assert ts[0] > ts[1] > ts[2]


def test_assumptions_are_labelled():
    assert ASSUMPTIONS["label"].startswith("ASSUMPTION")
    assert ASSUMPTIONS["C_fn"] == 1.0 and ASSUMPTIONS["C_review"] > 0
