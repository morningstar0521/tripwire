"""PSI on the reference bins written by training.package."""
import math

import numpy as np
import pytest

from monitoring import psi


NUM = {"kind": "numeric", "edges": [0.0], "proportions": [0.5, 0.5], "nan_proportion": 0.0}
CAT = {"kind": "categorical", "proportions": {"W": 0.6, "C": 0.3, "__other__": 0.1}, "nan_proportion": 0.0}


def test_identical_distribution_is_zero():
    assert psi.feature_psi(NUM, np.array([-1.0] * 50 + [1.0] * 50)) == pytest.approx(0.0, abs=1e-12)
    assert psi.feature_psi(CAT, ["W"] * 6 + ["C"] * 3 + ["X"]) == pytest.approx(0.0, abs=1e-12)


def test_known_value():
    # expected (0.5, 0.5) vs actual (0.9, 0.1): 0.4 ln(1.8) + 0.4 ln(5)
    got = psi.feature_psi(NUM, np.array([-1.0] * 90 + [1.0] * 10))
    assert got == pytest.approx(0.4 * math.log(1.8) + 0.4 * math.log(5), rel=1e-12)


def test_missing_values_have_their_own_bucket():
    ref = {**NUM, "proportions": [0.25, 0.25], "nan_proportion": 0.5}
    assert psi.feature_psi(ref, np.array([np.nan] * 50 + [-1.0] * 25 + [1.0] * 25)) == pytest.approx(0.0, abs=1e-12)
    assert psi.feature_psi(ref, np.array([-1.0] * 50 + [1.0] * 50)) > 0.2


def test_empty_bucket_is_finite():
    got = psi.feature_psi(NUM, np.array([1.0] * 100))
    assert math.isfinite(got) and got > 1.0


def test_unseen_category_counts_as_other_and_text_is_compared_as_str():
    assert psi.recent_vector(CAT, ["ZZZ", None, "W"]).tolist() == pytest.approx([1 / 3, 0.0, 1 / 3, 1 / 3])


def test_bands():
    assert [psi.band(x) for x in (0.05, 0.10, 0.19, 0.20, 0.5)] == [
        "normal", "monitor", "monitor", "retrain_review", "retrain_review"]
