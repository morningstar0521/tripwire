
import numpy as np
import pandas as pd
import pytest

from training.package import (MANIFEST_FILES, ManifestError, bin_index, numeric_reference, categorical_reference,
                              verify_manifest, write_manifest)


def test_numeric_reference_bins_and_proportions():
    rng = np.random.default_rng(0)
    x = pd.Series(np.where(rng.random(1000) < 0.2, np.nan, rng.gamma(2, 50, 1000)))
    ref = numeric_reference(x, bins=10)
    assert ref["kind"] == "numeric"
    assert all(a < b for a, b in zip(ref["edges"], ref["edges"][1:]))
    assert sum(ref["proportions"]) + ref["nan_proportion"] == pytest.approx(1.0)
    assert ref["nan_proportion"] == pytest.approx(x.isna().mean())


def test_numeric_reference_with_few_distinct_values():
    ref = numeric_reference(pd.Series([0.0] * 50 + [1.0] * 50), bins=10)
    assert sum(ref["proportions"]) == pytest.approx(1.0)


def test_bin_index_covers_out_of_range_values():
    edges = [1.0, 2.0, 3.0]  # inner edges -> 4 bins
    # right-closed bins: (-inf, 1], (1, 2], (2, 3], (3, inf)
    assert bin_index(np.array([-5.0, 1.0, 1.5, 2.5, 99.0]), edges).tolist() == [0, 0, 1, 2, 3]


def test_categorical_reference():
    s = pd.Series(["W", "W", "C", None, "H"])
    ref = categorical_reference(s, top=2)
    assert ref["kind"] == "categorical"
    assert set(ref["proportions"]) == {"W", "C", "__other__"} or set(ref["proportions"]) == {"W", "H", "__other__"}
    assert sum(ref["proportions"].values()) + ref["nan_proportion"] == pytest.approx(1.0)


def _write_artifacts(d):
    for name in MANIFEST_FILES:
        (d / name).write_text(f"content of {name}")


def test_manifest_roundtrip(tmp_path):
    _write_artifacts(tmp_path)
    write_manifest(tmp_path)
    verify_manifest(tmp_path)  # does not raise


def test_manifest_detects_tampering(tmp_path):
    _write_artifacts(tmp_path)
    write_manifest(tmp_path)
    (tmp_path / "model.txt").write_text("changed")
    with pytest.raises(ManifestError, match="model.txt"):
        verify_manifest(tmp_path)


def test_manifest_detects_missing_file(tmp_path):
    _write_artifacts(tmp_path)
    write_manifest(tmp_path)
    (tmp_path / "calibrator.joblib").unlink()
    with pytest.raises(ManifestError, match="calibrator.joblib"):
        verify_manifest(tmp_path)


def test_manifest_required(tmp_path):
    _write_artifacts(tmp_path)
    with pytest.raises(ManifestError, match="MANIFEST"):
        verify_manifest(tmp_path)
