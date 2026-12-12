"""Fixture model: trained on the synthetic fixture only. Used by the compose smoke test and CI."""
import json

import lightgbm
import numpy as np
import pandas as pd
import sklearn

from training import fixture_model
from training.package import verify_manifest


def test_build_fixture_model(tmp_path):
    out = tmp_path / "fixture-model"
    fixture_model.build(out)

    verify_manifest(out)
    meta = json.loads((out / "train_meta.json").read_text())
    assert meta["versions"]["sklearn"] == sklearn.__version__
    assert meta["versions"]["lightgbm"] == lightgbm.__version__
    assert meta["versions"]["pandas"] == pd.__version__
    assert meta["versions"]["numpy"] == np.__version__
    assert "synthetic" in (out / "FIXTURE.txt").read_text().lower()
    # processed fixture data stays in a temp dir, never next to the model
    assert not list(out.rglob("*.parquet"))
    assert not (out / "lr.joblib").exists()
