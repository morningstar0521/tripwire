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


def test_fixture_challenger_drops_identity_features(tmp_path, fixture_model_dir):
    out = fixture_model.build(tmp_path / "fixture-challenger", drop_identity=True)
    verify_manifest(out)
    champ = json.loads((fixture_model_dir / "train_meta.json").read_text())["features"]
    chal = json.loads((out / "train_meta.json").read_text())["features"]
    assert set(chal) < set(champ)
    assert not any(f.startswith("id_") or f in {"DeviceType", "DeviceInfo"} for f in chal)
