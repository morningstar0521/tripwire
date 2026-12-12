"""Load the serving model and refuse to start on any integrity or version problem.

Startup checks, in order:
1. MANIFEST.sha256 matches every serving file (training.package.verify_manifest).
2. Library versions in train_meta.json match this process. The calibrator is a
   pickle (training.models.Calibrator); a different scikit-learn may not load it
   or may load it wrongly, so we fail fast instead.
3. model.txt and calibrator.joblib actually load.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from training.package import MANIFEST_NAME, verify_manifest

PINNED = ("sklearn", "lightgbm", "pandas", "numpy")


class StartupError(RuntimeError):
    pass


def runtime_versions() -> dict[str, str]:
    return {"sklearn": sklearn.__version__, "lightgbm": lgb.__version__, "pandas": pd.__version__,
            "numpy": np.__version__}


def check_versions(meta: dict, runtime: dict[str, str] | None = None) -> None:
    trained = meta.get("versions")
    if not trained:
        raise StartupError("train_meta.json has no versions block")
    runtime = runtime or runtime_versions()
    bad = [f"{lib}: trained {trained.get(lib)} vs runtime {runtime[lib]}" for lib in PINNED
           if trained.get(lib) != runtime[lib]]
    if bad:
        raise StartupError("library version mismatch (pin the scorer image to the training versions): "
                           + "; ".join(bad))


def model_version(model_dir: Path) -> str:
    """<dir name>-<first 12 hex of sha256(MANIFEST)>: changes whenever any serving file changes."""
    digest = hashlib.sha256((Path(model_dir) / MANIFEST_NAME).read_bytes()).hexdigest()[:12]
    return f"{Path(model_dir).name}-{digest}"


@dataclass
class ModelInfo:
    model_dir: Path
    model_version: str
    meta: dict
    versions: dict
    threshold: dict
    booster: lgb.Booster
    calibrator: object


def load_model(model_dir: Path) -> ModelInfo:
    from training.train import load_lgbm

    model_dir = Path(model_dir)
    verify_manifest(model_dir)
    meta = json.loads((model_dir / "train_meta.json").read_text())
    check_versions(meta)
    return ModelInfo(
        model_dir=model_dir,
        model_version=model_version(model_dir),
        meta=meta,
        versions=meta["versions"],
        threshold=json.loads((model_dir / "threshold.json").read_text()),
        booster=load_lgbm(model_dir / "model.txt"),
        calibrator=joblib.load(model_dir / "calibrator.joblib"),
    )
