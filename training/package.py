"""Package the champion for serving: threshold.json, reference_stats.json, MANIFEST.sha256.

reference_stats.json: binned train-window distributions of the monitored features (top-10 by
LightGBM gain + the velocity features, where the natural time drift shows up; for PSI), plus the calibrated-score distribution on the
val window (score drift). These are statistics of IEEE-CIS data: never published.
MANIFEST.sha256: sha256 of every serving artifact; the scorer verifies it at startup
and refuses to start on any mismatch or missing file.

Usage: python -m training.package [--model-dir artifacts/champion]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from training.threshold import ASSUMPTIONS, flag_for_review

MANIFEST_FILES = ["model.txt", "calibrator.joblib", "threshold.json", "reference_stats.json", "train_meta.json"]
MANIFEST_NAME = "MANIFEST.sha256"
TOP_FEATURES = 10


class ManifestError(RuntimeError):
    pass


def bin_index(values: np.ndarray, inner_edges: list[float]) -> np.ndarray:
    """Bin i covers (edge[i-1], edge[i]]; values beyond the outer edges fall in the first/last bin."""
    return np.searchsorted(np.asarray(inner_edges, dtype=float), np.asarray(values, dtype=float), side="left")


def numeric_reference(x: pd.Series, bins: int = 10) -> dict:
    x = pd.to_numeric(x, errors="coerce")
    finite = x.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1])) if len(finite) else np.array([])
    counts = np.bincount(bin_index(finite, edges), minlength=len(edges) + 1)
    n = len(x)
    return {"kind": "numeric", "edges": edges.tolist(), "proportions": (counts / n).tolist(),
            "nan_proportion": float(x.isna().mean())}


def categorical_reference(s: pd.Series, top: int = 20) -> dict:
    s = s.astype(object)
    n = len(s)
    counts = s.dropna().astype(str).value_counts()
    kept = counts.head(top)
    props = {k: float(v / n) for k, v in kept.items()}
    props["__other__"] = float(counts.iloc[top:].sum() / n)
    return {"kind": "categorical", "proportions": props, "nan_proportion": float(s.isna().mean())}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(model_dir: Path) -> None:
    model_dir = Path(model_dir)
    lines = [f"{_sha256(model_dir / name)}  {name}" for name in MANIFEST_FILES]
    (model_dir / MANIFEST_NAME).write_text("\n".join(lines) + "\n")


def model_version(model_dir: Path) -> str:
    """<dir name>-<first 12 hex of sha256(MANIFEST)>: changes whenever any serving file changes."""
    digest = hashlib.sha256((Path(model_dir) / MANIFEST_NAME).read_bytes()).hexdigest()[:12]
    return f"{Path(model_dir).name}-{digest}"


def verify_manifest(model_dir: Path) -> None:
    model_dir = Path(model_dir)
    manifest = model_dir / MANIFEST_NAME
    if not manifest.exists():
        raise ManifestError(f"{MANIFEST_NAME} missing in {model_dir}")
    for line in manifest.read_text().splitlines():
        digest, name = line.split(None, 1)
        path = model_dir / name
        if not path.exists():
            raise ManifestError(f"{name} listed in {MANIFEST_NAME} is missing")
        if _sha256(path) != digest:
            raise ManifestError(f"hash mismatch for {name}")


def main(argv: list[str] | None = None) -> None:
    from training.dataset import frame_from_meta
    from training.train import load_lgbm
    from tripwire_features.velocity import VELOCITY_COLUMNS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--model-dir", default="artifacts/champion")
    args = parser.parse_args(argv)
    model_dir, processed = Path(args.model_dir), Path(args.processed)
    meta = json.loads((model_dir / "train_meta.json").read_text())
    booster = load_lgbm(model_dir / "model.txt")

    gain = dict(zip(booster.feature_name(), booster.feature_importance("gain")))
    top = [f for f, g in sorted(gain.items(), key=lambda kv: -kv[1]) if g > 0][:TOP_FEATURES]
    monitored = top + [v for v in VELOCITY_COLUMNS if v in meta["features"] and v not in top]
    train = pd.read_parquet(processed / "train.parquet", columns=monitored)
    features = {f: (categorical_reference(train[f]) if f in meta["categories"] else numeric_reference(train[f]))
                for f in monitored}

    val = pd.read_parquet(processed / "val.parquet")
    p_val = joblib.load(model_dir / "calibrator.joblib").predict(booster.predict(frame_from_meta(val, meta)))
    score_ref = numeric_reference(pd.Series(p_val))
    score_ref["window"] = "val"
    y_val = val["isFraud"].to_numpy()
    flagged = flag_for_review(p_val, val["TransactionAmt"].to_numpy(), ASSUMPTIONS["C_fn"], ASSUMPTIONS["C_review"])
    positives = int((y_val == 1).sum())
    val_performance = {  # baseline for the recall rule (monitoring.trigger); val also drove early stopping
        "window": "val", "rows": int(len(y_val)), "positives": positives,
        "recall_at_cost_threshold": float((flagged & (y_val == 1)).sum() / max(positives, 1)),
        "precision_at_cost_threshold": float((flagged & (y_val == 1)).sum() / max(int(flagged.sum()), 1)),
        "review_rate": float(flagged.mean()),
    }

    (model_dir / "reference_stats.json").write_text(json.dumps({
        "window": "train", "top_features_by_gain": top, "monitored_features": monitored, "features": features,
        "score_reference": score_ref, "val_performance": val_performance,
        "note": "Statistics of IEEE-CIS data. Never publish (competition rules 7A/7B).",
    }, indent=2))
    (model_dir / "threshold.json").write_text(json.dumps({
        **ASSUMPTIONS, "rule": "review if p * amount * C_fn > (1 - p) * C_review",
        "calibration": json.loads((model_dir / "calibration.json").read_text())["chosen"],
    }, indent=2))
    write_manifest(model_dir)
    verify_manifest(model_dir)
    print(f"packaged {model_dir}: top features {top}")
    print((model_dir / MANIFEST_NAME).read_text())


if __name__ == "__main__":
    main()
