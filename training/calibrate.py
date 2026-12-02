"""Calibrate LightGBM scores on the cal window (never on test).

Method choice (isotonic by default, Platt as fallback): split the cal window in
time order into halves, fit each method on the first half, compare Brier on the
second half, keep the lower one, then refit it on the full cal window.

Usage: python -m training.calibrate [--model-dir artifacts/champion]
Writes calibrator.joblib and calibration.json into the model dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from training.models import Calibrator

def choose_method(raw: np.ndarray, y: np.ndarray) -> tuple[str, dict]:
    """raw and y must be in time order (cal window is saved sorted by TransactionDT)."""
    half = len(raw) // 2
    briers = {}
    for method in ["isotonic", "platt"]:
        cal = Calibrator(method).fit(raw[:half], y[:half])
        briers[method] = float(brier_score_loss(y[half:], cal.predict(raw[half:])))
    chosen = min(briers, key=briers.get)
    return chosen, {"fit_rows": int(half), "eval_rows": int(len(raw) - half),
                    "brier_second_half": briers, "chosen": chosen}


def main(argv: list[str] | None = None) -> None:
    from training.dataset import frame_from_meta
    from training.train import load_lgbm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--model-dir", default="artifacts/champion")
    args = parser.parse_args(argv)
    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "train_meta.json").read_text())
    cal_df = pd.read_parquet(Path(args.processed) / "cal.parquet")
    raw = load_lgbm(model_dir / "model.txt").predict(frame_from_meta(cal_df, meta))
    y = cal_df["isFraud"].to_numpy()

    method, report = choose_method(raw, y)
    calibrator = Calibrator(method).fit(raw, y)
    joblib.dump(calibrator, model_dir / "calibrator.joblib")
    report["window"] = "cal"
    report["brier_cal_raw"] = float(brier_score_loss(y, raw))
    report["brier_cal_calibrated_in_sample"] = float(brier_score_loss(y, calibrator.predict(raw)))
    (model_dir / "calibration.json").write_text(json.dumps(report, indent=2))
    print(f"calibration: chose {method}; Brier on 2nd half of cal: {report['brier_second_half']}")


if __name__ == "__main__":
    main()
