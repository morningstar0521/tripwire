"""Windows for a forward-shifted retrain (the M9 challenger).

new train = old train + old val      (training data moves forward from 70% to 85% of time)
new val   = first half of old cal    (early stopping)
new cal   = second half of old cal   (calibration + threshold)
new test  = old test, unchanged      (offline comparison and shadow replay: unseen by both models)
The cal cut never splits a timestamp (same rule as training.prep).

Usage: python -m training.shift --processed data/processed --out data/processed-shifted
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from training.prep import _cut

SORT = ["TransactionDT", "TransactionID"]
METHOD = ("time-ordered by TransactionDT, shifted forward: train = old train + old val; val = first half of old cal "
          "(early stopping); cal = second half of old cal (calibration); test unchanged")


def _summary(w: pd.DataFrame) -> dict:
    return {"rows": int(len(w)), "dt_min": int(w["TransactionDT"].min()), "dt_max": int(w["TransactionDT"].max()),
            "fraud_rate": float(w["isFraud"].mean())}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default="data/processed-shifted")
    args = parser.parse_args(argv)
    src, out = Path(args.processed), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    old_split = json.loads((src / "split.json").read_text())
    train = pd.concat([pd.read_parquet(src / "train.parquet"), pd.read_parquet(src / "val.parquet")],
                      ignore_index=True).sort_values(SORT, kind="stable").reset_index(drop=True)
    cal = pd.read_parquet(src / "cal.parquet").sort_values(SORT, kind="stable").reset_index(drop=True)
    cut = _cut(cal["TransactionDT"].to_numpy(), len(cal) // 2)
    windows = {"train": train, "val": cal[:cut].reset_index(drop=True), "cal": cal[cut:].reset_index(drop=True)}
    for name, w in windows.items():
        if w.empty:
            raise ValueError(f"shifted window '{name}' is empty")
        w.to_parquet(out / f"{name}.parquet", index=False)
    shutil.copyfile(src / "test.parquet", out / "test.parquet")
    windows["test"] = pd.read_parquet(out / "test.parquet", columns=["TransactionDT", "isFraud"])

    split = {"method": METHOD, "sort_keys": SORT, "source_split": old_split.get("method"),
             "total_rows": int(sum(len(w) for w in windows.values())),
             "windows": {name: _summary(w) for name, w in windows.items()},
             "feature_columns": old_split.get("feature_columns")}
    (out / "split.json").write_text(json.dumps(split, indent=2))
    for name, s in split["windows"].items():
        print(f"{name:5s} rows={s['rows']:>7d} dt=[{s['dt_min']}, {s['dt_max']}] fraud_rate={s['fraud_rate']:.4f}")
    return split


if __name__ == "__main__":
    main()
