"""Load IEEE-CIS train files, build offline features, time-split, save.

Split is by TransactionDT only (no random split): earliest 70% train, next 15%
val, next 7.5% cal, latest 7.5% test. A timestamp is never split across two
windows: if a cut lands inside a run of equal TransactionDT values, the cut
moves forward so the whole run stays in the earlier window.

Usage: python -m training.prep --raw data/raw --out data/processed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tripwire_features.build import FEATURE_COLUMNS, build_features

SHARES = {"train": 0.70, "val": 0.15, "cal": 0.075, "test": 0.075}


def load_and_join(raw_dir: Path | str) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    txn = pd.read_csv(raw_dir / "train_transaction.csv")
    ident = pd.read_csv(raw_dir / "train_identity.csv")
    return txn.merge(ident, on="TransactionID", how="left", validate="one_to_one")


def _cut(dt: np.ndarray, target: int) -> int:
    if target <= 0 or target >= len(dt):
        return target
    return int(np.searchsorted(dt, dt[target - 1], side="right"))


def time_split(df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    ordered = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    dt = ordered["TransactionDT"].to_numpy()
    n = len(ordered)
    cuts, total = [0], 0.0
    for share in list(SHARES.values())[:-1]:
        total += share
        cuts.append(max(cuts[-1], _cut(dt, int(round(n * total)))))
    cuts.append(n)

    windows, summary_windows = {}, {}
    for name, start, end in zip(SHARES, cuts, cuts[1:]):
        w = ordered.iloc[start:end].reset_index(drop=True)
        if w.empty:
            raise ValueError(f"window '{name}' is empty; not enough distinct timestamps")
        windows[name] = w
        summary_windows[name] = {
            "rows": int(len(w)),
            "dt_min": int(w["TransactionDT"].min()),
            "dt_max": int(w["TransactionDT"].max()),
            "fraud_rate": float(w["isFraud"].mean()),
        }
    summary = {
        "method": "time-ordered by TransactionDT",
        "sort_keys": ["TransactionDT", "TransactionID"],
        "shares": SHARES,
        "total_rows": int(n),
        "windows": summary_windows,
    }
    return windows, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = build_features(load_and_join(args.raw))
    windows, summary = time_split(df)
    summary["feature_columns"] = FEATURE_COLUMNS
    for name, w in windows.items():
        w.to_parquet(out / f"{name}.parquet", index=False)
    (out / "split.json").write_text(json.dumps(summary, indent=2))
    for name, s in summary["windows"].items():
        print(f"{name:5s} rows={s['rows']:>7d} dt=[{s['dt_min']}, {s['dt_max']}] fraud_rate={s['fraud_rate']:.4f}")


if __name__ == "__main__":
    main()
