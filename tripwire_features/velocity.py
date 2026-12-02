"""Per-uid velocity features: count and amount sum over 1h / 24h / 7d.

Window for an event at time t is [t - w, t): only events with TransactionDT
strictly earlier than t count, so same-timestamp events never see each other.
window_stats() is the single kernel; the offline batch path here and the online
Redis path (scorer) both call it, which is what the CI parity test relies on.
Sums use math.fsum, so the result does not depend on summation order.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

WINDOWS = {"1h": 3600, "24h": 86_400, "7d": 604_800}
VELOCITY_COLUMNS = [f"vel_{kind}_{name}" for name in WINDOWS for kind in ("cnt", "amt")]


def window_stats(times: np.ndarray, amounts: np.ndarray, t: float, window: int) -> tuple[int, float]:
    """times must be sorted ascending; amounts aligned with times."""
    left = int(np.searchsorted(times, t - window, side="left"))
    right = int(np.searchsorted(times, t, side="left"))
    if right <= left:
        return 0, 0.0
    return right - left, float(math.fsum(amounts[left:right]))


def add_velocity(df: pd.DataFrame, uid_col: str = "uid", time_col: str = "TransactionDT",
                 amt_col: str = "TransactionAmt") -> pd.DataFrame:
    """Return a copy of df with VELOCITY_COLUMNS added. Row order is preserved."""
    out = df.copy()
    values = {col: np.full(len(out), np.nan) for col in VELOCITY_COLUMNS}
    positions = np.arange(len(out))
    has_uid = out[uid_col].notna().to_numpy()
    groups = pd.Series(positions[has_uid]).groupby(out[uid_col].to_numpy()[has_uid], sort=False)
    all_times = out[time_col].to_numpy(dtype=float)
    all_amts = out[amt_col].to_numpy(dtype=float)
    for _, pos in groups:
        pos = pos.to_numpy()
        order = np.argsort(all_times[pos], kind="stable")
        times = all_times[pos][order]
        amts = all_amts[pos][order]
        for p, t in zip(pos, all_times[pos]):
            for name, w in WINDOWS.items():
                cnt, amt = window_stats(times, amts, t, w)
                values[f"vel_cnt_{name}"][p] = cnt
                values[f"vel_amt_{name}"][p] = amt
    for col in VELOCITY_COLUMNS:
        out[col] = values[col]
    return out
