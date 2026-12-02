"""Offline feature build: uid + velocity on a full, time-sorted frame.

Run on the whole history before the time split. This does not leak: every
velocity value uses only strictly-earlier events (see velocity.py).
"""
from __future__ import annotations

import pandas as pd

from tripwire_features.uid import compute_uid
from tripwire_features.velocity import VELOCITY_COLUMNS, add_velocity

FEATURE_COLUMNS = ["uid", *VELOCITY_COLUMNS]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["uid"] = compute_uid(out)
    return add_velocity(out)
