"""Feature selection and train-only category encoding.

Not features: TransactionID, isFraud, TransactionDT (raw time does not extrapolate
past the train window) and uid (a key, not a signal; velocity features carry it).
Text columns become pandas categoricals with categories fixed from the TRAIN window
only; a value never seen in train becomes NaN.
"""
from __future__ import annotations

import pandas as pd

from tripwire_features.velocity import VELOCITY_COLUMNS

NON_FEATURES = ["TransactionID", "isFraud", "TransactionDT", "uid"]
IDENTITY_EXTRA = ["DeviceType", "DeviceInfo"]


def identity_columns(columns) -> list[str]:
    return [c for c in columns if c.startswith("id_") or c in IDENTITY_EXTRA]


def select_features(columns, drop_identity: bool = False, drop_velocity: bool = False) -> list[str]:
    drop = set(NON_FEATURES)
    if drop_identity:
        drop |= set(identity_columns(columns))
    if drop_velocity:
        drop |= set(VELOCITY_COLUMNS)
    return [c for c in columns if c not in drop]


def text_columns(df: pd.DataFrame, columns) -> list[str]:
    """Non-numeric columns. Works for object (pandas 2) and the str dtype (pandas 3)."""
    return [c for c in columns
            if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def fit_categories(train: pd.DataFrame, columns) -> dict[str, list[str]]:
    return {c: sorted(train[c].dropna().astype(str).unique().tolist()) for c in columns}


def apply_categories(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    out = df.copy()
    for col, values in categories.items():
        s = out[col].astype(object)
        s = s.where(s.isna(), s.astype(str))
        s = s.where(s.isin(values))  # unseen in train -> NaN
        out[col] = pd.Categorical(s.to_numpy(dtype=object), categories=pd.Index(values, dtype=object))
    return out


def frame_from_meta(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Model input for any window, using the feature list and train categories saved at training time."""
    return apply_categories(df[meta["features"]], meta["categories"])
