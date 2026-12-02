"""User proxy for IEEE-CIS, which has no user id.

uid = card1 + addr1 + floor(TransactionDT / 86400 - D1)
D1 is "days since card start", so the last part is the card's start day and stays
constant across a user's transactions. A row with any part missing gets no uid
(None), and its velocity features are NaN, instead of merging unrelated users.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

DAY_SECONDS = 86_400


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value)


def uid_for_row(card1, addr1, D1, TransactionDT) -> str | None:
    """Single-row path (used online by the scorer)."""
    if _missing(card1) or _missing(addr1) or _missing(D1) or _missing(TransactionDT):
        return None
    start_day = math.floor(TransactionDT / DAY_SECONDS - D1)
    return f"{int(card1)}_{int(addr1)}_{start_day}"


def compute_uid(df: pd.DataFrame) -> pd.Series:
    """Batch path (used offline in training). Same arithmetic as uid_for_row."""
    ok = df["card1"].notna() & df["addr1"].notna() & df["D1"].notna() & df["TransactionDT"].notna()
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    if ok.any():
        sub = df.loc[ok]
        start_day = np.floor(sub["TransactionDT"].to_numpy(dtype=float) / DAY_SECONDS - sub["D1"].to_numpy(dtype=float))
        out.loc[ok] = [
            f"{int(c)}_{int(a)}_{int(s)}"
            for c, a, s in zip(sub["card1"].to_numpy(), sub["addr1"].to_numpy(), start_day)
        ]
    return out
