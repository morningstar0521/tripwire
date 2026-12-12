"""Online feature path (Redis db 1), shared by the replayer and the scorer.

Keys
  tw:txn:{TransactionID}    hash of raw IEEE-CIS columns (no label, no derived features)
  tw:uid:{uid}              zset: member "{TransactionID}:{amount!r}", score TransactionDT
  tw:posted:{TransactionID} replayer POST time in ms (for e2e latency)
  tw:replay:scenario        last replay: natural or injected (label for drift reports)

The replayer writes the hash and the history entry BEFORE posting the event, so when
the scorer sees event t, every earlier event of that uid is already in the zset. The
window query [t - w, t) ignores anything later, so scorer lag or reordering cannot
change a feature. Velocity goes through the same window_stats kernel as training.
Floats are stored with repr(), which round-trips exactly.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from tripwire_features.uid import uid_for_row
from tripwire_features.velocity import VELOCITY_COLUMNS, WINDOWS, window_stats

TXN_KEY = "tw:txn:{}"
UID_KEY = "tw:uid:{}"
POSTED_KEY = "tw:posted:{}"
SCENARIO_KEY = "tw:replay:scenario"  # natural, or an injected shift: carried into drift reports
MAX_WINDOW = max(WINDOWS.values())
# raw columns the online path itself needs (uid + velocity), whatever the model uses
RAW_INPUTS = frozenset({"TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "D1"})


def _is_missing(v) -> bool:
    return v is None or (not isinstance(v, str) and bool(pd.isna(v)))


def encode_row(row: Mapping) -> dict[str, str]:
    """Raw row -> Redis hash fields. Missing values are not stored."""
    out = {}
    for col, v in row.items():
        if _is_missing(v):
            continue
        out[col] = v if isinstance(v, str) else repr(float(v))
    return out


def decode_row(raw: Mapping, text_columns, columns=None) -> dict:
    """Redis hash -> row. Text columns stay str, everything else is float. Absent field = missing.
    columns: decode only these (the model's raw features + RAW_INPUTS). The hash holds every raw column,
    and a model that does not use a text column (e.g. no identity features) cannot know it is text."""
    out = {}
    for col, v in raw.items():
        col = col.decode() if isinstance(col, bytes) else col
        if columns is not None and col not in columns:
            continue
        v = v.decode() if isinstance(v, bytes) else v
        out[col] = v if col in text_columns else float(v)
    return out


def history_member(txn_id, amount) -> str:
    return f"{int(txn_id)}:{float(amount)!r}"


def record_history(r, uid: str, txn_id, dt, amount) -> None:
    """r: redis client or pipeline."""
    r.zadd(UID_KEY.format(uid), {history_member(txn_id, amount): float(dt)})


def online_velocity(r, uid: str | None, t: float) -> dict[str, float]:
    if uid is None:
        return {col: math.nan for col in VELOCITY_COLUMNS}
    t = float(t)
    pairs = r.zrangebyscore(UID_KEY.format(uid), t - MAX_WINDOW, f"({t!r}", withscores=True)
    times = np.array([score for _, score in pairs], dtype=float)
    amounts = np.array([float((m.decode() if isinstance(m, bytes) else m).split(":", 1)[1]) for m, _ in pairs],
                       dtype=float)
    out = {}
    for name, w in WINDOWS.items():
        cnt, amt = window_stats(times, amounts, t, w)
        out[f"vel_cnt_{name}"] = float(cnt)
        out[f"vel_amt_{name}"] = amt
    return out


def online_features(r, row: Mapping) -> dict:
    """Raw row -> row + uid + velocity columns (same definitions as tripwire_features.build)."""
    uid = uid_for_row(row.get("card1"), row.get("addr1"), row.get("D1"), row.get("TransactionDT"))
    return {**row, "uid": uid, **online_velocity(r, uid, row["TransactionDT"])}
