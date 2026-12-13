"""Aggregates behind the three dashboard panels. Inputs may hold per-event rows; outputs never do.

Thresholds match monitoring/psi.py (a test keeps them equal); the dashboard image ships alone.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

MONITOR, REVIEW = 0.10, 0.20
ROLES = ["champion", "challenger"]


def _roles(scores: pd.DataFrame) -> list[str]:
    return [r for r in ROLES if (scores["role"] == r).any()]


def _bucket(n: int, buckets: int) -> np.ndarray:
    return np.arange(n) * buckets // max(n, 1) + 1


def score_hist(scores: pd.DataFrame, bins: int = 20) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for role in _roles(scores):
        counts, _ = np.histogram(scores.loc[scores["role"] == role, "score_cal"].clip(0, 1), edges)
        total = max(int(counts.sum()), 1)
        rows += [{"role": role, "bin_low": float(lo), "bin_high": float(hi), "count": int(c), "share": c / total}
                 for lo, hi, c in zip(edges[:-1], edges[1:], counts)]
    return pd.DataFrame(rows, columns=["role", "bin_low", "bin_high", "count", "share"])


def score_progress(scores: pd.DataFrame, buckets: int = 20) -> pd.DataFrame:
    """p50/p90 of the calibrated score per replay-progress bucket (equal shares of scored events, in order)."""
    out = []
    for role in _roles(scores):
        s = scores[scores["role"] == role].sort_values("id")
        g = s.assign(bucket=_bucket(len(s), buckets)).groupby("bucket")["score_cal"]
        out.append(pd.DataFrame({"role": role, "p50": g.quantile(0.5), "p90": g.quantile(0.9),
                                 "count": g.size()}).reset_index())
    cols = ["role", "bucket", "p50", "p90", "count"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def disagreement(scores: pd.DataFrame, buckets: int = 20) -> pd.DataFrame:
    cols = ["bucket", "paired", "disagreements", "rate"]
    champ = scores.loc[scores["role"] == "champion", ["event_id", "id", "decision"]]
    chal = scores.loc[scores["role"] == "challenger", ["event_id", "decision"]]
    paired = champ.merge(chal, on="event_id", suffixes=("_champ", "_chal")).sort_values("id")
    if paired.empty:
        return pd.DataFrame(columns=cols)
    paired = paired.assign(bucket=_bucket(len(paired), buckets),
                           differ=paired["decision_champ"] != paired["decision_chal"])
    g = paired.groupby("bucket")["differ"]
    out = pd.DataFrame({"paired": g.size(), "disagreements": g.sum()}).reset_index()
    return out.assign(rate=out["disagreements"] / out["paired"])[cols]


def band(value: float) -> str:
    return "retrain_review" if value >= REVIEW else "monitor" if value >= MONITOR else "normal"


def psi_latest(psi: pd.DataFrame) -> pd.DataFrame:
    if psi.empty:
        return pd.DataFrame(columns=["feature", "psi", "band", "window_end"])
    latest = psi.loc[psi.groupby("feature")["window_end"].idxmax()]
    return (latest.assign(band=latest["psi"].map(band))[["feature", "psi", "band", "window_end"]]
            .sort_values("psi", ascending=False).reset_index(drop=True))


def psi_history(psi: pd.DataFrame) -> pd.DataFrame:
    """Highest feature PSI per drift run (score_cal excluded: it is compared with the val window)."""
    f = psi[psi["feature"] != "score_cal"]
    if f.empty:
        return pd.DataFrame(columns=["window_end", "feature", "psi"])
    return f.loc[f.groupby("window_end")["psi"].idxmax(), ["window_end", "feature", "psi"]].reset_index(drop=True)


def _summary(rule: str, d: dict) -> str:
    if rule == "psi_review":
        scenario = (d.get("scenario") or {}).get("scenario")
        feats = ", ".join(f"{f['feature']} {f['psi']:.3f}" for f in d.get("features", []))
        return f"{feats} ({scenario})" if scenario else feats
    if rule == "promotion_test":
        return f"{d.get('decision')} (challenger {d.get('challenger')})"
    if rule in {"recall_review", "rollback"}:
        text = f"recall {d['recall']:.3f} vs val {d['val_recall']:.3f} ({-d['relative_drop']:+.1%})"
        return text + (f", roll back to {d['rollback_to']}" if d.get("rollback_to") else "")
    if rule == "promote":
        return f"{d.get('from')} -> {d.get('to')}"
    return rule


def decision_summaries(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for created_at, rule, detail in decisions[["created_at", "rule", "detail"]].itertuples(index=False):
        d = json.loads(detail) if isinstance(detail, str) else (detail or {})
        rows.append({"created_at": created_at, "rule": rule, "summary": _summary(rule, d)})
    return pd.DataFrame(rows, columns=["created_at", "rule", "summary"])
