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


def takeaways(data: dict) -> list[str]:
    """Plain-language conclusions computed from the loaded snapshot (so they stay true if the data changes)."""
    import re

    h, out = data["header"], []
    events, failures = h.get("events_scored") or 0, h.get("score_failures") or 0
    shadow = not data["disagreement"].empty
    out.append(f"{events:,} replayed transactions were scored by the live model (champion)"
               + (" and, in shadow, by a candidate model (challenger)" if shadow else "")
               + f"; {failures:,} failed.")

    feats = data["psi_latest"]
    feats = feats[feats["feature"] != "score_cal"] if not feats.empty else feats
    if not feats.empty:
        top = feats.sort_values("psi", ascending=False).iloc[0]
        name = f"{top['feature']} {top['psi']:.3f}"
        out.append({"normal": f"No input drift: every feature's PSI is below 0.10 (highest: {name}).",
                    "monitor": f"Mild input drift: highest PSI {name} (0.10-0.20, watch it).",
                    "retrain_review": f"Input drift: {name} crossed 0.20, so a retrain review was logged."}
                   [band(top["psi"])])

    d = data["decisions"]
    tests = d[d["rule"] == "promotion_test"] if not d.empty else d
    if not tests.empty:
        promoted = tests.iloc[-1]["summary"].startswith("promote")
        out.append("The challenger passed the promotion test (better on matured labels, not slower)."
                   if promoted else "The challenger failed the promotion test, so the champion stays.")
    recall = d[d["rule"].isin(["recall_review", "rollback"])] if not d.empty else d
    if not recall.empty:
        m = re.match(r"recall ([\d.]+) vs val ([\d.]+) \(([^)]+)\)", recall.iloc[-1]["summary"])
        if m:
            out.append(f"The recall rule flagged a drop on matured labels: recall {m[1]} vs {m[2]} on validation "
                       f"({m[3]}).")
    if shadow:
        dis = data["disagreement"]
        out.append(f"The two models disagree on {dis['disagreements'].sum() / dis['paired'].sum():.1%} of review "
                   "decisions.")
    return out
