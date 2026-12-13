"""Snapshot = every dataset the dashboard shows, aggregated, as one JSON file (for the hosted copy).

Contains no per-transaction rows, event ids or transaction ids (IEEE-CIS rules: aggregates only).
Usage (inside the dashboard container): python snapshot.py > snapshot/data.json
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd

try:  # imported as dashboard.snapshot (tests) or as a script module next to app.py (container)
    from . import panels
except ImportError:
    import panels

TABLES = ["score_hist", "score_progress", "disagreement", "psi_latest", "psi_history", "decisions"]
TIME_COLS = ["window_end", "created_at"]


def _records(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    for col in TIME_COLS:
        if col in df:
            df[col] = pd.to_datetime(df[col], utc=True).map(lambda t: t.isoformat())
    return json.loads(df.to_json(orient="records"))


def build(data: dict, generated_at: str | None = None) -> dict:
    """data: scores / psi / decisions DataFrames + header dict (see queries.fetch)."""
    generated_at = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    scores, psi = data["scores"], data["psi"]
    tables = {
        "score_hist": panels.score_hist(scores), "score_progress": panels.score_progress(scores),
        "disagreement": panels.disagreement(scores), "psi_latest": panels.psi_latest(psi),
        "psi_history": panels.psi_history(psi), "decisions": panels.decision_summaries(data["decisions"]),
    }
    return {"generated_at": generated_at,
            "label": f"Snapshot of a local run on {generated_at[:10]}. Synthetic replay of IEEE-CIS historical data.",
            "header": data["header"], **{k: _records(v) for k, v in tables.items()}}


def resolve_path(env, default) -> str | None:
    """SNAPSHOT_PATH wins; else the committed snapshot when no database is configured (the hosted copy)."""
    if env.get("SNAPSHOT_PATH"):
        return env["SNAPSHOT_PATH"]
    if not env.get("DATABASE_URL") and os.path.exists(default):
        return str(default)
    return None


def load(snap: dict) -> dict:
    out = {"label": snap["label"], "header": snap["header"], "generated_at": snap["generated_at"]}
    for name in TABLES:
        df = pd.DataFrame(snap.get(name, []))
        for col in TIME_COLS:
            if col in df:
                df[col] = pd.to_datetime(df[col], utc=True)
        out[name] = df
    return out


def main() -> None:
    import psycopg

    try:
        from . import queries
    except ImportError:
        import queries
    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5) as conn:
        data = queries.fetch(conn, os.environ.get("STREAM_REDIS_URL"))
    print(json.dumps(build(data), indent=1))


if __name__ == "__main__":
    main()
