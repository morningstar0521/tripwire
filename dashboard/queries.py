"""Read-only queries on the tripwire DB (+ consumer-group lag from Redis) for the dashboard."""
from __future__ import annotations

import pandas as pd
import psycopg

SQL = {
    "events_scored": "SELECT count(*) FROM scores WHERE role = 'champion'",
    "score_failures": "SELECT count(*) FROM score_failures",
    "champion_version": "SELECT model_version FROM scores WHERE role = 'champion' ORDER BY scored_at DESC LIMIT 1",
}

# event_id is used in memory to pair champion and challenger rows; it never leaves panels.py
PANEL_SQL = {
    "scores": "SELECT id, event_id::text, role, score_cal, decision, model_version FROM scores",
    "psi": "SELECT window_end, feature, psi FROM drift_reports",
    "decisions": "SELECT created_at, rule, detail FROM decisions_log ORDER BY id",
}
COLUMNS = {"scores": ["id", "event_id", "role", "score_cal", "decision", "model_version"],
           "psi": ["window_end", "feature", "psi"], "decisions": ["created_at", "rule", "detail"]}


def header(conn) -> dict:
    """Counts + current champion. {"schema_ready": False} until the scorer has applied the schema."""
    try:
        out = {}
        for key, sql in SQL.items():
            row = conn.execute(sql).fetchone()
            out[key] = row[0] if row else None
    except psycopg.errors.UndefinedTable:
        conn.rollback()
        return {"schema_ready": False}
    return {"schema_ready": True, **out}


def group_lag(redis_url: str | None, stream: str = "events:fanout") -> dict | None:
    """Entries not yet delivered to each consumer group (Redis >= 7 'lag'). None if unavailable."""
    if not redis_url:
        return None
    try:
        import redis

        groups = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=2).xinfo_groups(stream)
        return {g["name"]: g.get("lag") for g in groups}
    except Exception:
        return None


def fetch(conn, redis_url: str | None = None) -> dict:
    h = header(conn)
    frames = {name: pd.DataFrame(columns=cols) for name, cols in COLUMNS.items()}
    if h["schema_ready"]:
        for name, sql in PANEL_SQL.items():
            frames[name] = pd.DataFrame(conn.execute(sql).fetchall(), columns=COLUMNS[name])
    return {**frames, "header": {**h, "group_lag": group_lag(redis_url)}}
