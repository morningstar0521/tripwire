"""Read-only queries on the tripwire DB for the dashboard header strip (DASHBOARD_SPEC)."""
from __future__ import annotations

import psycopg

SQL = {
    "events_scored": "SELECT count(*) FROM scores",
    "score_failures": "SELECT count(*) FROM score_failures",
    "champion_version": "SELECT model_version FROM scores WHERE role = 'champion' ORDER BY scored_at DESC LIMIT 1",
}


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
