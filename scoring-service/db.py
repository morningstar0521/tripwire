"""Apply scoring-service/migrations/*.sql to the tripwire DB, each file once, in name order."""
from __future__ import annotations

from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
LOCK_ID = 0x7472_6970  # "trip": serialises migrations if two scorers start together (shadow scorer)


def apply_migrations(conn, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    conn.execute(f"SELECT pg_advisory_xact_lock({LOCK_ID})")  # literal: no int4/int8 parameter typing
    conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations ("
                 "version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
    done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    applied = []
    for path in sorted(Path(migrations_dir).glob("*.sql")):
        if path.stem in done:
            continue
        conn.execute(path.read_text())
        conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
        applied.append(path.stem)
    conn.commit()
    return applied
