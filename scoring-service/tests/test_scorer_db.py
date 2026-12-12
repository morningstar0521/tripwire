import re
from pathlib import Path

import db

ROOT = Path(__file__).resolve().parents[2]
TABLES = {"scores", "labels", "score_failures", "drift_reports", "decisions_log"}


def _norm(sql):
    return " ".join(sql.split())


def test_migration_is_the_contract_schema():
    contract = (ROOT / "CONTRACTS.md").read_text()
    block = re.search(r"## 4\..*?```sql\n(.*?)```", contract, re.S).group(1)
    migration = (db.MIGRATIONS_DIR / "001_init.sql").read_text()
    body = "\n".join(ln for ln in migration.splitlines() if not ln.startswith("--"))
    assert _norm(body) == _norm(block)
    assert set(re.findall(r"CREATE TABLE (\w+)", body)) == TABLES


def test_apply_runs_new_migrations_once(fake_conn_cls):
    conn = fake_conn_cls(applied=[])
    assert db.apply_migrations(conn) == ["001_init"]
    sql = conn.sql()
    assert any("pg_advisory_xact_lock" in s for s in sql)
    assert any("CREATE TABLE scores" in s for s in sql)
    assert ("INSERT INTO schema_migrations (version) VALUES (%s)", ("001_init",)) in conn.calls
    assert conn.commits == 1


def test_apply_skips_already_applied(fake_conn_cls):
    conn = fake_conn_cls(applied=["001_init"])
    assert db.apply_migrations(conn) == []
    assert not any("CREATE TABLE scores" in s for s in conn.sql())
