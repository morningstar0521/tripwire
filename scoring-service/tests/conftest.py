import shutil

import pytest

from training import fixture_model


@pytest.fixture(scope="session")
def _built_fixture_model(tmp_path_factory):
    out = tmp_path_factory.mktemp("models") / "fixture-model"
    fixture_model.build(out)
    return out


@pytest.fixture
def model_dir(_built_fixture_model, tmp_path):
    """A fresh copy per test, so tests can tamper with it."""
    d = tmp_path / "fixture-model"
    shutil.copytree(_built_fixture_model, d)
    return d


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class FakeConn:
    """Records SQL. Answers the schema_migrations SELECT with `applied`."""

    def __init__(self, applied=()):
        self.applied = list(applied)
        self.calls = []
        self.commits = 0

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        if "SELECT version FROM schema_migrations" in sql:
            return FakeCursor([(v,) for v in self.applied])
        return FakeCursor([(1,)])

    def commit(self):
        self.commits += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def sql(self):
        return [s for s, _ in self.calls]


@pytest.fixture
def fake_conn_cls():
    return FakeConn
