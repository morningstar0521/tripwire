"""Shared fixtures for every test dir (tests/, scoring-service/tests/, replayer/tests/)."""
import pytest

from training import prep


@pytest.fixture(scope="session")
def processed_fixture_dir(tmp_path_factory):
    """Processed synthetic fixture (train/val/cal/test parquet + split.json). Not IEEE-CIS data."""
    out = tmp_path_factory.mktemp("processed-fixture")
    prep.main(["--raw", "fixtures/ieee_like", "--out", str(out)])
    return out


@pytest.fixture(scope="session")
def fixture_model_dir(tmp_path_factory):
    """Fixture model (synthetic data only) built once per test session. Do not modify: copy it first."""
    from training import fixture_model

    out = tmp_path_factory.mktemp("models") / "fixture-model"
    fixture_model.build(out)
    return out


@pytest.fixture(scope="session")
def fixture_challenger_dir(tmp_path_factory):
    """Fixture challenger: same synthetic data, identity features dropped (another model_version)."""
    from training import fixture_model

    out = tmp_path_factory.mktemp("models") / "fixture-challenger"
    fixture_model.build(out, drop_identity=True)
    return out


class _FakeCursor:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _RecordingConn:
    def __init__(self):
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return _FakeCursor([])


@pytest.fixture
def fake_conn():
    return _RecordingConn()
