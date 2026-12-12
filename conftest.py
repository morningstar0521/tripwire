"""Shared fixtures for every test dir (tests/, scoring-service/tests/, replayer/tests/)."""
import pytest

from training import prep


@pytest.fixture(scope="session")
def processed_fixture_dir(tmp_path_factory):
    """Processed synthetic fixture (train/val/cal/test parquet + split.json). Not IEEE-CIS data."""
    out = tmp_path_factory.mktemp("processed-fixture")
    prep.main(["--raw", "fixtures/ieee_like", "--out", str(out)])
    return out
