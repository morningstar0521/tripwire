import psycopg
import pytest
from fastapi.testclient import TestClient

import app as scorer_app
from training.package import ManifestError


def _app(model_dir, connect):
    return scorer_app.create_app(model_dir=model_dir, database_url="postgresql://fake/tripwire", connect=connect)


def test_startup_applies_schema_and_serves_health_and_model_version(model_dir, fake_conn_cls):
    conns = []

    def connect(url, **kw):
        conns.append(fake_conn_cls())
        return conns[-1]

    with TestClient(_app(model_dir, connect)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok" and body["db"] == "ok" and body["manifest"] == "verified"
        assert body["model_version"].startswith("fixture-model-")

        mv = client.get("/model_version").json()
        assert mv["model_version"] == body["model_version"]
        assert set(mv["versions"]) >= {"sklearn", "lightgbm", "pandas", "numpy"}
        assert mv["calibration"] in {"isotonic", "platt"}
    assert any("CREATE TABLE scores" in s for c in conns for s in c.sql())


def test_refuses_to_start_on_manifest_mismatch(model_dir, fake_conn_cls):
    with open(model_dir / "calibrator.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(ManifestError):
        with TestClient(_app(model_dir, lambda url, **kw: fake_conn_cls())):
            pass


def test_health_is_503_when_db_is_down(model_dir, fake_conn_cls):
    state = {"up": True}

    def connect(url, **kw):
        if not state["up"]:
            raise psycopg.OperationalError("connection refused")
        return fake_conn_cls()

    with TestClient(_app(model_dir, connect)) as client:
        state["up"] = False
        r = client.get("/health")
        assert r.status_code == 503
        assert r.json()["status"] == "error" and "connection refused" in r.json()["db"]
