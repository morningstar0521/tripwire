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


def test_startup_retries_transient_db_errors(model_dir, fake_conn_cls):
    calls = {"n": 0}

    def connect(url, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise psycopg.OperationalError("the database system is starting up")
        return fake_conn_cls()

    app = scorer_app.create_app(model_dir=model_dir, database_url="postgresql://fake/tripwire", connect=connect,
                                db_attempts=5, db_retry_delay=0)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert calls["n"] >= 3


def test_startup_gives_up_after_db_attempts(model_dir):
    calls = {"n": 0}

    def connect(url, **kw):
        calls["n"] += 1
        raise psycopg.OperationalError("connection refused")

    app = scorer_app.create_app(model_dir=model_dir, database_url="postgresql://fake/tripwire", connect=connect,
                                db_attempts=3, db_retry_delay=0)
    with pytest.raises(psycopg.OperationalError):
        with TestClient(app):
            pass
    assert calls["n"] == 3


def test_health_reports_scoring_loop(model_dir, fake_conn_cls):
    import threading

    class FakeLoopScorer:
        def __init__(self):
            self.runs = 0
            self.ran = threading.Event()

        def ensure_group(self):
            pass

        def run_once(self, block_ms=1000):
            self.runs += 1
            self.ran.set()
            return 0

    fake = FakeLoopScorer()
    app = scorer_app.create_app(model_dir=model_dir, database_url="postgresql://fake/tripwire",
                                connect=lambda url, **kw: fake_conn_cls(), start_loop=True,
                                scorer_factory=lambda info, url: fake)
    with TestClient(app) as client:
        assert fake.ran.wait(5)
        body = client.get("/health").json()
        assert body["loop"]["enabled"] is True and body["loop"]["alive"] is True
    assert fake.runs >= 1


def test_reconcile_endpoint(model_dir, fake_conn_cls, monkeypatch):
    import reconcile

    monkeypatch.setattr(reconcile, "reconcile", lambda conn, mv: {"model_version": mv, "unscored": 0})
    with TestClient(_app(model_dir, lambda url, **kw: fake_conn_cls())) as client:
        body = client.get("/reconcile").json()
        assert body["unscored"] == 0 and body["model_version"].startswith("fixture-model-")


def test_scorer_factory_reads_role_and_group(monkeypatch, model_dir):
    import consumer
    import redis

    import model as scorer_model

    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(lambda url, **kw: object()))
    monkeypatch.setattr(consumer, "Upstream", lambda url, key: object())
    for k, v in {"STREAM_REDIS_URL": "redis://x/0", "FEATURE_REDIS_URL": "redis://x/1", "EP_API_URL": "http://x/v1",
                 "EP_API_KEY": "k", "CONSUMER_GROUP": "fraud-shadow", "ROLE": "challenger"}.items():
        monkeypatch.setenv(k, v)
    s = scorer_app.default_scorer_factory(scorer_model.load_model(model_dir), "postgresql://fake/tripwire")
    assert s.group == "fraud-shadow" and s.role == "challenger"
    monkeypatch.delenv("ROLE")
    assert scorer_app.default_scorer_factory(scorer_model.load_model(model_dir), "postgresql://x").role == "champion"


def test_predict_threads_comes_from_env(model_dir, fake_conn_cls, monkeypatch):
    monkeypatch.setenv("PREDICT_THREADS", "1")
    with TestClient(_app(model_dir, lambda url, **kw: fake_conn_cls())) as client:
        assert client.get("/model_version").json()["predict_threads"] == 1
    monkeypatch.setenv("PREDICT_THREADS", "")
    with TestClient(_app(model_dir, lambda url, **kw: fake_conn_cls())) as client:
        assert client.get("/model_version").json()["predict_threads"] is None
