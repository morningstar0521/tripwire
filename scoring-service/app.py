"""Tripwire scorer: /health, /model_version, and the scoring loop (consumer.Scorer) in a thread.

Startup refuses to proceed (uvicorn exits) if the model fails its manifest or version
checks, or if the schema cannot be applied. Postgres not
being reachable yet is retried (db_attempts x db_retry_delay) before giving up.
Loop env (SCORER_LOOP=1): STREAM_REDIS_URL, FEATURE_REDIS_URL, FANOUT_STREAM, CONSUMER_GROUP,
EP_API_URL, EP_API_KEY, MAX_ATTEMPTS, CLAIM_IDLE_MS. Env: MODEL_DIR, DATABASE_URL.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from db import apply_migrations
from model import load_model

log = logging.getLogger("tripwire.scorer")


def connect_with_retry(connect, url: str, attempts: int, delay: float):
    """Transient DB errors at startup (Postgres still starting) are retried; anything else is raised."""
    for attempt in range(1, attempts + 1):
        try:
            return connect(url, connect_timeout=5)
        except psycopg.OperationalError as exc:
            if attempt == attempts:
                raise
            log.warning("db not ready (attempt %d/%d): %s", attempt, attempts, exc)
            time.sleep(delay)


def default_scorer_factory(info, database_url: str):
    import redis

    from consumer import ScoreStore, Scorer, Upstream, chaos_hook

    env = os.environ
    return Scorer(
        info,
        stream=redis.Redis.from_url(env["STREAM_REDIS_URL"], decode_responses=True),
        features=redis.Redis.from_url(env["FEATURE_REDIS_URL"], decode_responses=True),
        upstream=Upstream(env["EP_API_URL"], env["EP_API_KEY"]),
        store=ScoreStore(psycopg.connect, database_url),
        stream_name=env.get("FANOUT_STREAM", "events:fanout"),
        group=env.get("CONSUMER_GROUP", "fraud"),
        consumer_name=socket.gethostname(),
        role=env.get("ROLE", "champion"),
        max_attempts=int(env.get("MAX_ATTEMPTS", "5")),
        claim_idle_ms=int(env.get("CLAIM_IDLE_MS", "30000")),
        on_inserted=chaos_hook(env),
    )


def run_loop(scorer, stop: threading.Event) -> None:
    ready = False
    while not stop.is_set():
        try:
            if not ready:
                scorer.ensure_group()
                ready = True
            scorer.run_once(block_ms=1000)
        except Exception:  # keep the loop alive; the message stays pending and is retried
            log.exception("scoring loop error")
            stop.wait(1.0)


def create_app(model_dir: str | Path | None = None, database_url: str | None = None,
               connect=psycopg.connect, db_attempts: int = 30, db_retry_delay: float = 2.0,
               start_loop: bool | None = None, scorer_factory=default_scorer_factory) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threads = os.environ.get("PREDICT_THREADS") or None  # LightGBM threads per single-row predict
        info = load_model(Path(model_dir or os.environ["MODEL_DIR"]), predict_threads=int(threads) if threads else None)
        url = database_url or os.environ["DATABASE_URL"]
        with connect_with_retry(connect, url, db_attempts, db_retry_delay) as conn:
            applied = apply_migrations(conn)
        log.warning("model %s loaded; migrations applied: %s", info.model_version, applied or "none")
        app.state.model, app.state.database_url = info, url
        enabled = start_loop if start_loop is not None else os.environ.get("SCORER_LOOP", "0") == "1"
        app.state.loop_enabled, app.state.loop_thread, app.state.scorer = enabled, None, None
        stop = threading.Event()
        if enabled:
            app.state.scorer = scorer_factory(info, url)
            app.state.loop_thread = threading.Thread(target=run_loop, args=(app.state.scorer, stop), daemon=True,
                                                     name="scoring-loop")
            app.state.loop_thread.start()
        yield
        stop.set()
        if app.state.loop_thread is not None:
            app.state.loop_thread.join(timeout=5)

    app = FastAPI(title="tripwire-scorer", lifespan=lifespan)

    @app.get("/health")
    def health():
        info = app.state.model
        thread = app.state.loop_thread
        loop = {"enabled": app.state.loop_enabled, "alive": bool(thread and thread.is_alive()),
                "processed": getattr(app.state.scorer, "processed", 0)}
        body = {"model_version": info.model_version, "manifest": "verified", "loop": loop}
        if loop["enabled"] and not loop["alive"]:
            return JSONResponse(status_code=503, content={**body, "status": "error", "db": "not checked"})
        try:
            with connect(app.state.database_url, connect_timeout=3) as conn:
                conn.execute("SELECT 1")
        except Exception as exc:  # report, do not crash: compose marks the container unhealthy
            return JSONResponse(status_code=503, content={**body, "status": "error", "db": str(exc)})
        return {**body, "status": "ok", "db": "ok"}

    @app.get("/reconcile")
    def reconcile_view():
        """Replayed transactions (labels) without a score for this model. Catches events that never
        reached events:fanout (for example upstream's sweeper re-publishes to events:stream only).
        In-flight events show up here for a few seconds."""
        import reconcile

        with connect(app.state.database_url, connect_timeout=3) as conn:
            return reconcile.reconcile(conn, app.state.model.model_version)

    @app.get("/model_version")
    def model_version():
        info = app.state.model
        return {"model_version": info.model_version, "model_dir": str(info.model_dir),
                "versions": info.versions, "git_sha": info.meta.get("git_sha"),
                "calibration": info.threshold.get("calibration"), "predict_threads": info.predict_threads}

    return app


app = create_app()
