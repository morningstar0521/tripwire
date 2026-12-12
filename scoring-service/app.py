"""Tripwire scorer (M4 skeleton): /health and /model_version. The scoring loop comes in M5.

Startup refuses to proceed (uvicorn exits) if the model fails its manifest or version
checks, or if the schema cannot be applied. Postgres not
being reachable yet is retried (db_attempts x db_retry_delay) before giving up. Env: MODEL_DIR, DATABASE_URL.
"""
from __future__ import annotations

import logging
import os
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


def create_app(model_dir: str | Path | None = None, database_url: str | None = None,
               connect=psycopg.connect, db_attempts: int = 30, db_retry_delay: float = 2.0) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        info = load_model(Path(model_dir or os.environ["MODEL_DIR"]))  # model first: no DB needed to reject it
        url = database_url or os.environ["DATABASE_URL"]
        with connect_with_retry(connect, url, db_attempts, db_retry_delay) as conn:
            applied = apply_migrations(conn)
        log.warning("model %s loaded; migrations applied: %s", info.model_version, applied or "none")
        app.state.model, app.state.database_url = info, url
        yield

    app = FastAPI(title="tripwire-scorer", lifespan=lifespan)

    @app.get("/health")
    def health():
        info = app.state.model
        body = {"model_version": info.model_version, "manifest": "verified"}
        try:
            with connect(app.state.database_url, connect_timeout=3) as conn:
                conn.execute("SELECT 1")
        except Exception as exc:  # report, do not crash: compose marks the container unhealthy
            return JSONResponse(status_code=503, content={**body, "status": "error", "db": str(exc)})
        return {**body, "status": "ok", "db": "ok"}

    @app.get("/model_version")
    def model_version():
        info = app.state.model
        return {"model_version": info.model_version, "model_dir": str(info.model_dir),
                "versions": info.versions, "git_sha": info.meta.get("git_sha"),
                "calibration": info.threshold.get("calibration")}

    return app


app = create_app()
