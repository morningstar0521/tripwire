"""Static checks on docker-compose.yml, Dockerfiles and .dockerignore ."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def test_services_that_import_shared_code_build_from_repo_root():
    s = compose()
    assert s["scorer"]["build"] == {"context": ".", "dockerfile": "scoring-service/Dockerfile"}
    assert s["replayer"]["build"] == {"context": ".", "dockerfile": "replayer/Dockerfile"}


def test_scorer_defaults_to_fixture_model_and_mounts_artifacts_read_only():
    scorer = compose()["scorer"]
    assert scorer["environment"]["MODEL_DIR"] == "${TW_MODEL_DIR:-/opt/tripwire/fixture-model}"
    assert "./artifacts:/models:ro" in scorer["volumes"]


def test_tripwire_services_have_healthchecks_and_replayer_is_profiled():
    s = compose()
    for name in ["postgres", "redis", "scorer", "dashboard"]:
        assert "healthcheck" in s[name], name
    assert s["replayer"]["profiles"] == ["replay"]
    assert s["dashboard"]["depends_on"]["scorer"] == {"condition": "service_healthy"}


def test_docker_build_context_excludes_data_and_artifacts():
    ignore = {line.strip().rstrip("/") for line in (ROOT / ".dockerignore").read_text().splitlines()}
    assert {"data", "artifacts", ".venv", ".git"} <= ignore


def test_dockerfiles_copy_only_named_source_dirs():
    for dockerfile in ["scoring-service/Dockerfile", "dashboard/Dockerfile", "replayer/Dockerfile"]:
        copies = [ln.split()[1:-1] for ln in (ROOT / dockerfile).read_text().splitlines() if ln.startswith("COPY ")]
        sources = [src for srcs in copies for src in srcs]
        assert sources, dockerfile
        assert not any(src in {".", "./"} or src.startswith(("data", "artifacts")) for src in sources), dockerfile


def test_scorer_image_pins_training_versions():
    reqs = (ROOT / "scoring-service/requirements.txt").read_text()
    for pin in ["scikit-learn==1.9.1", "lightgbm==4.7.0", "pandas==3.1.2", "numpy==2.5.5"]:
        assert pin in reqs


def test_db_init_points_at_scorer_migrations():
    text = (ROOT / "db/init/00-create-tripwire-db.sql").read_text()
    assert "scoring-service/migrations" in text and "db/migrations" not in text


def test_postgres_healthcheck_uses_tcp():
    """The postgres image answers on its unix socket during first-start init, before TCP is up.
    A socket-only pg_isready marks it healthy too early and the scorer's first connect fails."""
    test = " ".join(compose()["postgres"]["healthcheck"]["test"])
    assert "-h 127.0.0.1" in test


def test_smoke_dumps_logs_when_compose_up_fails():
    smoke = (ROOT / "scripts/smoke.sh").read_text()
    assert '$DC up -d --build || fail' in smoke


def test_images_make_copied_files_readable_before_dropping_root():
    """Host files can be 0600 (they are on macOS here); COPY keeps that mode, so the
    non-root user could not read them (PermissionError on /app/training/dataset.py)."""
    for dockerfile in ["scoring-service/Dockerfile", "dashboard/Dockerfile", "replayer/Dockerfile"]:
        lines = (ROOT / dockerfile).read_text().splitlines()
        user_at = next(i for i, ln in enumerate(lines) if ln.startswith("USER "))
        last_copy = max(i for i, ln in enumerate(lines) if ln.startswith("COPY "))
        chmod_at = [i for i, ln in enumerate(lines) if "chmod -R a+rX /app" in ln]
        assert chmod_at and last_copy < chmod_at[-1] < user_at, dockerfile


def test_replayer_defaults_to_fixture_data_and_writes_labels():
    rep = compose()["replayer"]
    env = rep["environment"]
    assert env["DATA_DIR"] == "${TW_DATA_DIR:-/opt/tripwire/fixture-data}"
    assert env["DATABASE_URL"].endswith("/tripwire")
    assert "./data:/data:ro" in rep["volumes"]
    assert rep["depends_on"]["scorer"] == {"condition": "service_healthy"}


def test_scorer_loop_is_on_in_compose():
    assert compose()["scorer"]["environment"]["SCORER_LOOP"] == "1"


def test_scripts_rebuild_the_profiled_replayer():
    """`compose up --build` skips services behind an inactive profile, so `run` would reuse a stale replayer image."""
    assert '$DC --profile replay --profile shadow build' in (ROOT / "scripts/smoke.sh").read_text()
    assert '$DC --profile replay build' in (ROOT / "scripts/drift_demo.sh").read_text()
    assert "docker compose --profile replay run --build --rm replayer" in (ROOT / "Makefile").read_text()


def test_shadow_scorer_is_a_profiled_challenger_on_its_own_group():
    s = compose()["scorer-shadow"]
    env = s["environment"]
    assert s["profiles"] == ["shadow"]
    assert s["build"] == compose()["scorer"]["build"]
    assert env["CONSUMER_GROUP"] == "fraud-shadow" and env["ROLE"] == "challenger"
    assert env["MODEL_DIR"] == "${TW_CHALLENGER_DIR:-/opt/tripwire/fixture-challenger}"
    assert "ports" not in s  # internal only; the champion owns :8000
    assert compose()["scorer"]["environment"]["CHALLENGER_MODEL_DIR"] == \
        "${TW_CHALLENGER_DIR:-/opt/tripwire/fixture-challenger}"


def test_env_example_documents_every_compose_variable():
    import re

    used = set(re.findall(r"\$\{([A-Z_]+)", (ROOT / "docker-compose.yml").read_text()))
    example = (ROOT / ".env.example").read_text()
    documented = set(re.findall(r"^#?\s*([A-Z_]+)=", example, re.M))
    assert used <= documented, used - documented


def test_make_help_is_the_default_and_lists_targets():
    import subprocess

    out = subprocess.run(["make", "-s", "--no-print-directory"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    for target in ["smoke", "data", "m2", "replay", "drift", "retrain-cycle", "latency", "showcase", "help"]:
        assert f"  {target} " in out, target


def test_relay_sweeper_timing_is_overridable_with_upstream_defaults():
    relay = compose()["ep-relay"]["environment"]
    assert relay["FANOUT_STREAM"] == "events:fanout"
    assert relay["SWEEP_INTERVAL_MS"] == "${SWEEP_INTERVAL_MS:-30000}"
    assert relay["SWEEP_STALE_MS"] == "${SWEEP_STALE_MS:-120000}"
    assert relay["BACKOFF_CAP_MS"] == "${BACKOFF_CAP_MS:-30000}"   # upstream requires SWEEP_STALE_MS > BACKOFF_CAP_MS


def test_redis_wipe_check_script():
    import subprocess

    script = ROOT / "scripts/wipe_check.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    s = script.read_text()
    assert "FLUSHDB" in s and "redis-cli -n 0" in s            # wipe the streams only, never the feature store (db 1)
    assert "--profile replay --profile shadow build" in s     # up --build skips profiled services
    assert "WIPE CHECK OK" in s
    assert "\nwipe-check:" in (ROOT / "Makefile").read_text()


def test_throughput_script():
    import subprocess

    script = ROOT / "scripts/throughput.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    s = script.read_text()
    assert "--profile replay --profile shadow build" in s
    assert "THROUGHPUT" in s
    assert "\nthroughput:" in (ROOT / "Makefile").read_text()


def test_scorer_ceiling_script():
    import subprocess

    script = ROOT / "scripts/scorer_ceiling.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    s = script.read_text()
    assert "--profile replay build scorer replayer" in s     # only what it uses: no dashboard, no shadow scorer
    assert "$DC up -d scorer ep-relay ep-worker" in s   # the relay is not a scorer dependency but fills the stream
    assert s.index("$DC stop scorer") < s.index("run --rm --no-deps -T replayer") < s.index("$DC start scorer")   # backlog, then drain
    assert "XLEN events:fanout" in s and "SCORER CEILING" in s
    assert "\nscorer-ceiling:" in (ROOT / "Makefile").read_text()
