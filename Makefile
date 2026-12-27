# Use the project venv when it exists, so `make` works with or without `source .venv/bin/activate`
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
COMP := ieee-fraud-detection
RAW := data/raw

.PHONY: help data prep fixture prep-fixture train ablations calibrate evaluate package m2 seeds seed-report notebook-check test \
	fixture-model up down smoke replay drift drift-demo challenger shadow shadow-demo trigger retrain-cycle snapshot latency showcase \
	wipe-check throughput cost-sensitivity label-delay scorer-ceiling velocity-slices identity-slices

## Show this list (default target: a bare `make` never starts a download)
help:
	@awk '/^## /{c=substr($$0,4); next} /^[a-zA-Z0-9_-]+:/{split($$1,a,":"); printf "  %-15s %s\n", a[1], c; c=""; next} {c=""}' $(MAKEFILE_LIST)

## Accept the competition rules on Kaggle first. Data is never committed.
## Download the IEEE-CIS train files with your own Kaggle credentials
data:
	mkdir -p $(RAW)
	kaggle competitions download -c $(COMP) -f train_transaction.csv -p $(RAW)
	kaggle competitions download -c $(COMP) -f train_identity.csv -p $(RAW)
	cd $(RAW) && for f in *.zip; do [ -e "$$f" ] && unzip -o "$$f" && rm "$$f"; done; true
	ls -l $(RAW)

## Features + time-ordered split -> data/processed (gitignored)
prep:
	$(PY) -m training.prep --raw $(RAW) --out data/processed

## LR baseline + LightGBM on the time split -> artifacts/champion (gitignored, never published)
train:
	$(PY) -m training.train --out artifacts/champion

## LightGBM without identity / without velocity features (for the ablation table)
ablations:
	$(PY) -m training.train --drop-identity --skip-lr --out artifacts/ablations/no_identity
	$(PY) -m training.train --drop-velocity --skip-lr --out artifacts/ablations/no_velocity

## Calibrate on the cal window, then final numbers on the test window -> reports/results.md
calibrate:
	$(PY) -m training.calibrate --model-dir artifacts/champion

## Final metrics on the test window -> reports/results.md + reliability diagram
evaluate:
	$(PY) -m training.evaluate

## Real data: review rate, precision, recall and cost of the review rule over a range of assumed review costs
cost-sensitivity:
	$(PY) -m training.cost_sensitivity

## Real data: SIMULATED label delays (immediate, 7 d, chargeback, mixed): when does the recall rule fire?
label-delay:
	$(PY) -m monitoring.label_delay

## Real data: identity coverage of the test window + champion vs no-identity ablation with/without identity data (3 seeds)
identity-slices:
	$(PY) -m training.identity_slices --pairs 42:artifacts/champion:artifacts/ablations/no_identity \
	  7:artifacts/seeds/full_s7:artifacts/seeds/no_identity_s7 123:artifacts/seeds/full_s123:artifacts/seeds/no_identity_s123

## Real data: champion vs the seed-matched no-velocity ablation on activity slices (where do velocity features help?)
velocity-slices:
	$(PY) -m training.velocity_slices --pairs 42:artifacts/champion:artifacts/ablations/no_velocity \
	  7:artifacts/seeds/full_s7:artifacts/seeds/no_velocity_s7 123:artifacts/seeds/full_s123:artifacts/seeds/no_velocity_s123

## threshold.json + reference_stats.json + MANIFEST.sha256 (scorer verifies hashes at startup)
package:
	$(PY) -m training.package --model-dir artifacts/champion

## Seed variance: 2 extra seeds per config (seed 42 = champion + ablations). LightGBM only, ~30-40 min.
SEEDS := 7 123
## Seed variance runs (seeds 7 and 123; 42 is the champion)
seeds:
	for s in $(SEEDS); do \
	  $(PY) -m training.train --skip-lr --seed $$s --out artifacts/seeds/full_s$$s && \
	  $(PY) -m training.train --skip-lr --seed $$s --drop-identity --out artifacts/seeds/no_identity_s$$s && \
	  $(PY) -m training.train --skip-lr --seed $$s --drop-velocity --out artifacts/seeds/no_velocity_s$$s || exit 1; \
	done

## Seed variance table -> reports/seeds.md
seed-report:
	$(PY) -m training.seed_report --include full:42:artifacts/champion \
	  no_identity:42:artifacts/ablations/no_identity no_velocity:42:artifacts/ablations/no_velocity

## Run training/notebooks/01_walkthrough.ipynb headless and compare its numbers with metrics.json
notebook-check:
	$(PY) -m training.run_notebook

## Whole training run, in order
m2: train ablations calibrate evaluate package

## Regenerate the synthetic CI fixture (not IEEE-CIS data)
fixture:
	$(PY) -m fixtures.make_fixture

## Prep the synthetic fixture -> data/processed-fixture
prep-fixture: fixture
	$(PY) -m training.prep --raw fixtures/ieee_like --out data/processed-fixture

## Unit, contract, idempotency, crash and parity tests (no Docker, no real data)
test:
	$(PY) -m pytest -q

## Fixture model from synthetic data (the scorer image builds its own copy) -> artifacts/fixture-model
fixture-model:
	$(PY) -m training.fixture_model --out artifacts/fixture-model

## Compose stack. Serves the fixture model unless .env sets TW_MODEL_DIR=/models/champion
up:
	docker compose up -d --build

## Stop the compose stack
down:
	docker compose down

## PSI drift of the last DRIFT_WINDOW scored events vs the train reference (writes drift_reports, decisions_log)
drift:
	docker compose exec -T scorer python -m monitoring.drift

## Real data only (Mac): natural vs INJECTED drift on the first 5,000 test rows, champion model
drift-demo:
	scripts/drift_demo.sh

## Real challenger for shadow: calibrate + package the no-identity ablation (uses data/processed)
challenger:
	$(PY) -m training.calibrate --model-dir artifacts/ablations/no_identity
	$(PY) -m training.package --model-dir artifacts/ablations/no_identity

## Promotion test on paired champion/challenger scores (needs: docker compose --profile shadow up -d)
shadow:
	docker compose exec -T scorer python -m monitoring.shadow

## Real data only (Mac): champion vs no-identity challenger on SHADOW_ROWS (20000) test rows + promotion test
shadow-demo:
	scripts/shadow_demo.sh

## Recall rule (recall at cost threshold on matured labels vs val) -> decisions_log
trigger:
	docker compose exec -T scorer python -m monitoring.trigger

## Real data only (Mac): shifted retrain -> offline compare -> shadow -> promotion test (~20-30 min)
retrain-cycle:
	scripts/retrain_cycle.sh

## Aggregate-only snapshot of every dashboard dataset (for the hosted copy: SNAPSHOT_PATH=snapshot/data.json)
snapshot:
	mkdir -p snapshot
	docker compose exec -T dashboard python snapshot.py > snapshot/data.json
	@echo "wrote snapshot/data.json (aggregates only). Preview: SNAPSHOT_PATH=snapshot/data.json streamlit run dashboard/app.py"

## Real data only (Mac): champion latency at a steady 50/s, default threads vs PREDICT_THREADS=1 (~5 min)
latency:
	scripts/latency.sh

## Real data only (Mac): max sustained throughput, one fresh stack per rate 50/100/200/400/max (~10 min)
throughput:
	scripts/throughput.sh

## Real data only (Mac): the scorer's own ceiling, draining a 20,000-event backlog with no replayer in the way (~5 min)
scorer-ceiling:
	scripts/scorer_ceiling.sh

## Docker, fixture data: two Redis wipes mid-run, every event still scored once (Event Processor v1.2 sweeper)
wipe-check:
	scripts/wipe_check.sh

## Real data only (Mac): one showcase run (champion + retrained challenger) -> snapshot/data.json (~15-20 min)
showcase:
	scripts/showcase.sh

## Replay rows through the Event Processor (fixture by default; .env TW_DATA_DIR + REPLAY_WINDOW for real data)
replay:
	docker compose --profile replay run --build --rm replayer

## Clean build, every service up, replay 1,000 fixture rows end to end, then down -v (needs Docker)
smoke:
	scripts/smoke.sh
