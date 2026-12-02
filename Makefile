PY ?= python3
COMP := ieee-fraud-detection
RAW := data/raw

.PHONY: data prep fixture prep-fixture train ablations calibrate evaluate package m2 test

## Download the labelled IEEE-CIS train files with YOUR Kaggle credentials.
## Accept the competition rules on Kaggle first. Data is never committed.
data:
	mkdir -p $(RAW)
	kaggle competitions download -c $(COMP) -f train_transaction.csv -p $(RAW)
	kaggle competitions download -c $(COMP) -f train_identity.csv -p $(RAW)
	cd $(RAW) && for f in *.zip; do [ -e "$$f" ] && unzip -o "$$f" && rm "$$f"; done; true
	ls -l $(RAW)

prep:
	$(PY) -m training.prep --raw $(RAW) --out data/processed

## LR baseline + LightGBM on the time split -> artifacts/champion (gitignored, never published)
train:
	$(PY) -m training.train --out artifacts/champion

ablations:
	$(PY) -m training.train --drop-identity --skip-lr --out artifacts/ablations/no_identity
	$(PY) -m training.train --drop-velocity --skip-lr --out artifacts/ablations/no_velocity

## Calibrate on the cal window, then final numbers on the test window -> reports/results.md
calibrate:
	$(PY) -m training.calibrate --model-dir artifacts/champion

evaluate:
	$(PY) -m training.evaluate

## threshold.json + reference_stats.json + MANIFEST.sha256 (scorer verifies hashes at startup)
package:
	$(PY) -m training.package --model-dir artifacts/champion

## Whole M2 run, in order
m2: train ablations calibrate evaluate package

fixture:
	$(PY) -m fixtures.make_fixture

prep-fixture: fixture
	$(PY) -m training.prep --raw fixtures/ieee_like --out data/processed-fixture

test:
	$(PY) -m pytest -q
