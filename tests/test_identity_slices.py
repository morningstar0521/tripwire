"""Identity features: how many test rows carry identity data, and where the identity lift comes from."""
import numpy as np
import pandas as pd

from training import identity_slices as ids


def test_has_identity_means_any_identity_column_is_present():
    df = pd.DataFrame({"TransactionAmt": [1.0, 2.0, 3.0], "id_01": [np.nan, -5.0, np.nan],
                       "DeviceType": [None, None, "mobile"]})
    assert ids.has_identity(df).tolist() == [False, True, True]


def test_report_on_fixture_models(processed_fixture_dir, tmp_path):
    from training import train

    pairs = []
    for seed in (1, 2):
        full, noid = tmp_path / f"full_{seed}", tmp_path / f"noid_{seed}"
        train.main(["--processed", str(processed_fixture_dir), "--out", str(full), "--skip-lr", "--seed", str(seed)])
        train.main(["--processed", str(processed_fixture_dir), "--out", str(noid), "--skip-lr", "--drop-identity",
                    "--seed", str(seed)])
        pairs.append(f"{seed}:{full}:{noid}")
    report = tmp_path / "identity_slices.md"
    ids.main(["--processed", str(processed_fixture_dir), "--pairs", *pairs, "--report", str(report),
              "--min-positives", "1", "--resamples", "20"])
    text = report.read_text()
    assert "Identity coverage" in text and "| identity present |" in text and "| identity absent |" in text
    assert "Across seeds" in text and "TransactionID" not in text
