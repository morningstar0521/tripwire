"""Velocity features by slice: where (if anywhere) do they change ranking quality?"""
import numpy as np
import pandas as pd
import pytest

from training import velocity_slices as vs


def test_slices_split_rows_by_prior_activity_and_cover_everything_once():
    df = pd.DataFrame({"uid": ["a", None, "b", "c", "d", "e"], "vel_cnt_7d": [0, np.nan, 1, 2, 5, 12]})
    masks = vs.slice_masks(df)
    assert list(masks) == list(vs.SLICES)
    assert masks["no uid (velocity not computed)"].tolist() == [False, True, False, False, False, False]
    assert masks["first transaction in 7 days"].tolist() == [True, False, False, False, False, False]
    assert masks["1-2 earlier in 7 days"].tolist() == [False, False, True, True, False, False]
    assert masks["3-9 earlier in 7 days"].tolist() == [False, False, False, False, True, False]
    assert masks["10+ earlier in 7 days"].tolist() == [False, False, False, False, False, True]
    assert (sum(m.astype(int) for m in masks.values()) == 1).all()       # every row in exactly one slice


def test_paired_bootstrap_is_zero_for_identical_scores_and_signs_the_difference():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    a = rng.random(2000) + y * 0.3
    same = vs.paired_pr_auc_diff(y, a, a)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    better = vs.paired_pr_auc_diff(y, a, a + y * 0.5)      # second model ranks fraud higher
    assert better["diff"] > 0 and better["ci_low"] > 0


def test_too_few_frauds_are_reported_not_scored():
    y = np.array([0] * 50 + [1] * 3)
    out = vs.paired_pr_auc_diff(y, np.random.rand(53), np.random.rand(53), min_positives=20)
    assert out["status"] == "too_few_frauds" and out["positives"] == 3


def test_report_on_fixture_models(processed_fixture_dir, tmp_path):
    from training import train

    full, novel = tmp_path / "full", tmp_path / "no_velocity"
    train.main(["--processed", str(processed_fixture_dir), "--out", str(full), "--skip-lr"])
    train.main(["--processed", str(processed_fixture_dir), "--out", str(novel), "--skip-lr", "--drop-velocity"])
    report = tmp_path / "velocity_slices.md"
    vs.main(["--processed", str(processed_fixture_dir), "--champion", str(full), "--no-velocity", str(novel),
             "--report", str(report), "--min-positives", "1", "--resamples", "50"])
    text = report.read_text()
    assert "| Slice |" in text and "all test rows" in text
    for name in vs.SLICES:
        assert f"| {name} |" in text
    assert "TransactionID" not in text


def test_seed_summary_reports_mean_and_sign_agreement():
    out = vs.seed_summary([0.01, 0.02, 0.03])
    assert out["mean"] == pytest.approx(0.02) and out["agree"] == "all +"
    assert vs.seed_summary([-0.03, -0.04, -0.01])["agree"] == "all -"
    assert vs.seed_summary([0.01, -0.02, 0.03])["agree"] == "mixed"
    assert vs.seed_summary([None, 0.01])["n"] == 1


def test_three_seed_report_on_fixture_models(processed_fixture_dir, tmp_path):
    from training import train

    pairs = []
    for seed in (1, 2):
        full, novel = tmp_path / f"full_{seed}", tmp_path / f"novel_{seed}"
        train.main(["--processed", str(processed_fixture_dir), "--out", str(full), "--skip-lr", "--seed", str(seed)])
        train.main(["--processed", str(processed_fixture_dir), "--out", str(novel), "--skip-lr", "--drop-velocity",
                    "--seed", str(seed)])
        pairs.append(f"{seed}:{full}:{novel}")
    report = tmp_path / "velocity_slices.md"
    vs.main(["--processed", str(processed_fixture_dir), "--pairs", *pairs, "--report", str(report),
             "--min-positives", "1", "--resamples", "20"])
    text = report.read_text()
    assert "Across seeds" in text and "| Slice | Rows | Fraud | Lift seed 1 | Lift seed 2 |" in text
