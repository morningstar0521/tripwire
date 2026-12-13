"""End-to-end on the synthetic fixture: prep -> train -> ablation -> calibrate -> evaluate."""
import json

from training import calibrate, evaluate, package, prep, train


def test_pipeline_end_to_end(tmp_path):
    processed, champ, abl = tmp_path / "processed", tmp_path / "champion", tmp_path / "ablations"
    prep.main(["--raw", "fixtures/ieee_like", "--out", str(processed)])
    train.main(["--processed", str(processed), "--out", str(champ)])
    train.main(["--processed", str(processed), "--out", str(abl / "no_velocity"), "--drop-velocity", "--skip-lr"])
    calibrate.main(["--processed", str(processed), "--model-dir", str(champ)])
    report = tmp_path / "results.md"
    evaluate.main(["--processed", str(processed), "--champion", str(champ), "--ablations-dir", str(abl),
                   "--report", str(report)])

    m = json.loads((champ / "metrics.json").read_text())
    assert m["window"] == "test"
    assert m["split_method"] == "time-ordered by TransactionDT"
    assert set(m["split"]["windows"]) == {"train", "val", "cal", "test"}
    assert m["threshold"]["label"].startswith("ASSUMPTION")
    lgbm = m["models"]["lightgbm"]
    for key in ["pr_auc", "roc_auc", "recall_at_1pct_fpr", "recall_at_0_5pct_fpr", "brier_raw", "brier_calibrated",
                "precision_at_cost_threshold", "recall_at_cost_threshold", "fraud_amount_caught", "review_rate"]:
        assert key in lgbm
    assert "logreg" in m["models"]
    assert "no_velocity" in m["ablations"]
    assert m["calibration"]["chosen"] in {"isotonic", "platt"}
    sens = m["sensitivity_out_of_train_range"]
    assert sens["feature"] == "vel_cnt_7d" and sens["n_rows"] >= 0
    assert "Sensitivity" in report.read_text()

    package.main(["--processed", str(processed), "--model-dir", str(champ)])
    package.verify_manifest(champ)
    ref = json.loads((champ / "reference_stats.json").read_text())
    assert 1 <= len(ref["top_features_by_gain"]) <= 10
    assert set(ref["features"]) == set(ref["monitored_features"]) >= set(ref["top_features_by_gain"])
    assert ref["score_reference"]["window"] == "val"
    vp = ref["val_performance"]
    assert vp["window"] == "val" and 0 <= vp["recall_at_cost_threshold"] <= 1 and vp["positives"] > 0
    thr = json.loads((champ / "threshold.json").read_text())
    assert thr["label"].startswith("ASSUMPTION")

    text = report.read_text()
    assert "latest 7.5% by TransactionDT" in text
    assert "ASSUMPTION" in text
    assert (tmp_path / "reliability_test.png").exists()


def test_cli_commands_end_to_end(tmp_path):
    """Run each step as `python -m ...`, the way make runs it. Objects pickled by one
    command (calibrator, LR pipeline) must load in another process."""
    import subprocess
    import sys

    def run(*args):
        subprocess.run([sys.executable, "-m", *args], check=True, capture_output=True, text=True)

    p, c = str(tmp_path / "processed"), str(tmp_path / "champion")
    run("training.prep", "--raw", "fixtures/ieee_like", "--out", p)
    run("training.train", "--processed", p, "--out", c)
    run("training.calibrate", "--processed", p, "--model-dir", c)
    run("training.evaluate", "--processed", p, "--champion", c, "--ablations-dir", str(tmp_path / "none"),
        "--report", str(tmp_path / "r" / "results.md"))
    assert json.loads((tmp_path / "champion" / "metrics.json").read_text())["models"]["logreg"]["pr_auc"] >= 0
