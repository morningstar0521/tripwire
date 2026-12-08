import json

from training import prep, seed_report, train


def test_seed_report_aggregates_runs(tmp_path):
    processed, runs = tmp_path / "processed", tmp_path / "seeds"
    prep.main(["--raw", "fixtures/ieee_like", "--out", str(processed)])
    for seed in [1, 2, 3]:
        train.main(["--processed", str(processed), "--out", str(runs / f"full_s{seed}"), "--skip-lr", "--seed", str(seed)])
        train.main(["--processed", str(processed), "--out", str(runs / f"no_velocity_s{seed}"), "--skip-lr",
                    "--drop-velocity", "--seed", str(seed)])
    report = tmp_path / "seeds.md"
    seed_report.main(["--processed", str(processed), "--runs", str(runs), "--report", str(report)])
    out = json.loads((runs / "seed_summary.json").read_text())
    assert set(out["configs"]) == {"full", "no_velocity"}
    assert out["configs"]["full"]["seeds"] == [1, 2, 3]
    assert len(out["configs"]["full"]["pr_auc"]) == 3
    assert "mean" in out["configs"]["full"]["summary"]["pr_auc"]
    text = report.read_text()
    assert "n = 3 seeds" in text and "test window" in text


def test_single_seed_has_no_std():
    from training.seed_report import _summary
    assert _summary([0.5])["std"] is None
    assert _summary([0.5, 0.7])["std"] > 0
