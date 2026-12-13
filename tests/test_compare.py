"""Offline comparison of champion vs retrained challenger on the test window (aggregates only)."""
from training import compare


def test_compare_writes_report(fixture_model_dir, fixture_challenger_dir, processed_fixture_dir, tmp_path):
    report = tmp_path / "retrain.md"
    out = compare.main(["--champion", str(fixture_model_dir), "--challenger", str(fixture_challenger_dir),
                        "--processed", str(processed_fixture_dir), "--report", str(report)])
    assert out["window"] == "test" and out["rows"] > 0
    for role in ("champion", "challenger"):
        m = out["models"][role]
        assert {"model_version", "pr_auc", "roc_auc", "recall_at_1pct_fpr", "recall_at_cost_threshold"} <= set(m)
    assert out["pr_auc_diff"] == out["models"]["challenger"]["pr_auc"] - out["models"]["champion"]["pr_auc"]
    text = report.read_text()
    assert "latest 7.5% by TransactionDT" in text and out["models"]["challenger"]["model_version"] in text
