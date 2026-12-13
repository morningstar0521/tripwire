"""Performance-drift rules: recall at the cost threshold on matured labels vs the val-window recall."""
import pytest

from monitoring import trigger


def _rows(recall, positives=200, negatives=4000):
    hit = round(recall * positives)
    return ([("review", 1)] * hit + [("clear", 1)] * (positives - hit)
            + [("review", 0)] * 100 + [("clear", 0)] * (negatives - 100))


def test_no_drop_no_rule():
    out = trigger.evaluate_recall(_rows(0.70), val_recall=0.70, previous=None)
    assert out["status"] == "ok" and out["rule"] is None and out["relative_drop"] == pytest.approx(0.0)


def test_five_percent_drop_is_recall_review():
    out = trigger.evaluate_recall(_rows(0.655), val_recall=0.70, previous="champion-old")
    assert out["rule"] == "recall_review" and out["relative_drop"] == pytest.approx(0.064, abs=1e-3)


def test_ten_percent_drop_is_rollback_when_a_previous_version_exists():
    out = trigger.evaluate_recall(_rows(0.60), val_recall=0.70, previous="champion-old")
    assert out["rule"] == "rollback" and out["rollback_to"] == "champion-old"


def test_ten_percent_drop_without_previous_version_is_review_only():
    out = trigger.evaluate_recall(_rows(0.60), val_recall=0.70, previous=None)
    assert out["rule"] == "recall_review" and out["rollback_unavailable"] is True


def test_not_enough_matured_positives():
    out = trigger.evaluate_recall(_rows(0.6, positives=10), val_recall=0.7, previous=None)
    assert out["status"] == "not_enough_matured_labels" and "rule" not in out


def test_zero_baseline_is_reported_not_divided():
    out = trigger.evaluate_recall(_rows(0.5), val_recall=0.0, previous=None)
    assert out["status"] == "no_baseline" and "rule" not in out


def test_run_trigger_logs_inputs_and_thresholds(fixture_model_dir):
    import json

    val_recall = json.loads((fixture_model_dir / "reference_stats.json").read_text())["val_performance"][
        "recall_at_cost_threshold"]
    assert val_recall > 0
    logged = []

    class Store:
        def matured_decisions(self, model_version, n):
            return _rows(val_recall / 2)  # 50% relative drop

        def log_decision(self, rule, detail):
            logged.append((rule, detail))

    out = trigger.run_trigger(fixture_model_dir, Store(), previous=None, window=5000)
    [(rule, d)] = logged
    assert rule == out["rule"] == "recall_review"
    assert d["thresholds"] == {"recall_review": 0.05, "rollback": 0.10} and d["baseline_window"] == "val"
    assert d["relative_drop"] == pytest.approx(0.5, abs=0.01) and d["rollback_unavailable"] is True
    assert d["n"] == 4200 and d["positives"] == 200
    assert d["model_version"].startswith("fixture-model-")


def test_trigger_store_sql(fake_conn):
    trigger.TriggerStore(lambda url, **kw: fake_conn, "postgresql://fake/tripwire").matured_decisions("m", 5000)
    sql = fake_conn.calls[0][0]
    assert "matured_at <= now()" in sql and "role = 'champion'" in sql and "ORDER BY s.id DESC LIMIT" in sql
