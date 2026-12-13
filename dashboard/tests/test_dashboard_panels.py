"""Dashboard panels: aggregates only (the snapshot is published; never per-transaction rows)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard import panels, snapshot


def _scores(n=400, seed=0, with_challenger=True):
    rng = np.random.default_rng(seed)
    champ = pd.DataFrame({"id": np.arange(1, n + 1), "event_id": [f"e{i}" for i in range(n)], "role": "champion",
                          "score_cal": rng.random(n), "decision": np.where(rng.random(n) < 0.1, "review", "clear"),
                          "model_version": "champion-aaa"})
    if not with_challenger:
        return champ
    chal = champ.assign(id=champ["id"] + n, role="challenger", score_cal=rng.random(n),
                        decision=np.where(rng.random(n) < 0.1, "review", "clear"), model_version="retrained-bbb")
    return pd.concat([champ, chal], ignore_index=True)


def test_score_hist_shares_sum_to_one_per_role():
    h = panels.score_hist(_scores(), bins=20)
    assert set(h["role"]) == {"champion", "challenger"} and len(h) == 40
    assert h.groupby("role")["share"].sum().tolist() == pytest.approx([1.0, 1.0])
    assert h["bin_low"].min() == 0 and h["bin_high"].max() == 1


def test_score_progress_buckets_scored_events_in_order():
    p = panels.score_progress(_scores(), buckets=10)
    assert set(p.columns) == {"role", "bucket", "p50", "p90", "count"}
    assert p["count"].sum() == 800 and p["bucket"].between(1, 10).all()
    assert (p["p90"] >= p["p50"]).all()


def test_disagreement_pairs_on_event_id():
    s = _scores()
    d = panels.disagreement(s, buckets=4)
    pivot = s.pivot(index="event_id", columns="role", values="decision")
    expected = (pivot["champion"] != pivot["challenger"]).mean()
    assert d["paired"].sum() == 400
    assert d["disagreements"].sum() / d["paired"].sum() == pytest.approx(expected)


def test_disagreement_is_empty_without_a_challenger():
    assert panels.disagreement(_scores(with_challenger=False)).empty


def test_psi_latest_takes_the_newest_window_per_feature():
    psi = pd.DataFrame({"window_end": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-01"], utc=True),
                        "feature": ["card1", "card1", "D15"], "psi": [0.3, 0.05, 0.12]})
    latest = panels.psi_latest(psi)
    assert latest.set_index("feature")["psi"].to_dict() == {"card1": 0.05, "D15": 0.12}
    assert latest.set_index("feature")["band"].to_dict() == {"card1": "normal", "D15": "monitor"}


def test_decision_summaries_keep_only_aggregates():
    d = pd.DataFrame({"created_at": pd.to_datetime(["2026-12-01"] * 4, utc=True),
                      "rule": ["psi_review", "promotion_test", "recall_review", "promote"],
                      "detail": [{"features": [{"feature": "TransactionAmt", "psi": 0.31}],
                                  "scenario": {"scenario": "injected"}},
                                 {"decision": "promote", "challenger": "retrained-bbb"},
                                 {"recall": 0.67, "val_recall": 0.755, "relative_drop": 0.113},
                                 {"from": "champion-aaa", "to": "retrained-bbb"}]})
    out = panels.decision_summaries(d)
    assert out["summary"].tolist() == [
        "TransactionAmt 0.310 (injected)", "promote (challenger retrained-bbb)",
        "recall 0.670 vs val 0.755 (-11.3%)", "champion-aaa -> retrained-bbb"]
    assert list(out.columns) == ["created_at", "rule", "summary"]


def test_snapshot_is_aggregate_only_and_json_ready():
    data = {"scores": _scores(), "psi": pd.DataFrame({"window_end": pd.to_datetime(["2026-12-01"], utc=True),
                                                       "feature": ["card1"], "psi": [0.02]}),
            "decisions": pd.DataFrame(columns=["created_at", "rule", "detail"]),
            "header": {"events_scored": 400, "score_failures": 0, "champion_version": "champion-aaa",
                       "group_lag": {"fraud": 0, "fraud-shadow": 3}}}
    snap = snapshot.build(data, generated_at="2026-12-13T10:00:00+00:00")
    text = json.dumps(snap)
    assert "event_id" not in text and "transaction_id" not in text and '"e1"' not in text
    assert snap["label"].startswith("Snapshot of a local run on 2026-12-13.")
    assert {"header", "score_hist", "score_progress", "disagreement", "psi_latest", "psi_history",
            "decisions"} <= set(snap)
    assert len(snap["score_hist"]) == 40 and snapshot.load(snap)["score_hist"].shape[0] == 40


def test_app_renders_from_a_snapshot(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    data = {"scores": _scores(), "psi": pd.DataFrame({"window_end": pd.to_datetime(["2026-12-01"], utc=True),
                                                       "feature": ["card1"], "psi": [0.02]}),
            "decisions": pd.DataFrame(columns=["created_at", "rule", "detail"]),
            "header": {"events_scored": 400, "score_failures": 0, "champion_version": "champion-aaa",
                       "group_lag": {"fraud": 0}}}
    path = tmp_path / "data.json"
    path.write_text(json.dumps(snapshot.build(data, generated_at="2026-12-13T10:00:00+00:00")))
    monkeypatch.setenv("SNAPSHOT_PATH", str(path))
    app = Path(__file__).resolve().parents[1] / "app.py"  # AppTest resolves relative paths from this file
    at = AppTest.from_file(str(app), default_timeout=30).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "Snapshot of a local run on 2026-12-13" in text


def test_thresholds_match_the_drift_job():
    from monitoring import psi

    assert (panels.MONITOR, panels.REVIEW) == (psi.MONITOR, psi.REVIEW)


def test_snapshot_path_resolution(tmp_path):
    default = tmp_path / "data.json"
    assert snapshot.resolve_path({"SNAPSHOT_PATH": "/x.json"}, default) == "/x.json"
    assert snapshot.resolve_path({}, default) is None                      # no snapshot file: live mode
    default.write_text("{}")
    assert snapshot.resolve_path({}, default) == str(default)              # hosted copy: no DB configured
    assert snapshot.resolve_path({"DATABASE_URL": "postgres://x"}, default) is None   # a DB wins over the file


def test_stretch_falls_back_for_older_streamlit():
    from dashboard import compat

    calls = []

    def new_api(chart, width=None):
        calls.append(("new", width))

    def old_api(chart, use_container_width=False):
        calls.append(("old", use_container_width))

    def int_width_api(chart, width=0, use_container_width=False):  # old st.dataframe: width in pixels
        if not isinstance(width, int):
            raise TypeError("'str' object cannot be interpreted as an integer")
        calls.append(("int", use_container_width))

    compat.stretch(new_api, "chart")
    compat.stretch(old_api, "chart")
    compat.stretch(int_width_api, "chart")
    assert calls == [("new", "stretch"), ("old", True), ("int", True)]


def _loaded(psi_values, decisions, with_challenger=True):
    psi = pd.DataFrame({"window_end": pd.to_datetime(["2026-12-13"] * len(psi_values), utc=True),
                        "feature": list(psi_values), "psi": list(psi_values.values())})
    data = {"scores": _scores(with_challenger=with_challenger), "psi": psi,
            "decisions": pd.DataFrame(decisions, columns=["created_at", "rule", "detail"]),
            "header": {"schema_ready": True, "events_scored": 400, "score_failures": 0,
                       "champion_version": "champion-aaa", "group_lag": {"fraud": 0}}}
    return snapshot.load(snapshot.build(data, generated_at="2026-12-13T10:00:00+00:00"))


def test_takeaways_state_what_the_data_shows():
    t0 = pd.Timestamp("2026-12-13", tz="UTC")
    data = _loaded({"D15": 0.074, "card1": 0.02, "score_cal": 0.005},
                   [(t0, "promotion_test", {"decision": "promote", "challenger": "retrained-bbb"}),
                    (t0, "recall_review", {"recall": 0.67, "val_recall": 0.755, "relative_drop": 0.113})])
    text = " ".join(panels.takeaways(data))
    assert "400 replayed transactions" in text and "challenger" in text
    assert "No input drift" in text and "D15 0.074" in text
    assert "passed the promotion test" in text
    assert "recall 0.670 vs 0.755" in text
    assert "disagree on" in text


def test_takeaways_report_drift_and_rejection():
    t0 = pd.Timestamp("2026-12-13", tz="UTC")
    data = _loaded({"TransactionAmt": 0.31}, [(t0, "promotion_test", {"decision": "reject", "challenger": "x"})],
                   with_challenger=False)
    text = " ".join(panels.takeaways(data))
    assert "TransactionAmt 0.310" in text and "retrain review" in text
    assert "failed the promotion test" in text and "disagree" not in text
