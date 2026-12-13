"""Shadow evaluation and the pre-registered promotion test (DRIFT_SHADOW_RETRAIN)."""
import math

import numpy as np
import pytest
from scipy import stats

from monitoring import shadow


def _rows(n=4000, seed=0, chal_noise=0.3, chal_ms=5.0, matured=True):
    """Paired rows: champion and challenger scores for the same events. Lower noise = better model."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    champ = 1 / (1 + np.exp(-(y * 2.0 + rng.normal(0, 1.0, n) - 3)))
    chal = 1 / (1 + np.exp(-(y * 2.0 + rng.normal(0, chal_noise, n) - 3)))
    return [shadow.Pair(champ_score=float(a), champ_decision="review" if a > 0.12 else "clear", champ_ms=4.0,
                        chal_score=float(b), chal_decision="review" if b > 0.12 else "clear", chal_ms=chal_ms,
                        label=int(t), matured=matured)
            for a, b, t in zip(champ, chal, y)]


def test_mcnemar_exact_and_chi_square():
    assert shadow.mcnemar_p(3, 10) == pytest.approx(stats.binomtest(3, 13, 0.5).pvalue)  # b + c < 25: exact
    b, c = 30, 60
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    assert shadow.mcnemar_p(b, c) == pytest.approx(stats.chi2.sf(chi2, 1))
    assert shadow.mcnemar_p(0, 0) == 1.0


def test_bootstrap_is_paired_and_reproducible():
    rows = _rows()
    a = shadow.bootstrap_pr_auc_diff(rows, n_resamples=200, seed=7)
    b = shadow.bootstrap_pr_auc_diff(rows, n_resamples=200, seed=7)
    assert a == b and a["ci_low"] < a["diff"] < a["ci_high"]


def test_clearly_better_challenger_is_promoted():
    out = shadow.evaluate(_rows(chal_noise=0.2), n_resamples=300)
    assert out["status"] == "ok" and out["decision"] == "promote"
    assert all(out["criteria"][k]["passed"] for k in ("pr_auc_ci_above_zero", "mcnemar", "latency"))
    assert out["label"] == "replay-based shadow on historical data"


def test_worse_challenger_is_rejected():
    out = shadow.evaluate(_rows(chal_noise=2.0), n_resamples=300)
    assert out["decision"] == "reject" and not out["criteria"]["pr_auc_ci_above_zero"]["passed"]


def test_significantly_worse_decisions_fail_mcnemar_even_if_p_is_small():
    good = _rows(chal_noise=0.2)
    flipped = [p._replace(champ_decision=p.chal_decision, chal_decision=p.champ_decision) for p in good]
    out = shadow.evaluate(flipped, n_resamples=100)
    m = out["criteria"]["mcnemar"]
    assert m["p_value"] < 0.05 and m["challenger_better"] is False and m["passed"] is False


def test_slow_challenger_fails_latency():
    out = shadow.evaluate(_rows(chal_noise=0.2, chal_ms=7.0), n_resamples=100)  # 7 > 1.5 x 4
    assert out["criteria"]["latency"]["passed"] is False and out["decision"] == "reject"


def test_unmatured_labels_are_not_used():
    out = shadow.evaluate(_rows(matured=False), n_resamples=100)
    assert out["status"] == "not_enough_matured_labels" and out["n_matured"] == 0
    assert out["n_paired"] == 4000 and "decision" not in out


def test_shadow_metrics_use_all_paired_rows():
    rows = _rows(chal_noise=0.2)
    out = shadow.evaluate(rows, n_resamples=100)
    disagree = sum(p.champ_decision != p.chal_decision for p in rows) / len(rows)
    assert out["disagreement_rate"] == pytest.approx(disagree)
    assert math.isfinite(out["score_psi_challenger_vs_champion"])
    for role in ("champion", "challenger"):
        assert 0 <= out["matured_metrics"][role]["recall"] <= 1 and 0 <= out["matured_metrics"][role]["precision"] <= 1


def test_run_shadow_logs_every_evaluation():
    logged = []

    class Store:
        def paired_rows(self, champion, challenger):
            return _rows(chal_noise=2.0)

        def log_decision(self, rule, detail):
            logged.append((rule, detail))

    out = shadow.run_shadow(Store(), "champion-a", "challenger-b", n_resamples=100)
    [(rule, detail)] = logged
    assert rule == "promotion_test" and detail["decision"] == out["decision"] == "reject"
    assert detail["champion"] == "champion-a" and detail["challenger"] == "challenger-b"


def test_shadow_store_sql(fake_conn):
    store = shadow.ShadowStore(lambda url, **kw: fake_conn, "postgresql://fake/tripwire")
    store.paired_rows("a", "b")
    store.log_decision("promotion_test", {"x": 1})
    sql = " ".join(s for s, _ in fake_conn.calls)
    assert "role = 'challenger'" in sql and "matured_at <= now()" in sql and "INSERT INTO decisions_log" in sql


def test_promote_also_logs_the_promote_action():
    logged = []

    class Store:
        def paired_rows(self, champion, challenger):
            return _rows(chal_noise=0.2)

        def log_decision(self, rule, detail):
            logged.append((rule, detail))

    out = shadow.run_shadow(Store(), "champion-a", "challenger-b", n_resamples=200)
    assert out["decision"] == "promote"
    assert [r for r, _ in logged] == ["promotion_test", "promote"]
    assert logged[1][1] == {"from": "champion-a", "to": "challenger-b", "manual_step":
                            "set TW_MODEL_DIR to the challenger's directory and restart the scorer",
                            "label": shadow.LABEL}
