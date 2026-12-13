"""Replay-based shadow evaluation and the promotion test (criteria fixed in advance).

Champion (group "fraud") and challenger (group "fraud-shadow") score the same events; the
challenger's decisions never feed the review queue. Metrics on all paired events: decision
disagreement rate, challenger-vs-champion score PSI, p95 inference_ms. Metrics needing labels use
only matured labels (labels.matured_at <= now()).

Promotion test (criteria fixed in the design spec before any shadow run). Promote only if all three hold:
  1. bootstrap 95% CI of (challenger PR-AUC - champion PR-AUC), 1,000 paired resamples, is above 0
  2. McNemar on paired review-decision correctness gives p < 0.05 AND the challenger is the better
     side (a significantly worse challenger must never pass)
  3. challenger p95 inference_ms <= 1.5 x champion p95
Every evaluation with enough matured labels writes decisions_log (rule promotion_test).
Label everywhere: "replay-based shadow on historical data".

Usage (inside the scorer container): python -m monitoring.shadow
Env: MODEL_DIR (champion), CHALLENGER_MODEL_DIR, DATABASE_URL, SHADOW_MIN_MATURED (1000)
"""
from __future__ import annotations

import json
import os
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

from monitoring.psi import feature_psi
from training.package import model_version, numeric_reference

LABEL = "replay-based shadow on historical data"
ALPHA, LATENCY_RATIO, RESAMPLES = 0.05, 1.5, 1000


class Pair(NamedTuple):
    champ_score: float
    champ_decision: str
    champ_ms: float
    chal_score: float
    chal_decision: str
    chal_ms: float
    label: int | None
    matured: bool


def mcnemar_p(b: int, c: int) -> float:
    """b: champion right / challenger wrong; c: the reverse. Exact binomial below 25 discordant pairs."""
    if b + c == 0:
        return 1.0
    if b + c < 25:
        return float(stats.binomtest(b, b + c, 0.5).pvalue)
    return float(stats.chi2.sf((abs(b - c) - 1) ** 2 / (b + c), 1))


def bootstrap_pr_auc_diff(rows: list[Pair], n_resamples: int = RESAMPLES, seed: int = 0) -> dict:
    y = np.array([p.label for p in rows])
    a = np.array([p.champ_score for p in rows])
    b = np.array([p.chal_score for p in rows])
    rng = np.random.default_rng(seed)
    diffs, skipped = [], 0
    for _ in range(n_resamples):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            skipped += 1
            continue
        diffs.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(average_precision_score(y, b) - average_precision_score(y, a)), "ci_low": float(lo),
            "ci_high": float(hi), "n_resamples": n_resamples, "skipped": skipped, "seed": seed}


def _recall_precision(rows: list[Pair], role: str) -> dict:
    review = np.array([(p.chal_decision if role == "challenger" else p.champ_decision) == "review" for p in rows])
    y = np.array([p.label == 1 for p in rows])
    tp = int((review & y).sum())
    return {"recall": tp / max(int(y.sum()), 1), "precision": tp / max(int(review.sum()), 1),
            "review_rate": float(review.mean())}


def evaluate(rows: list[Pair], *, min_matured: int = 1000, min_positives: int = 20, n_resamples: int = RESAMPLES,
             seed: int = 0, alpha: float = ALPHA, latency_ratio: float = LATENCY_RATIO) -> dict:
    champ_scores = np.array([p.champ_score for p in rows], dtype=float)
    chal_scores = np.array([p.chal_score for p in rows], dtype=float)
    p95 = {"champion": float(np.percentile([p.champ_ms for p in rows], 95)) if rows else None,
           "challenger": float(np.percentile([p.chal_ms for p in rows], 95)) if rows else None}
    out = {"label": LABEL, "n_paired": len(rows),
           "disagreement_rate": float(np.mean([p.champ_decision != p.chal_decision for p in rows])) if rows else None,
           "score_psi_challenger_vs_champion": feature_psi(numeric_reference(pd.Series(champ_scores)), chal_scores) if rows else None,
           "inference_ms_p95": p95}
    matured = [p for p in rows if p.matured and p.label is not None]
    positives = sum(p.label for p in matured)
    out.update(n_matured=len(matured), matured_positives=positives)
    if len(matured) < min_matured or positives < min_positives:
        return {**out, "status": "not_enough_matured_labels", "min_matured": min_matured,
                "min_positives": min_positives}

    y = np.array([p.label for p in matured])
    out["matured_metrics"] = {
        role: {"pr_auc": float(average_precision_score(y, [getattr(p, f"{k}_score") for p in matured])),
               **_recall_precision(matured, role)}
        for role, k in (("champion", "champ"), ("challenger", "chal"))}

    boot = bootstrap_pr_auc_diff(matured, n_resamples=n_resamples, seed=seed)
    right = lambda decision, label: (decision == "review") == (label == 1)  # noqa: E731
    b = sum(right(p.champ_decision, p.label) and not right(p.chal_decision, p.label) for p in matured)
    c = sum(right(p.chal_decision, p.label) and not right(p.champ_decision, p.label) for p in matured)
    p_value = mcnemar_p(b, c)
    criteria = {
        "pr_auc_ci_above_zero": {**boot, "passed": boot["ci_low"] > 0},
        "mcnemar": {"champion_only_right": b, "challenger_only_right": c, "p_value": p_value, "alpha": alpha,
                    "challenger_better": c > b, "passed": p_value < alpha and c > b},
        "latency": {**p95, "max_ratio": latency_ratio, "passed": p95["challenger"] <= latency_ratio * p95["champion"]},
    }
    return {**out, "status": "ok", "criteria": criteria,
            "decision": "promote" if all(v["passed"] for v in criteria.values()) else "reject"}


class ShadowStore:
    def __init__(self, connect, url: str):
        self.conn = connect(url, autocommit=True, connect_timeout=5)

    def paired_rows(self, champion: str, challenger: str) -> list[Pair]:
        rows = self.conn.execute(
            "SELECT c.score_cal, c.decision, c.inference_ms, h.score_cal, h.decision, h.inference_ms, l.label,"
            " coalesce(l.matured_at <= now(), false)"
            " FROM scores c"
            " JOIN scores h ON h.event_id = c.event_id AND h.model_version = %s AND h.role = 'challenger'"
            " LEFT JOIN labels l ON l.transaction_id = c.transaction_id"
            " WHERE c.model_version = %s AND c.role = 'champion'", (challenger, champion)).fetchall()
        return [Pair(*r) for r in rows]

    def log_decision(self, rule: str, detail: dict) -> None:
        self.conn.execute("INSERT INTO decisions_log (rule, detail) VALUES (%s, %s::jsonb)", (rule, json.dumps(detail)))


def run_shadow(store, champion: str, challenger: str, **kw) -> dict:
    out = {"champion": champion, "challenger": challenger, **evaluate(store.paired_rows(champion, challenger), **kw)}
    if out["status"] == "ok":
        store.log_decision("promotion_test", out)
        if out["decision"] == "promote":  # the switch itself stays a manual, reviewed config change
            store.log_decision("promote", {"from": champion, "to": challenger, "manual_step":
                                           "set TW_MODEL_DIR to the challenger's directory and restart the scorer",
                                           "label": LABEL})
    return out


def main() -> None:
    import psycopg

    env = os.environ
    champion, challenger = model_version(env["MODEL_DIR"]), model_version(env["CHALLENGER_MODEL_DIR"])
    out = run_shadow(ShadowStore(psycopg.connect, env["DATABASE_URL"]), champion, challenger,
                     min_matured=int(env.get("SHADOW_MIN_MATURED", "1000")))
    print(f"SHADOW ({LABEL}) champion={champion} challenger={challenger}")
    print(f"  paired {out['n_paired']}, matured {out['n_matured']} ({out['matured_positives']} fraud), "
          f"disagreement {out['disagreement_rate']}, score PSI {out['score_psi_challenger_vs_champion']}")
    if out["status"] != "ok":
        print(f"  {out['status']}: no promotion test run")
        return
    m, c = out["matured_metrics"], out["criteria"]
    print(f"  PR-AUC champion {m['champion']['pr_auc']:.4f}, challenger {m['challenger']['pr_auc']:.4f}")
    b = c["pr_auc_ci_above_zero"]
    print(f"  1. PR-AUC diff {b['diff']:+.4f}, 95% CI [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]: "
          f"{'pass' if b['passed'] else 'fail'}")
    n = c["mcnemar"]
    print(f"  2. McNemar b={n['champion_only_right']} c={n['challenger_only_right']} p={n['p_value']:.4g}: "
          f"{'pass' if n['passed'] else 'fail'}")
    lat = c["latency"]
    print(f"  3. p95 inference ms champion {lat['champion']:.2f}, challenger {lat['challenger']:.2f}: "
          f"{'pass' if lat['passed'] else 'fail'}")
    print(f"PROMOTION TEST: {out['decision'].upper()}")


if __name__ == "__main__":
    main()
