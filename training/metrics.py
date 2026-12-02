"""Evaluation metrics. All computed on one window; callers state which."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def recall_at_fpr(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Highest recall (TPR) reachable while FPR <= max_fpr."""
    fpr, tpr, _ = roc_curve(y, scores)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def ranking_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "recall_at_1pct_fpr": recall_at_fpr(y, scores, 0.01),
        "recall_at_0_5pct_fpr": recall_at_fpr(y, scores, 0.005),
    }


def fraud_amount_caught(y: np.ndarray, amount: np.ndarray, flagged: np.ndarray) -> float:
    fraud = y == 1
    total = amount[fraud].sum()
    return float(amount[fraud & flagged].sum() / total) if total > 0 else 0.0


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    table = []
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        table.append({
            "bin_low": float(edges[b]), "bin_high": float(edges[b + 1]), "count": n,
            "mean_predicted": float(p[m].mean()) if n else None,
            "observed_rate": float(y[m].mean()) if n else None,
        })
    return table


def out_of_train_range(train_values: np.ndarray, test_values: np.ndarray) -> np.ndarray:
    """True where a test value is above the largest value seen in train (NaN is never out of range)."""
    upper = np.nanmax(train_values)
    with np.errstate(invalid="ignore"):
        return np.asarray(test_values, dtype=float) > upper
