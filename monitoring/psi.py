"""Population Stability Index on the reference bins written by training.package.

Buckets are exactly the reference's: numeric = the train-quantile bins (same bin_index) plus a
missing-value bucket; categorical = the top train values + "__other__" (unseen values) + missing.
PSI = sum((a - e) * ln(a / e)); empty buckets are floored at EPS so the result stays finite.
Bands (DRIFT_SHADOW_RETRAIN): < 0.10 normal, 0.10 - 0.20 monitor, >= 0.20 retrain review.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from training.package import bin_index

EPS = 1e-4
MONITOR, REVIEW = 0.10, 0.20


def reference_vector(ref: dict) -> np.ndarray:
    if ref["kind"] == "numeric":
        return np.array([*ref["proportions"], ref["nan_proportion"]], dtype=float)
    return np.array([*ref["proportions"].values(), ref["nan_proportion"]], dtype=float)


def recent_vector(ref: dict, values) -> np.ndarray:
    n = len(values)
    if ref["kind"] == "numeric":
        x = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").to_numpy(dtype=float)
        missing = np.isnan(x)
        counts = np.bincount(bin_index(x[~missing], ref["edges"]), minlength=len(ref["edges"]) + 1)
        return np.array([*(counts / n), missing.sum() / n], dtype=float)
    keys = list(ref["proportions"])
    index = {k: i for i, k in enumerate(keys)}
    counts = np.zeros(len(keys) + 1)
    for v in values:
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            counts[-1] += 1
        else:
            counts[index.get(str(v), index["__other__"])] += 1
    return counts / n


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = EPS) -> float:
    e = np.maximum(np.asarray(expected, dtype=float), eps)
    a = np.maximum(np.asarray(actual, dtype=float), eps)
    return float(np.sum((a - e) * np.log(a / e)))


def feature_psi(ref: dict, values) -> float:
    return psi(reference_vector(ref), recent_vector(ref, values))


def band(value: float) -> str:
    return "retrain_review" if value >= REVIEW else "monitor" if value >= MONITOR else "normal"
