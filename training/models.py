"""Objects that get pickled (joblib) by one command and loaded by another.

They live here, in a module that is never run as __main__, so a pickle always
refers to training.models.<name> and loads in any process.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


class Calibrator:
    def __init__(self, method: str):
        if method not in {"isotonic", "platt"}:
            raise ValueError(method)
        self.method = method
        self.model = None

    @staticmethod
    def _logit(s):
        s = np.clip(np.asarray(s, dtype=float), EPS, 1 - EPS)
        return np.log(s / (1 - s)).reshape(-1, 1)

    def fit(self, raw, y):
        if self.method == "isotonic":
            self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, y)
        else:
            self.model = LogisticRegression().fit(self._logit(raw), y)
        return self

    def predict(self, raw):
        if self.method == "isotonic":
            return np.clip(self.model.predict(np.asarray(raw, dtype=float)), 0.0, 1.0)
        return self.model.predict_proba(self._logit(raw))[:, 1]


def to_object(frame: pd.DataFrame) -> pd.DataFrame:
    """LR one-hot input: categories -> plain objects, missing -> 'missing'."""
    return frame.astype(object).where(frame.notna(), "missing")
