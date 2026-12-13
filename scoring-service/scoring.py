"""One event -> raw score, calibrated score, decision. Same model input as training (frame_from_meta)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from training.dataset import frame_from_meta
from training.threshold import flag_for_review


@dataclass
class Score:
    score_raw: float
    score_cal: float
    decision: str
    inference_ms: float


def model_input(info, row: dict) -> pd.DataFrame:
    features = info.meta["features"]
    frame = pd.DataFrame([{c: row.get(c, np.nan) for c in features}], columns=features)
    return frame_from_meta(frame, info.meta)


def score(info, row: dict) -> Score:
    """inference_ms: features already built -> calibrated score (model input, LightGBM, calibrator)."""
    t0 = time.perf_counter()
    kwargs = {"num_threads": info.predict_threads} if getattr(info, "predict_threads", None) else {}
    raw = float(info.booster.predict(model_input(info, row), **kwargs)[0])
    cal = float(info.calibrator.predict(np.array([raw]))[0])
    ms = (time.perf_counter() - t0) * 1000.0
    thr = info.threshold
    review = bool(flag_for_review(np.array([cal]), np.array([row["TransactionAmt"]]), thr["C_fn"], thr["C_review"])[0])
    return Score(raw, cal, "review" if review else "clear", ms)
