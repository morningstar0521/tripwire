"""Amount-aware cost threshold for the review decision.

Flag for review if  p * a * C_fn > (1 - p) * C_review,
i.e.  p > C_review / (C_review + a * C_fn).
p = calibrated fraud probability, a = TransactionAmt.
C_fn and C_review are ASSUMPTIONS (no real business costs exist for this data).
"""
from __future__ import annotations

import numpy as np

ASSUMPTIONS = {
    "label": "ASSUMPTION: illustrative costs, not from a real business",
    "C_fn": 1.0,       # share of the transaction amount lost when fraud is missed
    "C_review": 5.0,   # fixed cost of one manual review, in TransactionAmt units
    "units": "TransactionAmt units (IEEE-CIS amounts relabelled, not real INR)",
}


def threshold_for_amount(amount, c_fn: float = ASSUMPTIONS["C_fn"], c_review: float = ASSUMPTIONS["C_review"]):
    return c_review / (c_review + np.asarray(amount, dtype=float) * c_fn)


def flag_for_review(p: np.ndarray, amount: np.ndarray, c_fn: float = ASSUMPTIONS["C_fn"],
                    c_review: float = ASSUMPTIONS["C_review"]) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    a = np.asarray(amount, dtype=float)
    return p * a * c_fn > (1.0 - p) * c_review
