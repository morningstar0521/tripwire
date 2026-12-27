"""Cost-threshold sensitivity: how the review decision changes when the assumed review cost changes.

The review rule (training.threshold) flags a transaction when  p * amount * C_fn > (1 - p) * C_review.
C_fn and C_review are ASSUMPTIONS: no real business costs exist for this data. This report keeps the
model and its calibrated scores fixed and sweeps C_review (C_fn = 1), so a reader can see the trade-off
instead of one point estimate. It evaluates on the test window and changes nothing: choosing the costs
is a business decision, never something to tune on test.

Cost of a policy = missed fraud amount * C_fn + number of reviews * C_review (TransactionAmt units).
"Review none" and "review all" are the two trivial policies for comparison.

Usage: python -m training.cost_sensitivity [--processed data/processed] [--champion artifacts/champion]
       [--report reports/cost_sensitivity.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from training.dataset import frame_from_meta
from training.metrics import fraud_amount_caught
from training.train import load_lgbm
from training.threshold import ASSUMPTIONS, flag_for_review

DEFAULT_C_REVIEWS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)


def evaluate_costs(y: np.ndarray, p: np.ndarray, amount: np.ndarray, c_review: float, c_fn: float = 1.0) -> dict:
    y = np.asarray(y).astype(int)
    amount = np.asarray(amount, dtype=float)
    flagged = flag_for_review(p, amount, c_fn=c_fn, c_review=c_review)
    fraud = y == 1
    tp = int((flagged & fraud).sum())
    reviews = int(flagged.sum())
    missed = float(amount[fraud & ~flagged].sum())
    return {
        "c_review": float(c_review), "c_fn": float(c_fn), "reviews": reviews, "n": int(len(y)),
        "review_rate": reviews / len(y) if len(y) else 0.0,
        "precision": tp / reviews if reviews else None,
        "recall": tp / int(fraud.sum()) if fraud.any() else None,
        "fraud_amount_caught": fraud_amount_caught(y, amount, flagged),
        "cost": missed * c_fn + reviews * c_review,
        "cost_review_none": float(amount[fraud].sum()) * c_fn,
        "cost_review_all": len(y) * c_review,
    }


def sweep(y, p, amount, c_reviews=DEFAULT_C_REVIEWS, c_fn: float = 1.0) -> list[dict]:
    return [evaluate_costs(y, p, amount, c, c_fn) for c in c_reviews]


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render(rows: list[dict], window: str, n_fraud: int) -> str:
    current = ASSUMPTIONS["C_review"]
    lines = [
        "# Cost-threshold sensitivity", "",
        f"**{ASSUMPTIONS['label']}.** Same model and calibrated scores, {window} "
        f"({rows[0]['n']:,} transactions, {n_fraud:,} fraud). C_fn = 1 (the missed fraud amount is lost); "
        "C_review = fixed cost of one manual review in TransactionAmt units. Nothing here was tuned on test: "
        "the costs are a business choice, and the model's own threshold stays at the assumed C_review = "
        f"{current:g}.", "",
        "Cost = missed fraud amount x C_fn + reviews x C_review. \"vs review none / all\" = cost relative to "
        "never reviewing and to reviewing every transaction (lower is better, 100% = same cost).", "",
        "| C_review | Review rate | Precision | Recall | Fraud amount caught | Cost vs review none | Cost vs review all |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = " (current)" if r["c_review"] == current else ""
        lines.append(
            f"| {r['c_review']:g}{mark} | {_pct(r['review_rate'])} | {_pct(r['precision'])} | {_pct(r['recall'])} | "
            f"{_pct(r['fraud_amount_caught'])} | {_pct(r['cost'] / r['cost_review_none'])} | "
            f"{_pct(r['cost'] / r['cost_review_all'])} |")
    lines += ["", "Reading it: cheaper reviews (top rows) mean more reviews, higher recall and lower precision; dearer "
              "reviews make the rule flag only high-probability or high-amount transactions. A cost above 100% of "
              "\"review none\" means the rule loses to doing nothing at that price: a sign the calibrated "
              "probabilities are off for this window (see the reliability diagram).", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--champion", default="artifacts/champion")
    parser.add_argument("--report", default="reports/cost_sensitivity.md")
    args = parser.parse_args(argv)
    champ = Path(args.champion)
    test = pd.read_parquet(Path(args.processed) / "test.parquet")
    meta = json.loads((champ / "train_meta.json").read_text())
    raw = load_lgbm(champ / "model.txt").predict(frame_from_meta(test, meta))
    p = joblib.load(champ / "calibrator.joblib").predict(raw)
    y, amount = test["isFraud"].to_numpy(), test["TransactionAmt"].to_numpy(dtype=float)
    rows = sweep(y, p, amount)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(rows, "test window (latest 7.5% by TransactionDT)", int((y == 1).sum())))
    for r in rows:
        print(f"C_review={r['c_review']:g} review_rate={r['review_rate']:.4f} precision={r['precision']} "
              f"recall={r['recall']} cost_vs_none={r['cost'] / r['cost_review_none']:.4f}")


if __name__ == "__main__":
    main()
