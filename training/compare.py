"""Offline comparison of two packaged models on the test window -> reports/retrain.md (aggregates only).

Ranking metrics on raw LightGBM scores (same convention as reports/results.md); the cost-threshold recall
uses calibrated scores and each model's own threshold.json.

Usage: python -m training.compare --champion artifacts/champion --challenger artifacts/retrained
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from training.dataset import frame_from_meta
from training.metrics import ranking_metrics
from training.package import model_version, verify_manifest
from training.threshold import flag_for_review


def _evaluate(model_dir: Path, test: pd.DataFrame) -> dict:
    from training.train import load_lgbm

    verify_manifest(model_dir)
    meta = json.loads((model_dir / "train_meta.json").read_text())
    thr = json.loads((model_dir / "threshold.json").read_text())
    raw = load_lgbm(model_dir / "model.txt").predict(frame_from_meta(test, meta))
    cal = joblib.load(model_dir / "calibrator.joblib").predict(raw)
    y = test["isFraud"].to_numpy()
    flagged = flag_for_review(cal, test["TransactionAmt"].to_numpy(), thr["C_fn"], thr["C_review"])
    return {"model_version": model_version(model_dir), "train_window": meta["split"]["windows"]["train"],
            **ranking_metrics(y, raw),
            "recall_at_cost_threshold": float((flagged & (y == 1)).sum() / max((y == 1).sum(), 1)),
            "review_rate": float(flagged.mean())}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", default="artifacts/champion")
    parser.add_argument("--challenger", default="artifacts/retrained")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--report", default="reports/retrain.md")
    args = parser.parse_args(argv)
    test = pd.read_parquet(Path(args.processed) / "test.parquet")
    models = {"champion": _evaluate(Path(args.champion), test), "challenger": _evaluate(Path(args.challenger), test)}
    out = {"window": "test", "rows": int(len(test)), "fraud_rate": float(test["isFraud"].mean()), "models": models,
           "pr_auc_diff": models["challenger"]["pr_auc"] - models["champion"]["pr_auc"]}

    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    lines = [
        "# Retrain: offline comparison", "",
        f"Test window = latest 7.5% by TransactionDT ({out['rows']:,} rows, fraud {pct(out['fraud_rate'])}),",
        "unseen by both models. Single training run each. Not production numbers.", "",
        "| | Champion | Retrained challenger |", "|---|---|---|",
        f"| Model version | {models['champion']['model_version']} | {models['challenger']['model_version']} |",
        f"| Train window rows | {models['champion']['train_window']['rows']:,} | "
        f"{models['challenger']['train_window']['rows']:,} |",
    ]
    for key, label, fmt in [("pr_auc", "PR-AUC", "{:.4f}"), ("roc_auc", "ROC-AUC", "{:.4f}"),
                            ("recall_at_1pct_fpr", "Recall @ 1% FPR", None),
                            ("recall_at_cost_threshold", "Recall @ cost threshold (calibrated)", None),
                            ("review_rate", "Review rate @ cost threshold", None)]:
        f = (lambda x: fmt.format(x)) if fmt else pct
        lines.append(f"| {label} | {f(models['champion'][key])} | {f(models['challenger'][key])} |")
    lines += ["", f"PR-AUC diff (challenger - champion): {out['pr_auc_diff']:+.4f}. The promotion decision comes from",
              "the shadow promotion test on replayed events, not from this table.", ""]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines))
    print("\n".join(lines))
    return out


if __name__ == "__main__":
    main()
