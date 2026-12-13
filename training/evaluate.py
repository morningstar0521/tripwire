"""Final numbers on the TEST window (latest 7.5% by TransactionDT).

Loads the champion LightGBM + calibrator, the LR baseline and any ablation
models, scores the test window once, and writes:
  <champion>/metrics.json   full record (split, versions, assumptions, metrics)
  <report>                  results table in Markdown (aggregate numbers only)
  reliability_test.png      next to the report (aggregate only)
Every number is computed here; nothing is typed by hand.

Usage: python -m training.evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from training.dataset import frame_from_meta
from training.metrics import fraud_amount_caught, out_of_train_range, ranking_metrics, reliability_table
from training.threshold import ASSUMPTIONS, flag_for_review
from training.train import load_lgbm

SENSITIVITY_FEATURE = "vel_cnt_7d"
WINDOW_LABEL = "test window = latest 7.5% by TransactionDT (time-ordered split, no shuffling)"


def _fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{x * 100:.1f}%" if pct else f"{x:.4f}"


def _plot(table_raw, table_cal, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect")
    for table, name in [(table_raw, "raw LightGBM"), (table_cal, "calibrated")]:
        pts = [(b["mean_predicted"], b["observed_rate"]) for b in table if b["count"]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed fraud rate")
    ax.set_title("Reliability, test window")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--champion", default="artifacts/champion")
    parser.add_argument("--ablations-dir", default="artifacts/ablations")
    parser.add_argument("--report", default="reports/results.md")
    args = parser.parse_args(argv)
    champ, report = Path(args.champion), Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)

    test = pd.read_parquet(Path(args.processed) / "test.parquet")
    y, amt = test["isFraud"].to_numpy(), test["TransactionAmt"].to_numpy(dtype=float)
    meta = json.loads((champ / "train_meta.json").read_text())
    calibration = json.loads((champ / "calibration.json").read_text())

    raw = load_lgbm(champ / "model.txt").predict(frame_from_meta(test, meta))
    p = joblib.load(champ / "calibrator.joblib").predict(raw)
    flagged = flag_for_review(p, amt)
    tp = int((flagged & (y == 1)).sum())
    lgbm = ranking_metrics(y, raw)
    lgbm.update({
        "brier_raw": float(brier_score_loss(y, raw)),
        "brier_calibrated": float(brier_score_loss(y, p)),
        "precision_at_cost_threshold": float(tp / flagged.sum()) if flagged.sum() else None,
        "recall_at_cost_threshold": float(tp / (y == 1).sum()),
        "fraud_amount_caught": fraud_amount_caught(y, amt, flagged),
        "review_rate": float(flagged.mean()),
        "reliability_raw": reliability_table(y, raw),
        "reliability_calibrated": reliability_table(y, p),
    })
    models = {"lightgbm": lgbm}
    scores = {"lightgbm": raw}
    if (champ / "lr.joblib").exists():
        lr = joblib.load(champ / "lr.joblib")
        scores["logreg"] = lr.predict_proba(frame_from_meta(test, meta))[:, 1]
        models["logreg"] = ranking_metrics(y, scores["logreg"])

    # Sensitivity: rows whose feature value is above anything seen in the train window.
    train_col = pd.read_parquet(Path(args.processed) / "train.parquet", columns=[SENSITIVITY_FEATURE])
    oor = out_of_train_range(train_col[SENSITIVITY_FEATURE].to_numpy(), test[SENSITIVITY_FEATURE].to_numpy())
    sensitivity = {"feature": SENSITIVITY_FEATURE, "train_max": float(np.nanmax(train_col[SENSITIVITY_FEATURE])),
                   "n_rows": int(oor.sum()), "fraud_in_rows": int(y[oor].sum()), "excluded": {}}
    keep = ~oor
    if oor.any() and len(np.unique(y[keep])) == 2:
        sensitivity["excluded"] = {name: ranking_metrics(y[keep], sc[keep]) for name, sc in scores.items()}

    ablations = {}
    abl_dir = Path(args.ablations_dir)
    if abl_dir.exists():
        for d in sorted(p_ for p_ in abl_dir.iterdir() if (p_ / "model.txt").exists()):
            a_meta = json.loads((d / "train_meta.json").read_text())
            scores = load_lgbm(d / "model.txt").predict(frame_from_meta(test, a_meta))
            ablations[d.name] = {**ranking_metrics(y, scores), "n_features": len(a_meta["features"]),
                                 "best_iteration": a_meta["lgbm"]["best_iteration"],
                                 "stopped_by": a_meta["lgbm"].get("stopped_by")}

    metrics = {
        "window": "test", "window_label": WINDOW_LABEL, "split_method": meta["split"]["method"],
        "split": meta["split"], "test_rows": int(len(test)), "test_fraud_rate": float(y.mean()),
        "seed": meta["lgbm_params"]["seed"], "versions": meta["versions"], "git_sha": meta["git_sha"],
        "machine": meta["machine"], "lgbm_train": meta["lgbm"], "lr_train": meta.get("lr"),
        "calibration": calibration, "threshold": ASSUMPTIONS, "models": models, "ablations": ablations,
        "sensitivity_out_of_train_range": sensitivity,
        "n_features": len(meta["features"]),
    }
    (champ / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    _plot(lgbm["reliability_raw"], lgbm["reliability_calibrated"], report.parent / "reliability_test.png")

    lr_m = models.get("logreg", {})
    rows = [
        ("PR-AUC", lr_m.get("pr_auc"), lgbm["pr_auc"], False),
        ("ROC-AUC", lr_m.get("roc_auc"), lgbm["roc_auc"], False),
        ("Recall @ 1% FPR", lr_m.get("recall_at_1pct_fpr"), lgbm["recall_at_1pct_fpr"], True),
        ("Recall @ 0.5% FPR", lr_m.get("recall_at_0_5pct_fpr"), lgbm["recall_at_0_5pct_fpr"], True),
    ]
    lines = [
        "# Tripwire offline results", "",
        f"All numbers: {WINDOW_LABEL}.",
        f"Test rows: {len(test):,}; fraud rate {y.mean() * 100:.2f}%. Single training run, seed {metrics['seed']}.",
        f"Generated by `training/evaluate.py` on {meta['machine']} (local). Not production numbers.", "",
        "| Metric | LogReg baseline | LightGBM |", "|---|---|---|",
        *[f"| {n} | {_fmt(a, pct)} | {_fmt(b, pct)} |" for n, a, b, pct in rows],
        "", "## Calibration (LightGBM, test window)", "",
        f"Method chosen on the cal window: **{calibration['chosen']}** "
        f"(Brier on 2nd half of cal: {', '.join(f'{k} {v:.5f}' for k, v in calibration['brier_second_half'].items())}).",
        f"Brier on test: raw {lgbm['brier_raw']:.5f} -> calibrated {lgbm['brier_calibrated']:.5f}. "
        "Reliability diagram: [reliability_test.png](reliability_test.png).",
        "", "## Cost threshold (LightGBM, calibrated, test window)", "",
        f"Rule: review if p * amount * C_fn > (1 - p) * C_review, with C_fn = {ASSUMPTIONS['C_fn']}, "
        f"C_review = {ASSUMPTIONS['C_review']}. **{ASSUMPTIONS['label']}.** Amounts: {ASSUMPTIONS['units']}.", "",
        "| Precision | Recall | Review rate | Fraud amount caught |", "|---|---|---|---|",
        f"| {_fmt(lgbm['precision_at_cost_threshold'], True)} | {_fmt(lgbm['recall_at_cost_threshold'], True)} | "
        f"{_fmt(lgbm['review_rate'], True)} | {_fmt(lgbm['fraud_amount_caught'], True)} |",
    ]
    lines += ["", f"## Sensitivity: rows with {SENSITIVITY_FEATURE} above the train maximum "
              f"({sensitivity['train_max']:.0f})", "",
              f"{sensitivity['n_rows']:,} test rows ({sensitivity['fraud_in_rows']} fraud) have values never seen in train."]
    if sensitivity["excluded"]:
        ex = sensitivity["excluded"]
        lines += ["Same metrics with those rows excluded:", "",
                  "| Metric | LogReg (all) | LogReg (excl.) | LightGBM (all) | LightGBM (excl.) |", "|---|---|---|---|---|"]
        for label, key, pct in [("PR-AUC", "pr_auc", False), ("Recall @ 1% FPR", "recall_at_1pct_fpr", True),
                                ("Recall @ 0.5% FPR", "recall_at_0_5pct_fpr", True)]:
            lr_all, lr_ex = lr_m.get(key), ex.get("logreg", {}).get(key)
            lines.append(f"| {label} | {_fmt(lr_all, pct)} | {_fmt(lr_ex, pct)} | {_fmt(lgbm[key], pct)} | "
                         f"{_fmt(ex['lightgbm'][key], pct)} |")
    if ablations:
        lines += ["", "## Ablations (LightGBM, raw scores, test window)", "",
                  "| Model | Features | PR-AUC | Recall @ 1% FPR | Stopped by |", "|---|---|---|---|---|",
                  f"| full (champion) | {metrics['n_features']} | {_fmt(lgbm['pr_auc'])} | "
                  f"{_fmt(lgbm['recall_at_1pct_fpr'], True)} | {meta['lgbm'].get('stopped_by', '-')} |"]
        lines += [f"| {name} | {a['n_features']} | {_fmt(a['pr_auc'])} | {_fmt(a['recall_at_1pct_fpr'], True)} | "
                  f"{a['stopped_by'] or '-'} |" for name, a in ablations.items()]
    report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
