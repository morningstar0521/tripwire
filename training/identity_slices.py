"""Identity features: how many test rows carry identity data, and where the identity lift comes from.

Identity data (id_* columns, DeviceType, DeviceInfo) exists only for transactions that have a row in
train_identity. The test window is replayed as served, with its real missingness, so offline and online see the same
identity coverage (the parity tests check online == offline scores). This report states that coverage and splits
the champion-vs-no-identity lift into rows WITH identity data and rows WITHOUT it. Within rows without identity data
every identity feature is missing, so identity cannot rank them directly: a consistent lift there is indirect (the
model trained with identity features fits the other features differently), not a direct identity effect.

Usage: python -m training.identity_slices [--processed data/processed] [--pairs 42:DIR:DIR 7:DIR:DIR ...]
       [--report reports/identity_slices.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from training.dataset import identity_columns
from training.velocity_slices import _scores, paired_pr_auc_diff, render_seeds

SLICES = ("identity present", "identity absent")


def has_identity(df: pd.DataFrame) -> np.ndarray:
    cols = identity_columns(df.columns)
    return df[cols].notna().any(axis=1).to_numpy() if cols else np.zeros(len(df), dtype=bool)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--pairs", nargs="+", default=["42:artifacts/champion:artifacts/ablations/no_identity"],
                        help="label:champion_dir:no_identity_dir; the first pair also gets the CI table")
    parser.add_argument("--report", default="reports/identity_slices.md")
    parser.add_argument("--min-positives", type=int, default=30)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args(argv)
    test = pd.read_parquet(Path(args.processed) / "test.parquet")
    y = test["isFraud"].to_numpy().astype(int)
    present = has_identity(test)
    masks = {"all test rows": np.ones(len(y), dtype=bool), SLICES[0]: present, SLICES[1]: ~present}
    kw = dict(resamples=args.resamples, min_positives=args.min_positives)
    per_pair = []
    for label, champ, noid in (p.split(":", 2) for p in args.pairs):
        with_i, without_i = _scores(Path(champ), test), _scores(Path(noid), test)
        per_pair.append((label, [(name, paired_pr_auc_diff(y[m], without_i[m], with_i[m], **kw))
                                 for name, m in masks.items()]))
    first_label, rows = per_pair[0]
    fraud_rate = lambda m: y[m].mean() if m.any() else 0.0  # noqa: E731
    lines = [
        "# Identity features by slice", "",
        "## Identity coverage", "",
        f"Test window: {len(y):,} rows, {int(y.sum()):,} fraud. Rows with any identity data: {int(present.sum()):,} "
        f"({present.mean():.1%}), holding {int(y[present].sum()):,} fraud ({y[present].sum() / max(y.sum(), 1):.1%} "
        f"of all fraud). Fraud rate with identity data {fraud_rate(present):.2%}, without {fraud_rate(~present):.2%}.",
        "The test window is served exactly like this in the replay (same rows, same missingness), so this is the "
        "serving-time coverage.", "",
        f"## Lift by slice (seed {first_label})", "",
        "Lift = PR-AUC of the champion minus PR-AUC of the seed-matched no-identity ablation on the same rows; 95% CI "
        "from a paired bootstrap. Raw scores (ranking only).", "",
        "| Slice | Rows | Fraud | PR-AUC without identity | PR-AUC with identity | Lift | 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in rows:
        if r["status"] != "ok":
            lines.append(f"| {name} | {r['n']:,} | {r['positives']:,} | too few frauds | | | |")
            continue
        lines.append(f"| {name} | {r['n']:,} | {r['positives']:,} | {r['pr_auc_without']:.4f} | "
                     f"{r['pr_auc_with']:.4f} | {r['diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |")
    lines += ["", "Within rows without identity data every identity feature is missing, so identity cannot rank "
              "those rows directly. A lift there that keeps its sign across seeds is indirect: trained with identity "
              "features, the model separates the two populations (very different fraud rates) and fits the other "
              "features better within each.", ""]
    text = "\n".join(lines)
    if len(per_pair) > 1:
        table = [(name, int(m.sum()), int(y[m].sum()), [r[i][1].get("diff") for _, r in per_pair])
                 for i, (name, m) in enumerate(masks.items())]
        text += "\n" + render_seeds(table, [label for label, _ in per_pair]).replace(
            "champion minus no-velocity ablation", "champion minus no-identity ablation").replace(
            "be clearly larger than the no-uid control", "be clearly larger than seed-to-seed variation")
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
