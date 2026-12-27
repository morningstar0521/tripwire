"""Velocity features by slice: does the champion rank fraud better than the seed-matched no-velocity ablation
anywhere? Overall the lift is +0.001 PR-AUC (inside seed noise). Velocity features summarise a uid's recent
activity, so if they help it should be in slices where that activity is unusual: first-seen uids, or uids with many
recent transactions. Rows without a uid get no velocity features at all and act as a control.

Slices use the champion's own test-window features (vel_cnt_7d = earlier transactions of the same uid in the
previous 7 days). Lift = PR-AUC(champion) - PR-AUC(no-velocity ablation) on the same rows, with a paired bootstrap
95% CI (rows resampled together). Raw model scores are compared: ranking metrics do not depend on calibration.
Five slices are tested without a multiple-comparison correction, so a single CI that barely excludes 0 is weak
evidence.

Seeds: the bootstrap CI covers which test rows are sampled, not training-to-training variation. The no-uid control
slice shows how large that variation is, so the report also compares several seed-matched pairs (--pairs
label:champion_dir:no_velocity_dir ...) and shows the lift per seed, the mean and whether all seeds agree in sign.

Usage: python -m training.velocity_slices [--processed data/processed] [--champion artifacts/champion]
       [--no-velocity artifacts/ablations/no_velocity] [--pairs 42:DIR:DIR 7:DIR:DIR ...]
       [--report reports/velocity_slices.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from training.dataset import frame_from_meta
from training.train import load_lgbm

SLICES = ("no uid (velocity not computed)", "first transaction in 7 days", "1-2 earlier in 7 days",
          "3-9 earlier in 7 days", "10+ earlier in 7 days")


def slice_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    has_uid = df["uid"].notna().to_numpy()
    cnt = pd.to_numeric(df["vel_cnt_7d"], errors="coerce").fillna(0).to_numpy()
    return {
        SLICES[0]: ~has_uid,
        SLICES[1]: has_uid & (cnt == 0),
        SLICES[2]: has_uid & (cnt >= 1) & (cnt <= 2),
        SLICES[3]: has_uid & (cnt >= 3) & (cnt <= 9),
        SLICES[4]: has_uid & (cnt >= 10),
    }


def paired_pr_auc_diff(y, without, with_, *, resamples: int = 1000, seed: int = 0, min_positives: int = 30) -> dict:
    """PR-AUC(with_) - PR-AUC(without) on the same rows, paired bootstrap 95% CI."""
    y = np.asarray(y).astype(int)
    a, b = np.asarray(without, dtype=float), np.asarray(with_, dtype=float)
    base = {"n": int(len(y)), "positives": int(y.sum())}
    if y.sum() < min_positives or y.sum() == len(y):
        return {**base, "status": "too_few_frauds"}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(resamples):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            diffs.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {**base, "status": "ok", "pr_auc_without": float(average_precision_score(y, a)),
            "pr_auc_with": float(average_precision_score(y, b)),
            "diff": float(average_precision_score(y, b) - average_precision_score(y, a)),
            "ci_low": float(lo), "ci_high": float(hi)}


def seed_summary(values) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "agree": "n/a"}
    agree = "all +" if all(v > 0 for v in vals) else "all -" if all(v < 0 for v in vals) else "mixed"
    return {"n": len(vals), "mean": float(np.mean(vals)), "agree": agree}


def render_seeds(table: list[tuple[str, int, int, list]], labels: list[str]) -> str:
    head = "| Slice | Rows | Fraud | " + " | ".join(f"Lift seed {lbl}" for lbl in labels) + " | Mean | Sign |"
    lines = ["## Across seeds", "",
             "Lift per seed-matched pair (champion minus no-velocity ablation, same LightGBM seed). A slice effect "
             "that is real should have the same sign for every seed and be clearly larger than the no-uid control.",
             "", head, "|" + "---|" * (len(labels) + 5)]
    for name, n, pos, diffs in table:
        summ = seed_summary(diffs)
        cells = " | ".join("n/a" if d is None else f"{d:+.4f}" for d in diffs)
        mean = "n/a" if summ["mean"] is None else f"{summ['mean']:+.4f}"
        lines.append(f"| {name} | {n:,} | {pos:,} | {cells} | {mean} | {summ['agree']} |")
    return "\n".join(lines) + "\n"


def _scores(model_dir: Path, test: pd.DataFrame) -> np.ndarray:
    meta = json.loads((model_dir / "train_meta.json").read_text())
    return load_lgbm(model_dir / "model.txt").predict(frame_from_meta(test, meta))


def render(rows: list[tuple[str, dict]], n_test: int) -> str:
    lines = [
        "# Velocity features by slice", "",
        f"Test window ({n_test:,} rows). Lift = PR-AUC of the champion minus PR-AUC of the seed-matched no-velocity "
        "ablation on the same rows; 95% CI from a paired bootstrap (1,000 resamples, seed 0). Raw scores (ranking "
        "only). Five slices, no multiple-comparison correction. vel_cnt_7d = earlier transactions of the same uid in "
        "the previous 7 days.", "",
        "| Slice | Rows | Fraud | PR-AUC without velocity | PR-AUC with velocity | Lift | 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in rows:
        if r["status"] != "ok":
            lines.append(f"| {name} | {r['n']:,} | {r['positives']:,} | too few frauds | | | |")
            continue
        sig = " (CI excludes 0)" if r["ci_low"] > 0 or r["ci_high"] < 0 else ""
        lines.append(f"| {name} | {r['n']:,} | {r['positives']:,} | {r['pr_auc_without']:.4f} | "
                     f"{r['pr_auc_with']:.4f} | {r['diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]{sig} |")
    lines += ["", "Rows without a uid get no velocity features, so that slice is a control: its lift reflects only "
              "the two models being trained separately.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--champion", default="artifacts/champion")
    parser.add_argument("--no-velocity", default="artifacts/ablations/no_velocity")
    parser.add_argument("--pairs", nargs="*", default=None,
                        help="label:champion_dir:no_velocity_dir; the first pair also gets the detailed CI table")
    parser.add_argument("--report", default="reports/velocity_slices.md")
    parser.add_argument("--min-positives", type=int, default=30)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args(argv)
    test = pd.read_parquet(Path(args.processed) / "test.parquet")
    pairs = [p.split(":", 2) for p in args.pairs] if args.pairs else [["main", args.champion, args.no_velocity]]
    y = test["isFraud"].to_numpy().astype(int)
    kw = dict(resamples=args.resamples, min_positives=args.min_positives)
    masks = {"all test rows": np.ones(len(y), dtype=bool), **slice_masks(test)}
    per_pair = []
    for label, champ, novel in pairs:
        with_v, without_v = _scores(Path(champ), test), _scores(Path(novel), test)
        per_pair.append((label, [(name, paired_pr_auc_diff(y[m], without_v[m], with_v[m], **kw))
                                 for name, m in masks.items()]))
    rows = per_pair[0][1]
    text = render(rows, len(y))
    if len(per_pair) > 1:
        text = text.replace("# Velocity features by slice\n", f"# Velocity features by slice\n\nDetailed table: seed {per_pair[0][0]}.\n", 1)
        table = [(name, int(m.sum()), int(y[m].sum()), [r[i][1].get("diff") for _, r in per_pair])
                 for i, (name, m) in enumerate(masks.items())]
        text += "\n" + render_seeds(table, [label for label, _ in per_pair])
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text)
    for name, r in rows:
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
