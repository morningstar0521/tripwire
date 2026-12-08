"""Seed variance for the LightGBM configs (full, no_identity, no_velocity).

Reads every run dir named <config>_s<seed> under --runs (plus, optionally, the
seed-42 champion and ablation dirs), scores the TEST window with raw LightGBM
scores, and writes mean / std / min / max per config. Small n: report it.

Usage: python -m training.seed_report
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from training.dataset import frame_from_meta
from training.metrics import ranking_metrics
from training.train import load_lgbm

RUN_DIR = re.compile(r"^(?P<config>.+)_s(?P<seed>\d+)$")
METRICS = [("PR-AUC", "pr_auc", False), ("Recall @ 1% FPR", "recall_at_1pct_fpr", True)]


def _summary(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else None,
            "min": float(a.min()), "max": float(a.max())}


def collect(run_dirs: list[tuple[str, int, Path]], test: pd.DataFrame) -> dict:
    y = test["isFraud"].to_numpy()
    configs: dict[str, dict] = {}
    for config, seed, d in sorted(run_dirs, key=lambda t: (t[0], t[1])):
        meta = json.loads((d / "train_meta.json").read_text())
        m = ranking_metrics(y, load_lgbm(d / "model.txt").predict(frame_from_meta(test, meta)))
        c = configs.setdefault(config, {"seeds": [], "dirs": [], **{k: [] for _, k, _ in METRICS}})
        c["seeds"].append(seed)
        c["dirs"].append(str(d))
        for _, k, _ in METRICS:
            c[k].append(m[k])
    for c in configs.values():
        c["summary"] = {k: _summary(c[k]) for _, k, _ in METRICS}
    return configs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--runs", default="artifacts/seeds")
    parser.add_argument("--include", nargs="*", default=[],
                        help="extra run dirs as config:seed:path, e.g. full:42:artifacts/champion")
    parser.add_argument("--report", default="reports/seeds.md")
    args = parser.parse_args(argv)

    runs = Path(args.runs)
    dirs = []
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        m = RUN_DIR.match(d.name)
        if m and (d / "model.txt").exists():
            dirs.append((m["config"], int(m["seed"]), d))
    for item in args.include:
        config, seed, path = item.split(":", 2)
        if (Path(path) / "model.txt").exists():
            dirs.append((config, int(seed), Path(path)))

    test = pd.read_parquet(Path(args.processed) / "test.parquet")
    configs = collect(dirs, test)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "seed_summary.json").write_text(json.dumps({"window": "test", "configs": configs}, indent=2))

    n = {len(c["seeds"]) for c in configs.values()}
    n_label = f"n = {n.pop()} seeds" if len(n) == 1 else f"seeds per config: { {k: len(c['seeds']) for k, c in configs.items()} }"
    lines = ["# Seed variance (LightGBM, raw scores)", "",
             f"test window = latest 7.5% by TransactionDT. {n_label} per config; std uses ddof=1. "
             "Same split and features; only the LightGBM seed changes.", "",
             "| Config | Seeds | PR-AUC mean ± std | PR-AUC range | Recall @ 1% FPR mean ± std |", "|---|---|---|---|---|"]
    for name, c in configs.items():
        pr, rc = c["summary"]["pr_auc"], c["summary"]["recall_at_1pct_fpr"]
        pr_sd = f"{pr['std']:.4f}" if pr["std"] is not None else "n/a"
        rc_sd = f"{rc['std'] * 100:.1f}%" if rc["std"] is not None else "n/a"
        lines.append(f"| {name} | {', '.join(map(str, c['seeds']))} | {pr['mean']:.4f} ± {pr_sd} | "
                     f"{pr['min']:.4f} - {pr['max']:.4f} | {rc['mean'] * 100:.1f}% ± {rc_sd} |")
    if "full" in configs:
        base = configs["full"]["summary"]["pr_auc"]["mean"]
        lines += ["", "Difference in mean PR-AUC vs full:", ""]
        lines += [f"- {name}: {c['summary']['pr_auc']['mean'] - base:+.4f}" for name, c in configs.items() if name != "full"]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
