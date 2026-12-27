"""Label-delay simulation: how long after the fact does the recall rule fire when fraud labels mature late?

Every live demo used LABEL_DELAY=0. Real fraud labels arrive late: a fraud report can take days, a chargeback
weeks. This SIMULATION replays the champion's real review decisions on the test window in transaction-time order,
gives every label a delay from a scenario, and evaluates the live recall rule (monitoring.trigger.evaluate_recall:
same thresholds, same minimum positives, same "last N matured decisions" window) every STEP of simulated time,
seeing only the labels that have matured by then. It reports when the rule first fires per scenario and the extra
detection delay compared with immediate labels.

Why recall: it needs only fraud labels. A legitimate transaction is confirmed only when its dispute window
closes (months), so a precision-based rule would be far slower. Caveat: early-reported fraud may differ from
fraud found by chargebacks, so a fast-label subset can be a biased sample.

Scenarios (delays for fraud labels; non-fraud rows mature at the same time, which does not affect recall):
  immediate   0                                        (what every demo used)
  fixed_7d    7 days
  chargeback  lognormal, median 30 days, sigma 0.5     (about 13 to 70 days for the middle 95%)
  mixed       30% fast reports (exponential, mean 2 days) + 70% chargeback as above

Usage: python -m monitoring.label_delay [--processed data/processed] [--champion artifacts/champion]
       [--report reports/label_delay.md] [--window 5000] [--min-positives 50] [--seeds 5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from monitoring.trigger import evaluate_recall

DAY = 86_400.0
STEP = 0.25 * DAY
SCENARIOS = ("immediate", "fixed_7d", "chargeback", "mixed")
CHARGEBACK_MEDIAN_DAYS, CHARGEBACK_SIGMA = 30.0, 0.5
FAST_SHARE, FAST_MEAN_DAYS = 0.30, 2.0


def sample_delays(scenario: str, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(labels)
    if scenario == "immediate":
        return np.zeros(n)
    if scenario == "fixed_7d":
        return np.full(n, 7 * DAY)
    chargeback = rng.lognormal(np.log(CHARGEBACK_MEDIAN_DAYS), CHARGEBACK_SIGMA, n) * DAY
    if scenario == "chargeback":
        return chargeback
    if scenario == "mixed":
        fast = rng.random(n) < FAST_SHARE
        return np.where(fast, rng.exponential(FAST_MEAN_DAYS, n) * DAY, chargeback)
    raise ValueError(f"unknown scenario {scenario!r}")


def matured_decisions(t, labels, flagged, delays, at: float, window: int) -> list[tuple[str, int]]:
    """The live rule's view at time `at`: the most recent `window` decisions (by transaction time) whose labels
    have matured. Never includes a label before it matures."""
    t = np.asarray(t, dtype=float)
    order = np.argsort(t, kind="stable")
    mature = (t + np.asarray(delays, dtype=float))[order] <= at
    picked = order[mature][-window:]
    labels, flagged = np.asarray(labels).astype(int), np.asarray(flagged, dtype=bool)
    return [("review" if flagged[i] else "clear", int(labels[i])) for i in picked]


def rule_fires(rows, val_recall: float, min_positives: int) -> bool:
    return evaluate_recall(rows, val_recall, None, min_positives).get("rule") is not None


def first_fire(t, labels, flagged, delays, *, val_recall: float, window: int, min_positives: int,
               step: float = STEP) -> float | None:
    """Earliest grid time (absolute, same units as t) at which the recall rule fires, or None."""
    t = np.asarray(t, dtype=float)
    start, end = float(t.min()), float((t + np.asarray(delays, dtype=float)).max())
    for k in range(int(np.ceil((end - start) / step)) + 1):
        at = start + k * step
        if rule_fires(matured_decisions(t, labels, flagged, delays, at, window), val_recall, min_positives):
            return at
    return None


def first_evaluable(t, labels, delays, *, min_positives: int, step: float = STEP) -> float | None:
    """Earliest grid time with at least min_positives matured fraud labels (the rule can say anything at all)."""
    t, labels = np.asarray(t, dtype=float), np.asarray(labels).astype(int)
    mature_times = np.sort((t + np.asarray(delays, dtype=float))[labels == 1])
    if len(mature_times) < min_positives:
        return None
    start = float(t.min())
    return start + np.ceil((mature_times[min_positives - 1] - start) / step) * step


def simulate(t, labels, flagged, *, val_recall: float, window: int, min_positives: int, seeds: int,
             step: float = STEP) -> dict[str, list[dict]]:
    t, labels = np.asarray(t, dtype=float), np.asarray(labels).astype(int)
    start, end = float(t.min()), float(t.max())
    out = {}
    for name in SCENARIOS:
        runs = []
        for seed in range(1 if name in ("immediate", "fixed_7d") else seeds):
            delays = sample_delays(name, labels, np.random.default_rng(seed))
            fired = first_fire(t, labels, flagged, delays, val_recall=val_recall, window=window,
                               min_positives=min_positives, step=step)
            ready = first_evaluable(t, labels, delays, min_positives=min_positives, step=step)
            positives = labels == 1
            runs.append({
                "fire_days": None if fired is None else (fired - start) / DAY,
                "evaluable_days": None if ready is None else (ready - start) / DAY,
                "labels_by_window_end": float(((t + delays)[positives] <= end).mean()) if positives.any() else 0.0,
            })
        out[name] = runs
    return out


def _summary(values) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "never"
    med = float(np.median(vals))
    rng = f" ({min(vals):.1f} to {max(vals):.1f})" if len(vals) > 1 and max(vals) - min(vals) > 0.05 else ""
    missing = f", never in {len(values) - len(vals)} of {len(values)}" if len(vals) < len(values) else ""
    return f"{med:.1f}{rng}{missing}"


def render(results: dict, *, window_days: float, n: int, n_fraud: int, val_recall: float, window: int,
           min_positives: int, seeds: int) -> str:
    base = [r["fire_days"] for r in results["immediate"]]
    base_fire = base[0]
    lines = [
        "# Label delay: when does the recall rule fire?", "",
        f"**SIMULATION** on the test window ({n:,} transactions, {n_fraud:,} fraud, {window_days:.1f} days of "
        "transaction time) with the champion's real review decisions. Label delays are drawn from assumed "
        "scenarios, not measured. The rule is the live one (`monitoring.trigger.evaluate_recall`): last "
        f"{window:,} matured decisions, at least {min_positives} matured fraud labels, recall at the cost threshold "
        f"vs val {val_recall:.3f}, fires at a 5% relative drop. Evaluated every 6 hours of simulated time; random "
        f"scenarios run {seeds} seeds (median, range in brackets). Days are counted from the first test transaction.",
        "",
        "| Scenario | Delay for fraud labels | Fraud labels matured by the end of traffic | Rule can first evaluate (day) "
        "| Rule first fires (day) | Extra delay vs immediate (days) |",
        "|---|---|---|---|---|---|",
    ]
    desc = {"immediate": "none", "fixed_7d": "7 days",
            "chargeback": f"lognormal, median {CHARGEBACK_MEDIAN_DAYS:g} d",
            "mixed": f"{FAST_SHARE:.0%} fast (mean {FAST_MEAN_DAYS:g} d) + {1 - FAST_SHARE:.0%} chargeback"}
    for name in SCENARIOS:
        runs = results[name]
        cov = float(np.median([r["labels_by_window_end"] for r in runs]))
        extra = ([None if r["fire_days"] is None or base_fire is None else r["fire_days"] - base_fire for r in runs])
        lines.append(f"| {name} | {desc[name]} | {cov:.0%} | {_summary([r['evaluable_days'] for r in runs])} | "
                     f"{_summary([r['fire_days'] for r in runs])} | "
                     f"{'n/a' if name == 'immediate' else _summary(extra)} |")
    lines += [
        "",
        "Reading it: with immediate labels the rule fires as soon as it has enough fraud labels and the drop is "
        "visible. With realistic delays most fraud labels arrive after the traffic they describe, so the same decay "
        "is detected weeks later. Ways to shorten that: proxy labels that arrive early (fraud reports, issuer "
        "alerts, rule hits), input-drift monitoring that needs no labels (PSI), and a smaller minimum-positives "
        "setting at the cost of noisier decisions.", "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    import joblib
    import pandas as pd

    from training.dataset import frame_from_meta
    from training.threshold import flag_for_review
    from training.train import load_lgbm

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--champion", default="artifacts/champion")
    parser.add_argument("--report", default="reports/label_delay.md")
    parser.add_argument("--window", type=int, default=5000)
    parser.add_argument("--min-positives", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args(argv)
    champ = Path(args.champion)
    test = pd.read_parquet(Path(args.processed) / "test.parquet")
    meta = json.loads((champ / "train_meta.json").read_text())
    p = joblib.load(champ / "calibrator.joblib").predict(load_lgbm(champ / "model.txt").predict(frame_from_meta(test, meta)))
    flagged = flag_for_review(p, test["TransactionAmt"].to_numpy(dtype=float))
    t, y = test["TransactionDT"].to_numpy(dtype=float), test["isFraud"].to_numpy().astype(int)
    val_recall = json.loads((champ / "reference_stats.json").read_text())["val_performance"]["recall_at_cost_threshold"]
    results = simulate(t, y, flagged, val_recall=val_recall, window=args.window, min_positives=args.min_positives,
                       seeds=args.seeds)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(results, window_days=(t.max() - t.min()) / DAY, n=len(y), n_fraud=int(y.sum()),
                             val_recall=val_recall, window=args.window, min_positives=args.min_positives,
                             seeds=args.seeds))
    for name, runs in results.items():
        print(name, [r["fire_days"] for r in runs])


if __name__ == "__main__":
    main()
