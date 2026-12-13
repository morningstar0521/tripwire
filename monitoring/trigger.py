"""Performance-drift rules (DRIFT_SHADOW_RETRAIN): recall at the cost threshold on matured labels.

Recent = the last TRIGGER_WINDOW champion scores whose labels have matured (matured_at <= now()).
Baseline = the model's recall at the cost threshold on the val window (reference_stats.json
val_performance, written by training.package). Note: val was also used for early stopping, so the
baseline is slightly optimistic; a drop is partly expected even without drift.
Relative drop >= 5%  -> recall_review
Relative drop >= 10% -> rollback (to PREVIOUS_MODEL_DIR) if a previous version exists, else recall_review
                        with rollback_unavailable. Rollback itself is a manual config change.
PSI rules live in monitoring.drift. Every rule firing writes decisions_log with inputs and thresholds.

Usage (inside the scorer container): python -m monitoring.trigger
Env: MODEL_DIR, DATABASE_URL, PREVIOUS_MODEL_DIR (optional), TRIGGER_WINDOW (5000), TRIGGER_MIN_POSITIVES (50)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from training.package import model_version, verify_manifest

REVIEW, ROLLBACK = 0.05, 0.10


class TriggerStore:
    def __init__(self, connect, url: str):
        self.conn = connect(url, autocommit=True, connect_timeout=5)

    def matured_decisions(self, model_version: str, n: int) -> list[tuple[str, int]]:
        return [(d, int(y)) for d, y in self.conn.execute(
            "SELECT s.decision, l.label FROM scores s JOIN labels l ON l.transaction_id = s.transaction_id"
            " WHERE s.model_version = %s AND s.role = 'champion' AND l.matured_at <= now()"
            " ORDER BY s.id DESC LIMIT %s", (model_version, n)).fetchall()]

    def log_decision(self, rule: str, detail: dict) -> None:
        self.conn.execute("INSERT INTO decisions_log (rule, detail) VALUES (%s, %s::jsonb)", (rule, json.dumps(detail)))


def evaluate_recall(rows: list[tuple[str, int]], val_recall: float, previous: str | None,
                    min_positives: int = 50) -> dict:
    positives = sum(1 for _, y in rows if y == 1)
    base = {"n": len(rows), "positives": positives, "val_recall": val_recall}
    if positives < min_positives:
        return {**base, "status": "not_enough_matured_labels", "min_positives": min_positives}
    if val_recall <= 0:  # relative drop is undefined
        return {**base, "status": "no_baseline"}
    recall = sum(1 for d, y in rows if y == 1 and d == "review") / positives
    drop = (val_recall - recall) / val_recall
    out = {**base, "status": "ok", "recall": recall, "relative_drop": drop, "rule": None}
    if drop >= ROLLBACK and previous:
        out.update(rule="rollback", rollback_to=previous)
    elif drop >= ROLLBACK:
        out.update(rule="recall_review", rollback_unavailable=True)
    elif drop >= REVIEW:
        out.update(rule="recall_review")
    return out


def run_trigger(model_dir, store, previous: str | None = None, window: int = 5000, min_positives: int = 50) -> dict:
    model_dir = Path(model_dir)
    verify_manifest(model_dir)
    ref = json.loads((model_dir / "reference_stats.json").read_text())
    mv = model_version(model_dir)
    out = {"model_version": mv, "previous_model_version": previous, "window": window,
           **evaluate_recall(store.matured_decisions(mv, window), ref["val_performance"]["recall_at_cost_threshold"],
                             previous, min_positives)}
    if out.get("rule"):
        store.log_decision(out["rule"], {**out, "thresholds": {"recall_review": REVIEW, "rollback": ROLLBACK},
                                         "baseline_window": "val", "metric": "recall at the cost threshold"})
    return out


def main() -> None:
    import psycopg

    env = os.environ
    prev_dir = env.get("PREVIOUS_MODEL_DIR")
    previous = model_version(prev_dir) if prev_dir and (Path(prev_dir) / "MANIFEST.sha256").exists() else None
    out = run_trigger(env["MODEL_DIR"], TriggerStore(psycopg.connect, env["DATABASE_URL"]), previous,
                      window=int(env.get("TRIGGER_WINDOW", "5000")),
                      min_positives=int(env.get("TRIGGER_MIN_POSITIVES", "50")))
    if out["status"] != "ok":
        print(f"RECALL {out['status']}: {out['positives']} matured fraud labels, val recall {out['val_recall']}")
        return
    print(f"RECALL model={out['model_version']} matured n={out['n']} fraud={out['positives']}: recall at cost "
          f"threshold {out['recall']:.4f} vs val {out['val_recall']:.4f} (relative drop {out['relative_drop']:+.1%})")
    print(f"RULE {out['rule'] or 'none'}" + (" (no previous version to roll back to)"
                                              if out.get("rollback_unavailable") else ""))


if __name__ == "__main__":
    main()
