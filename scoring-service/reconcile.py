"""Every replayed transaction should end with a score (or a score_failures row).

labels has one row per transaction the replayer posted successfully, so
labels minus scores = events that never got scored, whatever the reason.
"""
from __future__ import annotations

SAMPLE = 20

COUNTS = """
SELECT (SELECT count(*) FROM labels),
       (SELECT count(DISTINCT l.transaction_id) FROM labels l
          JOIN scores s ON s.transaction_id = l.transaction_id AND s.model_version = %s),
       (SELECT count(*) FROM score_failures)
"""

UNSCORED = """
SELECT l.transaction_id FROM labels l
WHERE NOT EXISTS (SELECT 1 FROM scores s WHERE s.transaction_id = l.transaction_id AND s.model_version = %s)
ORDER BY l.transaction_id LIMIT %s
"""


def reconcile(conn, model_version: str) -> dict:
    replayed, scored, failures = conn.execute(COUNTS, (model_version,)).fetchone()
    sample = [row[0] for row in conn.execute(UNSCORED, (model_version, SAMPLE)).fetchall()]
    return {"model_version": model_version, "replayed": replayed, "scored": scored, "score_failures": failures,
            "unscored": replayed - scored, "unscored_sample": sample}
