"""Reconcile: every replayed transaction (a labels row) must have a score for the serving model."""
import reconcile


class Conn:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        rows = self.rows.pop(0)

        class Cur:
            def fetchone(self):
                return rows[0]

            def fetchall(self):
                return rows

        return Cur()


def test_reconcile_reports_unscored_transactions():
    conn = Conn([[(1000, 998, 1)], [(17,), (42,)]])
    out = reconcile.reconcile(conn, "champion-abc")
    assert out == {"model_version": "champion-abc", "replayed": 1000, "scored": 998, "score_failures": 1,
                   "unscored": 2, "unscored_sample": [17, 42]}
    first_sql, params = conn.calls[0]
    assert "FROM labels" in first_sql and params == ("champion-abc",)
    assert conn.calls[1][1] == ("champion-abc", 20)


def test_reconcile_all_scored():
    conn = Conn([[(5, 5, 0)], []])
    out = reconcile.reconcile(conn, "m")
    assert out["unscored"] == 0 and out["unscored_sample"] == []
