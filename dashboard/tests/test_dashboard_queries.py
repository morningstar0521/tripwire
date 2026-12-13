import psycopg

from dashboard import queries


class Conn:
    def __init__(self, answers=None, missing_schema=False):
        self.answers = answers or {}
        self.missing_schema = missing_schema
        self.rolled_back = False

    def execute(self, sql, params=None):
        if self.missing_schema:
            raise psycopg.errors.UndefinedTable('relation "scores" does not exist')
        row = next((v for k, v in self.answers.items() if k in sql), None)

        class Cur:
            def fetchone(self):
                return row

        return Cur()

    def rollback(self):
        self.rolled_back = True


def test_header_counts():
    conn = Conn({"model_version FROM scores": ("champion-abc123",), "count(*) FROM scores": (3,),
                 "count(*) FROM score_failures": (1,)})
    assert queries.header(conn) == {"schema_ready": True, "events_scored": 3, "score_failures": 1,
                                    "champion_version": "champion-abc123"}


def test_header_before_any_score():
    conn = Conn({"count(*) FROM scores": (0,), "count(*) FROM score_failures": (0,)})
    assert queries.header(conn)["champion_version"] is None


def test_header_when_scorer_has_not_applied_schema_yet():
    conn = Conn(missing_schema=True)
    assert queries.header(conn) == {"schema_ready": False}
    assert conn.rolled_back


def test_panel_queries_select_no_transaction_ids():
    from dashboard import queries

    for sql in queries.PANEL_SQL.values():
        assert "transaction_id" not in sql
