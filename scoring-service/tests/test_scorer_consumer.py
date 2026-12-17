"""Scorer loop on a fake Redis stream: score, ACK, dedup, retry, give up into score_failures."""
import uuid

import fakeredis
import pytest

import consumer
import model as scorer_model
from tripwire_features import online

STREAM, GROUP = "events:fanout", "fraud"
ROW = {"TransactionID": 101.0, "TransactionDT": 90_000.0, "TransactionAmt": 50.0, "ProductCD": "W",
       "card1": 1000.0, "addr1": 300.0, "D1": 1.0}


class MemStore:
    def __init__(self):
        self.scores, self.failures = {}, {}

    def exists(self, event_id, model_version):
        return (event_id, model_version) in self.scores

    def existing(self, event_ids, model_version):
        return {e for e in event_ids if (e, model_version) in self.scores}

    def insert_score(self, s):
        self.scores.setdefault((s["event_id"], s["model_version"]), s)

    def record_failure(self, event_id, attempts, last_error):
        self.failures[event_id] = (attempts, last_error)


class FakeUpstream:
    def __init__(self):
        self.events, self.down = {}, False

    def get_event(self, event_id):
        if self.down:
            raise ConnectionError("ep-api down")
        return self.events[event_id]


@pytest.fixture
def env(model_dir):
    r = fakeredis.FakeRedis(decode_responses=True)
    up, store = FakeUpstream(), MemStore()
    s = consumer.Scorer(scorer_model.load_model(model_dir), stream=r, features=r, upstream=up, store=store,
                        stream_name=STREAM, group=GROUP, consumer_name="c1", max_attempts=3, claim_idle_ms=0,
                        now_ms=lambda: 2_000.0)
    s.ensure_group()
    s.ensure_group()  # idempotent (BUSYGROUP)
    return s, r, up, store


def publish(r, up, txn_id, etype="payment.captured", with_features=True, posted_ms=1_500.0):
    event_id = str(uuid.uuid4())
    up.events[event_id] = {"event_id": event_id, "idempotency_key": f"ieee-{txn_id}", "type": etype}
    if with_features:
        r.hset(online.TXN_KEY.format(txn_id), mapping=online.encode_row({**ROW, "TransactionID": txn_id}))
        r.set(online.POSTED_KEY.format(txn_id), repr(posted_ms))
    r.xadd(STREAM, {"event_id": event_id, "type": etype})
    return event_id


def pending(r):
    return r.xpending(STREAM, GROUP)["pending"]


def test_scores_and_acks(env):
    s, r, up, store = env
    ids = [publish(r, up, t) for t in (1, 2, 3)]
    s.run_once(block_ms=10)
    assert {k[0] for k in store.scores} == set(ids)
    row = store.scores[(ids[0], s.info.model_version)]
    assert row["transaction_id"] == 1 and row["role"] == "champion" and row["decision"] in {"clear", "review"}
    assert row["e2e_ms"] == 500.0 and row["inference_ms"] >= 0
    assert pending(r) == 0


def test_other_event_types_are_acked_not_scored(env):
    s, r, up, store = env
    publish(r, up, 5, etype="payout.requested")
    s.run_once(block_ms=10)
    assert store.scores == {} and pending(r) == 0


def test_duplicate_fanout_message_gives_one_row(env):
    s, r, up, store = env
    event_id = publish(r, up, 7)
    r.xadd(STREAM, {"event_id": event_id, "type": "payment.captured"})  # relay crash after EXEC: same event twice
    s.run_once(block_ms=10)
    assert list(store.scores) == [(event_id, s.info.model_version)] and pending(r) == 0


def test_transient_failure_is_retried_then_scored(env):
    s, r, up, store = env
    up.down = True
    event_id = publish(r, up, 9)
    s.run_once(block_ms=10)
    assert store.scores == {} and pending(r) == 1  # not ACKed
    up.down = False
    s.run_once(block_ms=10)  # XAUTOCLAIM picks it up again
    assert (event_id, s.info.model_version) in store.scores and pending(r) == 0


def test_gives_up_after_max_attempts_into_score_failures(env):
    s, r, up, store = env
    event_id = publish(r, up, 11, with_features=False)  # features never arrive
    for _ in range(5):
        s.run_once(block_ms=10)
    attempts, err = store.failures[event_id]
    assert attempts == 3 and "11" in err
    assert store.scores == {} and pending(r) == 0


def test_score_store_sql_is_idempotent(fake_conn_cls):
    conn = fake_conn_cls()
    store = consumer.ScoreStore(lambda url, **kw: conn, "postgresql://fake/tripwire")
    store.insert_score({"event_id": "e", "transaction_id": 1, "model_version": "m", "role": "champion",
                        "score_raw": 0.1, "score_cal": 0.1, "decision": "clear", "inference_ms": 1.0, "e2e_ms": None})
    store.record_failure("e", 3, "boom")
    sql = " ".join(conn.sql())
    assert "ON CONFLICT (event_id, model_version) DO NOTHING" in sql
    assert "ON CONFLICT (event_id) DO UPDATE" in sql


class Crash(BaseException):
    """Stands in for the process dying (os._exit): not an Exception, so nothing catches it."""


def _scorer(info, r, up, store, name, **kw):
    return consumer.Scorer(info, stream=r, features=r, upstream=up, store=store, stream_name=STREAM, group=GROUP,
                           consumer_name=name, max_attempts=3, claim_idle_ms=0, now_ms=lambda: 2_000.0, **kw)


def test_crash_after_insert_before_ack_gives_one_row(env):
    s, r, up, store = env
    event_id = publish(r, up, 21)

    def die(event_id):
        raise Crash()

    crashing = _scorer(s.info, r, up, store, "crashing", on_inserted=die)
    with pytest.raises(Crash):
        crashing.run_once(block_ms=10)
    assert list(store.scores) == [(event_id, s.info.model_version)] and pending(r) == 1  # row in, no ACK

    restarted = _scorer(s.info, r, up, store, "restarted")  # new process; claims the other consumer's entry
    restarted.run_once(block_ms=10)
    assert list(store.scores) == [(event_id, s.info.model_version)] and pending(r) == 0
    assert store.failures == {}


def test_crash_before_insert_is_scored_once_after_restart(env):
    s, r, up, store = env
    event_id = publish(r, up, 22)
    original = store.insert_score

    def die_on_insert(row):
        raise Crash()

    store.insert_score = die_on_insert
    with pytest.raises(Crash):
        _scorer(s.info, r, up, store, "crashing").run_once(block_ms=10)
    assert store.scores == {} and pending(r) == 1
    store.insert_score = original
    _scorer(s.info, r, up, store, "restarted").run_once(block_ms=10)
    assert list(store.scores) == [(event_id, s.info.model_version)] and pending(r) == 0


def test_chaos_hook_comes_from_env(monkeypatch):
    assert consumer.chaos_hook({}) is None
    assert callable(consumer.chaos_hook({"CHAOS_CRASH_AFTER_INSERT": "1"}))


def test_same_event_two_model_versions_gives_two_rows(env):
    """ML-side idempotency is per (event_id, model_version): a challenger scores the same event again."""
    import copy

    s, r, up, store = env
    event_id = publish(r, up, 31)
    s.run_once(block_ms=10)
    challenger_info = copy.copy(s.info)
    challenger_info.model_version = "challenger-000000000000"
    r.xgroup_create(STREAM, "fraud-shadow", id="0")
    challenger = consumer.Scorer(challenger_info, stream=r, features=r, upstream=up, store=store, stream_name=STREAM,
                                 group="fraud-shadow", consumer_name="c2", role="challenger", claim_idle_ms=0)
    challenger.run_once(block_ms=10)
    challenger.run_once(block_ms=10)  # nothing new: still two rows
    assert set(store.scores) == {(event_id, s.info.model_version), (event_id, "challenger-000000000000")}
    assert store.scores[(event_id, "challenger-000000000000")]["role"] == "challenger"


def test_challenger_without_identity_scores_rows_that_have_identity_text(fixture_challenger_dir):
    """Regression: the no-identity challenger must ignore text columns it does not use (id_12 = 'NotFound')."""
    r = fakeredis.FakeRedis(decode_responses=True)
    up, store = FakeUpstream(), MemStore()
    s = consumer.Scorer(scorer_model.load_model(fixture_challenger_dir), stream=r, features=r, upstream=up,
                        store=store, stream_name=STREAM, group="fraud-shadow", consumer_name="c", role="challenger",
                        claim_idle_ms=0, now_ms=lambda: 2_000.0)
    s.ensure_group()
    event_id = publish(r, up, 41)
    r.hset(online.TXN_KEY.format(41), mapping={"id_12": "NotFound", "DeviceInfo": "SM-G900"})
    s.run_once(block_ms=10)
    assert (event_id, s.info.model_version) in store.scores
    assert r.xpending(STREAM, "fraud-shadow")["pending"] == 0


def test_batch_is_scored_with_one_model_call(env, monkeypatch):
    s, r, up, store = env
    calls = []
    real_predict = s.info.booster.predict
    monkeypatch.setattr(s.info.booster, "predict", lambda X, **kw: calls.append(len(X)) or real_predict(X, **kw))
    ids = [publish(r, up, t) for t in range(51, 56)]
    r.xadd(STREAM, {"event_id": ids[0], "type": "payment.captured"})  # duplicate fan-out message in the same batch
    publish(r, up, 57, etype="payout.requested")
    s.run_once(block_ms=10)
    assert calls == [5]  # one call, five unique payment events
    assert {k[0] for k in store.scores} == set(ids) and pending(r) == 0


def test_one_bad_event_does_not_block_the_batch(env):
    s, r, up, store = env
    good = [publish(r, up, t) for t in (61, 62, 63)]
    bad = publish(r, up, 64, with_features=False)
    s.run_once(block_ms=10)
    assert {k[0] for k in store.scores} == set(good) and bad not in {k[0] for k in store.scores}
    assert pending(r) == 1


def test_already_scored_events_are_skipped_in_one_query(fake_conn_cls):
    conn = fake_conn_cls()
    store = consumer.ScoreStore(lambda url, **kw: conn, "postgresql://fake/tripwire")
    store.existing(["e1", "e2"], "m")
    assert "event_id = ANY(%s)" in conn.sql()[0] and conn.calls[0][1] == ("m", ["e1", "e2"])


def test_recovers_its_group_after_a_redis_wipe(env):
    """Event Processor v1.2: the sweeper rebuilds the fan-out stream from Postgres after a Redis wipe; the
    consumer group is gone with it, so the scorer must recreate it instead of failing with NOGROUP forever."""
    s, r, up, store = env
    r.delete(STREAM)                                  # the wipe takes the stream and the group
    event_id = publish(r, up, 101)                     # sweeper re-delivery
    for _ in range(2):
        s.run_once(block_ms=10)
    assert [k[0] for k in store.scores] == [event_id]
    assert pending(r) == 0
