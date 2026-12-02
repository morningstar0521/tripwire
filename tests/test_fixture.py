from fixtures.make_fixture import make


def test_fixture_is_deterministic():
    a, _ = make()
    b, _ = make()
    assert a.equals(b)


def test_fixture_has_repeat_users_so_velocity_is_exercised():
    from tripwire_features.build import build_features
    txn, _ = make()
    feats = build_features(txn)
    assert (feats["vel_cnt_7d"] > 0).sum() > 50
    assert feats["uid"].isna().sum() > 0
