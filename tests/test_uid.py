import math

import numpy as np
import pandas as pd

from tripwire_features.uid import compute_uid, uid_for_row

DAY = 86_400


def test_uid_format():
    assert uid_for_row(card1=13926, addr1=315.0, D1=14.0, TransactionDT=86_400 * 20 + 5) == "13926_315_6"


def test_same_card_same_start_day_gives_same_uid_on_later_days():
    # D1 = days since card start, grows with the transaction day
    a = uid_for_row(card1=1, addr1=2.0, D1=5.0, TransactionDT=10 * DAY + 100)
    b = uid_for_row(card1=1, addr1=2.0, D1=7.0, TransactionDT=12 * DAY + 900)
    assert a == b


def test_missing_component_gives_no_uid():
    assert uid_for_row(card1=1, addr1=float("nan"), D1=3.0, TransactionDT=DAY) is None
    assert uid_for_row(card1=1, addr1=4.0, D1=None, TransactionDT=DAY) is None


def test_vector_and_scalar_paths_agree():
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({
        "card1": rng.integers(1000, 1010, n),
        "addr1": np.where(rng.random(n) < 0.1, np.nan, rng.integers(100, 103, n)).astype(float),
        "D1": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 50, n)).astype(float),
        "TransactionDT": rng.integers(DAY, DAY * 60, n),
    })
    vec = compute_uid(df)
    for row, got in zip(df.itertuples(index=False), vec):
        want = uid_for_row(row.card1, row.addr1, row.D1, row.TransactionDT)
        assert (got is None or (isinstance(got, float) and math.isnan(got))) if want is None else got == want
