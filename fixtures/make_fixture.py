"""Generate the synthetic CI fixture. FIXTURE, NOT REAL DATA.

Same column names as IEEE-CIS for the columns Tripwire uses, random values,
fixed seed. Safe to commit: contains no IEEE-CIS data.
Usage: python -m fixtures.make_fixture
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "ieee_like"
N = 1000
SEED = 20261203


def make(n: int = N, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_users = 120
    card1 = rng.integers(1000, 18000, n_users)
    addr1 = np.where(rng.random(n_users) < 0.1, np.nan, rng.integers(100, 540, n_users)).astype(float)
    start_day = rng.integers(0, 30, n_users)
    user = rng.integers(0, n_users, n)
    dt = np.sort(86_400 + rng.integers(0, 60 * 86_400, n))
    day = dt // 86_400
    d1 = (day - start_day[user]).astype(float)
    d1[(d1 < 0) | (rng.random(n) < 0.05)] = np.nan
    txn = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n),
        "isFraud": (rng.random(n) < 0.035).astype(int),
        "TransactionDT": dt,
        "TransactionAmt": np.round(rng.gamma(1.5, 60.0, n) + 1, 3),
        "ProductCD": rng.choice(list("WCRHS"), n, p=[0.74, 0.12, 0.06, 0.05, 0.03]),
        "card1": card1[user],
        "card4": rng.choice(["visa", "mastercard", "american express", "discover"], n),
        "addr1": addr1[user],
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "hotmail.com", None], n),
        "D1": d1,
    })
    has_id = rng.random(n) < 0.25
    ident = pd.DataFrame({
        "TransactionID": txn.loc[has_id, "TransactionID"].to_numpy(),
        "id_01": np.round(rng.normal(-10, 5, has_id.sum()), 1),
        "DeviceType": rng.choice(["mobile", "desktop"], has_id.sum()),
    })
    return txn, ident


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    txn, ident = make()
    txn.to_csv(OUT / "train_transaction.csv", index=False)
    ident.to_csv(OUT / "train_identity.csv", index=False)
    print(f"wrote {len(txn)} transactions, {len(ident)} identity rows to {OUT} (fixture, not real data)")


if __name__ == "__main__":
    main()
