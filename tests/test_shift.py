"""Forward-shifted retrain windows: train+val -> train, cal halves -> val/cal, test untouched."""
import json

import pandas as pd

from training import shift

W = ["train", "val", "cal", "test"]


def test_shift_moves_the_training_window_forward(processed_fixture_dir, tmp_path):
    out = tmp_path / "shifted"
    shift.main(["--processed", str(processed_fixture_dir), "--out", str(out)])
    old = {w: pd.read_parquet(processed_fixture_dir / f"{w}.parquet") for w in W}
    new = {w: pd.read_parquet(out / f"{w}.parquet") for w in W}

    assert len(new["train"]) == len(old["train"]) + len(old["val"])
    assert len(new["val"]) + len(new["cal"]) == len(old["cal"]) and len(new["val"]) > 0 and len(new["cal"]) > 0
    assert new["test"]["TransactionID"].tolist() == old["test"]["TransactionID"].tolist()
    ids = [set(new[w]["TransactionID"]) for w in W]
    assert sum(map(len, ids)) == len(set().union(*ids))  # disjoint
    for a, b in zip(W, W[1:]):  # time order, no timestamp split across two windows
        assert new[a]["TransactionDT"].max() < new[b]["TransactionDT"].min()
    split = json.loads((out / "split.json").read_text())
    assert split["method"].startswith("time-ordered by TransactionDT, shifted forward")
    assert {w: s["rows"] for w, s in split["windows"].items()} == {w: len(new[w]) for w in W}
