import pandas as pd

from training.dataset import (NON_FEATURES, apply_categories, fit_categories, identity_columns,
                              select_features)
from tripwire_features.velocity import VELOCITY_COLUMNS

COLS = ["TransactionID", "isFraud", "TransactionDT", "uid", "TransactionAmt", "ProductCD", "card1",
        "id_01", "id_31", "DeviceType", "DeviceInfo", *VELOCITY_COLUMNS]


def test_non_features_never_used():
    feats = select_features(COLS)
    for col in NON_FEATURES:
        assert col not in feats
    assert "TransactionDT" not in feats  # raw time would not extrapolate past the train window


def test_identity_columns():
    assert identity_columns(COLS) == ["id_01", "id_31", "DeviceType", "DeviceInfo"]


def test_ablation_flags():
    no_id = select_features(COLS, drop_identity=True)
    no_vel = select_features(COLS, drop_velocity=True)
    assert not set(identity_columns(COLS)) & set(no_id)
    assert not set(VELOCITY_COLUMNS) & set(no_vel)
    assert "TransactionAmt" in no_id and "TransactionAmt" in no_vel


def test_categories_are_fit_on_train_only():
    train = pd.DataFrame({"ProductCD": ["W", "C", "W", None]})
    val = pd.DataFrame({"ProductCD": ["W", "H", None]})  # H never seen in train
    cats = fit_categories(train, ["ProductCD"])
    assert cats == {"ProductCD": ["C", "W"]}
    out = apply_categories(val, cats)
    assert list(out["ProductCD"].cat.categories) == ["C", "W"]
    assert out["ProductCD"].isna().tolist() == [False, True, True]


def test_same_value_same_code_across_frames():
    cats = {"card4": ["mastercard", "visa"]}
    a = apply_categories(pd.DataFrame({"card4": ["visa", "mastercard"]}), cats)
    b = apply_categories(pd.DataFrame({"card4": ["mastercard", "visa", "visa"]}), cats)
    assert a["card4"].cat.codes.tolist() == [1, 0]
    assert b["card4"].cat.codes.tolist() == [0, 1, 1]


def test_apply_does_not_modify_input():
    df = pd.DataFrame({"ProductCD": ["W"], "x": [1.0]})
    before = df.copy()
    apply_categories(df, {"ProductCD": ["W"]})
    pd.testing.assert_frame_equal(df, before)


def test_text_columns_detected_for_object_and_string_dtypes():
    from training.dataset import text_columns
    df = pd.DataFrame({
        "a_obj": pd.Series(["x", None], dtype=object),
        "b_str": pd.Series(["y", None], dtype="string"),
        "c_num": [1.0, 2.0],
        "d_int": [1, 2],
    })
    assert text_columns(df, df.columns) == ["a_obj", "b_str"]


def test_apply_categories_on_string_dtype_with_unseen_values():
    val = pd.DataFrame({"ProductCD": pd.Series(["W", "H", None], dtype="string")})
    out = apply_categories(val, {"ProductCD": ["C", "W"]})
    assert isinstance(out["ProductCD"].dtype, pd.CategoricalDtype)
    assert out["ProductCD"].isna().tolist() == [False, True, True]
