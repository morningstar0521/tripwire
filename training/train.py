"""Train the logistic-regression baseline and LightGBM on the time split.

Both models see the same feature set. LightGBM early-stops on val PR-AUC
(average precision) with a fixed seed. Writes to --out (default artifacts/champion):
model.txt, lr.joblib, train_meta.json. Artifacts are gitignored and never published.

Usage: python -m training.train [--drop-identity] [--drop-velocity] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from training.models import to_object
from training.dataset import apply_categories, fit_categories, select_features, text_columns

WINDOW_NAMES = ["train", "val", "cal", "test"]
PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 50,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def prepare(windows: dict[str, pd.DataFrame], drop_identity: bool = False, drop_velocity: bool = False) -> dict:
    train = windows["train"]
    features = select_features(train.columns, drop_identity=drop_identity, drop_velocity=drop_velocity)
    text_cols = text_columns(train, features)
    categories = fit_categories(train, text_cols)
    X = {name: apply_categories(windows[name][features], categories) for name in WINDOW_NAMES if name in windows}
    y = {name: windows[name]["isFraud"].to_numpy() for name in WINDOW_NAMES if name in windows}
    return {"features": features, "categories": categories, "X": X, "y": y}


NUM_BOOST_ROUND = 10_000
EARLY_STOPPING_ROUNDS = 200


def train_lgbm(data: dict, num_boost_round: int = NUM_BOOST_ROUND,
               early_stopping_rounds: int = EARLY_STOPPING_ROUNDS, seed: int = PARAMS["seed"]) -> dict:
    dtrain = lgb.Dataset(data["X"]["train"], data["y"]["train"], free_raw_data=False)
    dval = lgb.Dataset(data["X"]["val"], data["y"]["val"], reference=dtrain, free_raw_data=False)
    booster = lgb.train(
        {**PARAMS, "seed": seed}, dtrain, num_boost_round=num_boost_round, valid_sets=[dval], valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    best = booster.best_iteration or booster.current_iteration()
    val_pred = booster.predict(data["X"]["val"], num_iteration=best)
    return {"booster": booster, "best_iteration": int(best), "seed": int(seed),
            "val_pr_auc": float(average_precision_score(data["y"]["val"], val_pred))}


def train_lr(data: dict) -> dict:
    X = data["X"]["train"]
    cat_cols = list(data["categories"])
    num_cols = [c for c in data["features"] if c not in cat_cols]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("obj", FunctionTransformer(to_object)),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=50))]), cat_cols),
    ])
    model = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000, random_state=PARAMS["seed"]))])
    model.fit(X, data["y"]["train"])
    val_pred = model.predict_proba(data["X"]["val"])[:, 1]
    return {"model": model, "val_pr_auc": float(average_precision_score(data["y"]["val"], val_pred))}


def save_lgbm(booster: lgb.Booster, path: Path) -> None:
    booster.save_model(str(path), num_iteration=booster.best_iteration or None)


def load_lgbm(path: Path) -> lgb.Booster:
    return lgb.Booster(model_file=str(path))


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default="artifacts/champion")
    parser.add_argument("--drop-identity", action="store_true")
    parser.add_argument("--drop-velocity", action="store_true")
    parser.add_argument("--skip-lr", action="store_true")
    parser.add_argument("--seed", type=int, default=PARAMS["seed"])
    args = parser.parse_args(argv)

    processed, out = Path(args.processed), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    windows = {name: pd.read_parquet(processed / f"{name}.parquet") for name in WINDOW_NAMES}
    data = prepare(windows, drop_identity=args.drop_identity, drop_velocity=args.drop_velocity)

    meta = {
        "split": json.loads((processed / "split.json").read_text()),
        "drop_identity": args.drop_identity, "drop_velocity": args.drop_velocity,
        "features": data["features"], "categories": data["categories"], "lgbm_params": {**PARAMS, "seed": args.seed},
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                     "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "git_sha": _git_sha(), "machine": platform.platform(),
    }
    t0 = time.time()
    lgbm = train_lgbm(data, seed=args.seed)
    stopped = "early_stopping" if lgbm["best_iteration"] + EARLY_STOPPING_ROUNDS < NUM_BOOST_ROUND else "round_cap"
    meta["lgbm"] = {"best_iteration": lgbm["best_iteration"], "val_pr_auc": lgbm["val_pr_auc"],
                    "train_seconds": round(time.time() - t0, 1), "num_boost_round": NUM_BOOST_ROUND,
                    "early_stopping_rounds": EARLY_STOPPING_ROUNDS, "stopped_by": stopped}
    save_lgbm(lgbm["booster"], out / "model.txt")
    print(f"LightGBM: best_iteration={lgbm['best_iteration']} val PR-AUC={lgbm['val_pr_auc']:.4f} "
          f"({meta['lgbm']['train_seconds']}s, stopped by {stopped})")
    if not args.skip_lr:
        t0 = time.time()
        lr = train_lr(data)
        meta["lr"] = {"val_pr_auc": lr["val_pr_auc"], "train_seconds": round(time.time() - t0, 1)}
        joblib.dump(lr["model"], out / "lr.joblib")
        print(f"LogReg:   val PR-AUC={lr['val_pr_auc']:.4f} ({meta['lr']['train_seconds']}s)")
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
