"""Build the fixture model: LightGBM + calibrator + package, trained on the synthetic fixture.

Not trained on IEEE-CIS data, so it may ship inside the scorer image. The compose
smoke test and CI use it, because a clean clone has no artifacts/champion.
Processed fixture data goes to a temp dir and is deleted; only serving files land in --out.

Usage: python -m training.fixture_model --out DIR [--raw fixtures/ieee_like] [--drop-identity]
--drop-identity builds the fixture challenger (a different model, so a different model_version).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from training import calibrate, package, prep, train

NOTE = ("Fixture model trained on synthetic data (fixtures/ieee_like), NOT on IEEE-CIS.\n"
        "Its scores mean nothing. Used only by the compose smoke test and CI.\n")


def build(out: Path, raw: Path = Path("fixtures/ieee_like"), drop_identity: bool = False) -> Path:
    out = Path(out)
    with tempfile.TemporaryDirectory() as tmp:
        processed = str(Path(tmp) / "processed")
        prep.main(["--raw", str(raw), "--out", processed])
        train.main(["--processed", processed, "--out", str(out), "--skip-lr", *(["--drop-identity"] if drop_identity else [])])
        calibrate.main(["--processed", processed, "--model-dir", str(out)])
        package.main(["--processed", processed, "--model-dir", str(out)])
    (out / "FIXTURE.txt").write_text(NOTE)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--raw", default="fixtures/ieee_like")
    parser.add_argument("--drop-identity", action="store_true")
    args = parser.parse_args(argv)
    build(Path(args.out), Path(args.raw), drop_identity=args.drop_identity)


if __name__ == "__main__":
    main()
