"""The walkthrough notebook: committed without outputs, runs end to end, matches metrics.json."""
import json
from pathlib import Path

from training import calibrate, evaluate, package, prep, train
from training.run_notebook import NOTEBOOK, code_cells, run

NB = Path(NOTEBOOK)


def test_notebook_committed_without_outputs():
    nb = json.loads(NB.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], "clear outputs before committing (no IEEE-CIS data in git)"
            assert cell["execution_count"] is None


def test_notebook_never_prints_rows():
    src = "\n".join(code_cells(NB))
    for banned in [".head(", ".tail(", ".sample(", ".iloc[", "print(df", "display(test)", "display(train)"]:
        assert banned not in src, banned


def test_notebook_runs_on_fixture_and_matches_metrics(tmp_path):
    processed, art = tmp_path / "processed", tmp_path / "artifacts"
    champ, abl = art / "champion", art / "ablations"
    prep.main(["--raw", "fixtures/ieee_like", "--out", str(processed)])
    train.main(["--processed", str(processed), "--out", str(champ)])
    train.main(["--processed", str(processed), "--out", str(abl / "no_velocity"), "--drop-velocity", "--skip-lr"])
    calibrate.main(["--processed", str(processed), "--model-dir", str(champ)])
    evaluate.main(["--processed", str(processed), "--champion", str(champ), "--ablations-dir", str(abl),
                   "--report", str(tmp_path / "reports" / "results.md")])
    package.main(["--processed", str(processed), "--model-dir", str(champ)])
    ns = run(NB, {"TRIPWIRE_PROCESSED": str(processed), "TRIPWIRE_ARTIFACTS": str(art)})
    assert ns["CHECK"]["all_match"] is True
    assert ns["CHECK"]["n_checked"] >= 8
