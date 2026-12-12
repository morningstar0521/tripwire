import json

import pytest

import model as scorer_model
from training.package import ManifestError, write_manifest


def test_load_model_ok(model_dir):
    info = scorer_model.load_model(model_dir)
    prefix, digest = info.model_version.rsplit("-", 1)
    assert prefix == "fixture-model" and len(digest) == 12
    assert info.booster.num_trees() > 0
    assert info.threshold["label"].startswith("ASSUMPTION")
    assert info.versions == json.loads((model_dir / "train_meta.json").read_text())["versions"]


def test_tampered_artifact_refuses_to_load(model_dir):
    with open(model_dir / "model.txt", "a") as f:
        f.write("\n")
    with pytest.raises(ManifestError, match="model.txt"):
        scorer_model.load_model(model_dir)


def test_missing_manifest_refuses_to_load(model_dir):
    (model_dir / "MANIFEST.sha256").unlink()
    with pytest.raises(ManifestError):
        scorer_model.load_model(model_dir)


def test_training_version_mismatch_refuses_to_load(model_dir):
    meta_path = model_dir / "train_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["versions"]["sklearn"] = "0.0.1"
    meta_path.write_text(json.dumps(meta))
    write_manifest(model_dir)  # manifest is valid, only the versions differ
    with pytest.raises(scorer_model.StartupError, match="sklearn"):
        scorer_model.load_model(model_dir)


def test_check_versions_ignores_python_and_requires_versions_block():
    runtime = scorer_model.runtime_versions()
    scorer_model.check_versions({"versions": {**runtime, "python": "3.0.0"}})
    with pytest.raises(scorer_model.StartupError, match="versions"):
        scorer_model.check_versions({})
