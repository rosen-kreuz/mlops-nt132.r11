import json
from shutil import copytree

import pytest

from churn.registry import production as registry
from churn.registry.production import load_production

def test_model():

    production = load_production()

    assert production["model"] is not None
    assert production["scaler"] is not None
    assert len(production["feature_names"]) > 0


@pytest.fixture
def local_version(tmp_path, monkeypatch):
    version = registry.production_version()
    folder = f"versions/v{version}"
    target = copytree(registry.artifact_dir / folder, tmp_path / folder)
    monkeypatch.setattr(registry, "artifact_dir", tmp_path)
    registry.ensure_loadable(version)
    return version, target


@pytest.mark.parametrize("filename", [
    "churn_model.pkl", "scaler.pkl", "metadata.json", "baseline.json", "prediction_baseline.json",
])
def test_missing_file_fails_preflight(local_version, filename):
    version, folder = local_version
    (folder / filename).unlink()
    with pytest.raises(RuntimeError, match="Cannot load artifacts"):
        registry.ensure_loadable(version)


@pytest.mark.parametrize("filename", ["scaler.pkl", "metadata.json", "baseline.json"])
def test_unreadable_file_fails_preflight(local_version, filename):
    version, folder = local_version
    (folder / filename).write_bytes(b"")
    with pytest.raises(RuntimeError, match="Cannot load artifacts"):
        registry.ensure_loadable(version)


@pytest.mark.parametrize("field", ["version", "feature_names"])
def test_mismatched_metadata_fails_preflight(local_version, field):
    version, folder = local_version
    path = folder / "metadata.json"
    data = json.loads(path.read_text())
    data[field] = "other" if field == "version" else data[field][::-1]
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="Cannot load artifacts"):
        registry.ensure_loadable(version)
