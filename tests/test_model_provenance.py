"""P8: robust training/data versioning with artifact signatures.

The provenance manifest names everything behind a snapshot's scores:
training-data hash, feature-recipe hash, dependency versions, threshold
and ranking version, fitted-model artifact hash, one provenance ID
naming the whole set, and the historical evaluation record. These
tests pin the acceptance criteria: fixed-environment fits agree,
changed inputs change the provenance ID, mismatched fixtures are
rejected, and a training failure never replaces the public snapshot.
"""
import copy
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.classifier import load_model  # noqa: E402
from radar.features import RANKING_CONFIG, ranking_config_hash  # noqa: E402
from radar.live import (  # noqa: E402
    MODEL_CACHE_ARTIFACT,
    MODEL_CACHE_MANIFEST,
    MODEL_CACHE_PROBE_TEXTS,
    MODEL_CONFIG,
    _fit_model,
    _fitted_model_hash,
    build_provenance_manifest,
    load_cached_model,
    model_cache_dir,
    provenance_id,
    provenance_inputs,
    refresh,
    save_cached_model,
    score_snapshot,
    verify_provenance,
)
from radar.schema import validate_snapshot  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def seed_root(tmp_path, with_metrics=True):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "labeled.csv").write_bytes(
        (REPO_ROOT / "data" / "labeled.csv").read_bytes())
    if with_metrics:
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "metrics.json").write_bytes(
            (REPO_ROOT / "models" / "metrics.json").read_bytes())
    return tmp_path


def fixture(name):
    return (FIXTURES / name).read_bytes()


def fit_manifest(root, cache_dir=None):
    model, _, _ = _fit_model(root)
    artifact = _fitted_model_hash(model)
    manifest = build_provenance_manifest(root, model, artifact_sha256=artifact,
                                         cache_dir=cache_dir)
    return model, artifact, manifest


def test_two_fixed_environment_fits_share_predictions_and_artifact_hash(tmp_path):
    seed_root(tmp_path)
    model_a, artifact_a, _ = fit_manifest(tmp_path)
    model_b, artifact_b, _ = fit_manifest(tmp_path)
    assert artifact_a == artifact_b
    proba_a = model_a.predict_proba(list(MODEL_CACHE_PROBE_TEXTS))
    proba_b = model_b.predict_proba(list(MODEL_CACHE_PROBE_TEXTS))
    assert (proba_a == proba_b).all()


def test_changed_data_changes_provenance_id(tmp_path):
    seed_root(tmp_path)
    _, _, manifest = fit_manifest(tmp_path)
    labeled = tmp_path / "data" / "labeled.csv"
    lines = labeled.read_text(encoding="utf8").splitlines()
    header, rows = lines[0], lines[1:]
    first = rows[0].rsplit(",", 1)
    flipped = "0" if first[1].strip() == "1" else "1"
    rows[0] = first[0] + "," + flipped
    labeled.write_text("\n".join([header] + rows) + "\n", encoding="utf8")
    _, _, changed = fit_manifest(tmp_path)
    assert changed["labeled_sha256"] != manifest["labeled_sha256"]
    assert changed["provenance_id"] != manifest["provenance_id"]


def test_changed_recipe_changes_provenance_id(tmp_path):
    seed_root(tmp_path)
    _, _, manifest = fit_manifest(tmp_path)
    config = copy.deepcopy(MODEL_CONFIG)
    config["logistic_regression"]["C"] = 3.0
    model, _, _ = _fit_model(tmp_path, config=config)
    changed = build_provenance_manifest(
        tmp_path, model, config=config,
        artifact_sha256=_fitted_model_hash(model))
    assert changed["config_sha256"] != manifest["config_sha256"]
    assert changed["provenance_id"] != manifest["provenance_id"]


def test_changed_ranking_changes_provenance_id(tmp_path, monkeypatch):
    seed_root(tmp_path)
    _, _, manifest = fit_manifest(tmp_path)
    ranking = copy.deepcopy(RANKING_CONFIG)
    ranking["cuisine_weights"] = dict(ranking["cuisine_weights"], pizza=0.5)
    monkeypatch.setattr("radar.features.RANKING_CONFIG", ranking)
    assert ranking_config_hash() != manifest["ranking_sha256"]
    _, _, changed = fit_manifest(tmp_path)
    assert changed["ranking_sha256"] != manifest["ranking_sha256"]
    assert changed["provenance_id"] != manifest["provenance_id"]


def test_mismatched_cached_model_is_rejected(tmp_path):
    seed_root(tmp_path)
    cache_dir = tmp_path / "cache"
    model, _, _ = _fit_model(tmp_path)
    save_cached_model(tmp_path, model, cache_dir=cache_dir)
    assert load_cached_model(tmp_path, cache_dir=cache_dir) is not None
    artifact = cache_dir / MODEL_CACHE_ARTIFACT
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    assert load_cached_model(tmp_path, cache_dir=cache_dir) is None
    model, _, _ = _fit_model(tmp_path)
    save_cached_model(tmp_path, model, cache_dir=cache_dir)
    manifest_path = cache_dir / MODEL_CACHE_MANIFEST
    stored = json.loads(manifest_path.read_text(encoding="utf8"))
    stored["artifact_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(stored), encoding="utf8")
    assert load_cached_model(tmp_path, cache_dir=cache_dir) is None


def test_mismatched_cache_manifest_fields_are_rejected(tmp_path):
    seed_root(tmp_path)
    cache_dir = tmp_path / "cache"
    model, _, _ = _fit_model(tmp_path)
    save_cached_model(tmp_path, model, cache_dir=cache_dir)
    manifest_path = cache_dir / MODEL_CACHE_MANIFEST
    for field, bad in (("config_sha256", "0" * 64),
                       ("labeled_sha256", "0" * 64),
                       ("ranking_sha256", "0" * 64),
                       ("sklearn_version", "0.0.0")):
        stored = json.loads(manifest_path.read_text(encoding="utf8"))
        stored[field] = bad
        manifest_path.write_text(json.dumps(stored), encoding="utf8")
        assert load_cached_model(tmp_path, cache_dir=cache_dir) is None
        model, _, _ = _fit_model(tmp_path)
        save_cached_model(tmp_path, model, cache_dir=cache_dir)
    stored = json.loads(manifest_path.read_text(encoding="utf8"))
    stored["dependency_versions"] = dict(stored["dependency_versions"],
                                         **{"scikit-learn": "0.0.0"})
    manifest_path.write_text(json.dumps(stored), encoding="utf8")
    assert load_cached_model(tmp_path, cache_dir=cache_dir) is None


def test_mismatched_snapshot_schema_is_rejected(tmp_path):
    seed_root(tmp_path)
    assert refresh(tmp_path,
                   fetcher=lambda: (fixture("sbengaged_full.ics"), {}),
                   scorer=score_snapshot) is True
    snapshot = json.loads((tmp_path / "data" / "sbengaged-events.json").read_text())
    assert validate_snapshot(snapshot) == []
    assert snapshot["model"]["provenance_id"] == (
        snapshot["model"]["provenance"]["provenance_id"])
    tampered = copy.deepcopy(snapshot)
    tampered["lineage"]["model_sha256"] = "0" * 64
    assert validate_snapshot(tampered) != []
    tampered = copy.deepcopy(snapshot)
    tampered["model"]["provenance"]["provenance_id"] = "not-a-sha256"
    assert validate_snapshot(tampered) != []
    # A well-formed but wrong provenance ID passes format checks; the
    # verifier catches it by recomputing the ID from the recorded inputs.
    tampered = copy.deepcopy(snapshot)
    tampered["model"]["provenance"]["provenance_id"] = "0" * 64
    assert validate_snapshot(tampered) == []
    assert verify_provenance(tmp_path, tampered["model"]["provenance"]) != []
    tampered = copy.deepcopy(snapshot)
    tampered["model"]["provenance"]["config_sha256"] = "0" * 64
    assert validate_snapshot(tampered) != []


def test_training_exception_never_replaces_snapshot(tmp_path):
    seed_root(tmp_path)
    assert refresh(tmp_path,
                   fetcher=lambda: (fixture("sbengaged_full.ics"), {}),
                   scorer=score_snapshot) is True
    before = (tmp_path / "data" / "sbengaged-events.json").read_bytes()

    def failing_scorer(events, root):
        raise RuntimeError("training failed")

    assert refresh(tmp_path,
                   fetcher=lambda: (fixture("sbengaged_full.ics"), {}),
                   scorer=failing_scorer) is False
    assert (tmp_path / "data" / "sbengaged-events.json").read_bytes() == before
    status = json.loads((tmp_path / "data" / "sbengaged-status.json").read_text())
    assert status["state"] == "stale"
    assert status["success"] is False
    assert "training failed" in status["error"]


def test_manifest_records_everything(tmp_path):
    seed_root(tmp_path)
    model, artifact, manifest = fit_manifest(tmp_path)
    assert manifest["config_sha256"]
    assert manifest["labeled_sha256"] == hashlib.sha256(
        (tmp_path / "data" / "labeled.csv").read_bytes()).hexdigest()
    assert manifest["labeled_rows"] == 160
    assert manifest["ranking_sha256"] == ranking_config_hash()
    assert manifest["model_artifact_sha256"] == artifact
    assert manifest["provenance_id"] == provenance_id(
        provenance_inputs(tmp_path), artifact)
    versions = manifest["dependency_versions"]
    for name in ("scikit-learn", "pandas", "numpy", "joblib"):
        assert versions[name] == importlib.metadata.version(name)
    probes = manifest["probe_predictions"]
    assert set(probes) == set(MODEL_CACHE_PROBE_TEXTS)
    for values in probes.values():
        assert len(values) == 2
        assert all(0.0 <= v <= 1.0 for v in values)
    evaluation = manifest["evaluation"]
    assert evaluation["metrics_file"] == "models/metrics.json"
    assert evaluation["metrics_sha256"] == hashlib.sha256(
        (REPO_ROOT / "models" / "metrics.json").read_bytes()).hexdigest()
    assert evaluation["accuracy"] == 0.875
    assert evaluation["seed"] == 7


def test_verify_provenance_accepts_current_manifest(tmp_path):
    seed_root(tmp_path)
    _, _, manifest = fit_manifest(tmp_path)
    assert verify_provenance(tmp_path, manifest) == []


def test_verify_provenance_rejects_changed_data(tmp_path):
    seed_root(tmp_path)
    _, _, manifest = fit_manifest(tmp_path)
    labeled = tmp_path / "data" / "labeled.csv"
    lines = labeled.read_text(encoding="utf8").splitlines()
    rows = lines[1:]
    first = rows[0].rsplit(",", 1)
    rows[0] = first[0] + "," + ("0" if first[1].strip() == "1" else "1")
    labeled.write_text("\n".join([lines[0]] + rows) + "\n", encoding="utf8")
    problems = verify_provenance(tmp_path, manifest)
    assert any("labeled_sha256" in p for p in problems)
    assert any("provenance_id" in p for p in problems)


def test_verify_provenance_rejects_tampered_artifact_hash(tmp_path):
    seed_root(tmp_path)
    _, _, manifest = fit_manifest(tmp_path)
    manifest["model_artifact_sha256"] = "0" * 64
    problems = verify_provenance(tmp_path, manifest)
    assert any("model_artifact_sha256" in p for p in problems)


def test_verify_provenance_rejects_tampered_provenance_id(tmp_path):
    seed_root(tmp_path)
    _, _, manifest = fit_manifest(tmp_path)
    manifest["provenance_id"] = "0" * 64
    problems = verify_provenance(tmp_path, manifest)
    assert any("provenance_id" in p for p in problems)


def test_load_model_rejects_wrong_hash(tmp_path):
    import joblib
    model, _, _ = _fit_model(seed_root(tmp_path))
    artifact = tmp_path / "model.joblib"
    joblib.dump(model, artifact)
    actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert load_model(str(artifact), expected_sha256=actual) is not None
    try:
        load_model(str(artifact), expected_sha256="0" * 64)
    except ValueError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("expected ValueError for a mismatched artifact hash")


def test_snapshot_carries_provenance(tmp_path):
    seed_root(tmp_path)
    assert refresh(tmp_path,
                   fetcher=lambda: (fixture("sbengaged_full.ics"), {}),
                   scorer=score_snapshot) is True
    snapshot = json.loads((tmp_path / "data" / "sbengaged-events.json").read_text())
    assert validate_snapshot(snapshot) == []
    model = snapshot["model"]
    assert model["provenance_id"] == model["provenance"]["provenance_id"]
    assert model["provenance"]["labeled_rows"] == 160
    assert model["provenance"]["ranking_sha256"] == ranking_config_hash()
    assert verify_provenance(tmp_path, model["provenance"]) == []


def test_lock_file_pins_installed_versions():
    lock = REPO_ROOT / "requirements.lock"
    assert lock.exists()
    pinned = {}
    for line in lock.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, version = line.split("==", 1)
        pinned[name.strip().lower()] = version.strip()
    for name in ("scikit-learn", "pandas", "numpy", "requests", "joblib",
                 "beautifulsoup4", "lxml", "plotly", "matplotlib", "pillow",
                 "icalendar", "tzdata", "pytest"):
        assert name in pinned, f"{name} is not pinned in requirements.lock"
        assert pinned[name] == importlib.metadata.version(name), (
            f"{name} lock pin {pinned[name]} does not match installed "
            f"{importlib.metadata.version(name)}")
