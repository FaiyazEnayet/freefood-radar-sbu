"""Refresh a public-source snapshot; never replace a failed fetch with demo data."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import os
import sys

from .deltas import compute_event_delta
from .scrapers.sbengaged import FEED_URL, LISTING_URL, fetch_calendar, parse_calendar
from .schema import (
    REFRESH_HISTORY_LIMIT,
    SCHEMA_VERSION,
    accepted_snapshot_id,
    snapshot_accepted_id,
    truncate_refresh_history,
    validate_snapshot,
    validate_status,
)

# A count drop is "severe" only against a snapshot with enough events for
# the ratio to mean something; below that, small absolute changes dominate.
SHRINK_MIN_PREVIOUS = 20
SHRINK_RATIO = 0.5

# The model recipe refit on every refresh, frozen as data so its hash is
# immutable: changing any value here changes the hash, and the hash recorded
# in a snapshot always names the exact recipe that scored that snapshot.
# Values mirror classifier.build_pipeline and the training split below.
MODEL_CONFIG = {
    "recipe": "TF-IDF + logistic regression + sigmoid calibration",
    "tfidf": {"ngram_range": [1, 2], "min_df": 2, "max_df": 0.9,
              "sublinear_tf": True, "stop_words": "english"},
    "logistic_regression": {"max_iter": 2000, "C": 2.0, "class_weight": "balanced"},
    "calibration": {"method": "sigmoid", "cv": 3},
    "training_split": {"test_size": 0.25, "seed": 7, "stratify": True},
}


def _canonical_hash(value) -> str:
    """SHA-256 of a canonical JSON encoding; the same value always hashes alike."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf8")
    ).hexdigest()


def model_config_hash(config=MODEL_CONFIG) -> str:
    """Immutable hash of the model configuration that scored a snapshot."""
    return _canonical_hash(config)


# The fitted model is immutable work: it depends only on the frozen
# recipe (MODEL_CONFIG), the labeled training file, and the library
# versions that fit it. A disk cache keyed on exactly those inputs lets
# a refresh reuse the fit instead of refitting, but only after the
# manifest and the artifact prove they still describe the current inputs.
# Any mismatch, corruption, or failed verification is a cache miss, and
# the refresh refits from scratch. The cache lives under .cache, which
# the repo gitignores, so it never ships or pollutes a checkout.
MODEL_CACHE_SUBDIR = Path(".cache") / "freefood-radar" / "model"
MODEL_CACHE_ARTIFACT = "model.joblib"
MODEL_CACHE_MANIFEST = "manifest.json"
# Fixed probe texts for cache verification: a cached model must return
# finite probabilities in [0, 1] for both before it is trusted.
MODEL_CACHE_PROBE_TEXTS = (
    "Free pizza at the club meeting, all welcome.",
    "Midterm review session in the library, bring your notes.",
)


def model_cache_dir(root: Path, cache_dir=None) -> Path:
    """Directory holding the cached fitted model and its manifest."""
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(root) / MODEL_CACHE_SUBDIR


def _labeled_path(root: Path) -> Path:
    return Path(root) / "data/labeled.csv"


def model_cache_manifest(root: Path, config=MODEL_CONFIG, cache_dir=None) -> dict:
    """The manifest a cached model must match to be reused.

    Names the exact inputs the fit depends on: the recipe hash, the
    labeled file hash and row count, the ranking hash, the dependency
    versions, and the sklearn and Python versions that produced the
    fitted artifact. A stored manifest that differs in any field is a
    cache miss by construction.
    """
    import sklearn
    from .features import ranking_config_hash
    path = _labeled_path(root)
    labeled_sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return dict(config_sha256=model_config_hash(config),
                labeled_sha256=labeled_sha,
                ranking_sha256=ranking_config_hash(),
                dependency_versions=_dependency_versions(),
                sklearn_version=sklearn.__version__,
                python_version="%d.%d.%d" % sys.version_info[:3])


def _verify_cached_model(model, manifest: dict) -> bool:
    """Check a loaded cached model still scores before it is trusted.

    The manifest match is checked by the caller; this checks the artifact
    itself: it must be a fitted classifier that returns finite
    probabilities in [0, 1] for the fixed probe texts. Any failure means
    the cache is not used.
    """
    try:
        import numpy as np
        proba = model.predict_proba(list(MODEL_CACHE_PROBE_TEXTS))
        proba = np.asarray(proba, dtype=float)
        if proba.shape != (len(MODEL_CACHE_PROBE_TEXTS), 2):
            return False
        return bool(np.isfinite(proba).all() and (proba >= 0).all() and (proba <= 1).all())
    except Exception:
        return False


def load_cached_model(root: Path, config=MODEL_CONFIG, cache_dir=None):
    """Return the cached fitted model, or None on any miss or bad cache.

    A miss covers: no cache files, a manifest that does not match the
    current inputs, an artifact whose hash does not match the manifest,
    an unloadable artifact, or a failed probe verification. Callers refit
    on None and never score with a model this function rejected.
    """
    import joblib
    directory = model_cache_dir(root, cache_dir)
    manifest_path = directory / MODEL_CACHE_MANIFEST
    artifact_path = directory / MODEL_CACHE_ARTIFACT
    try:
        stored = json.loads(manifest_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    expected = model_cache_manifest(root, config, cache_dir)
    for field in ("config_sha256", "labeled_sha256", "ranking_sha256",
                  "dependency_versions", "sklearn_version", "python_version"):
        if stored.get(field) != expected.get(field):
            return None
    if not stored.get("artifact_sha256") or not artifact_path.exists():
        return None
    if hashlib.sha256(artifact_path.read_bytes()).hexdigest() != stored["artifact_sha256"]:
        return None
    try:
        model = joblib.load(artifact_path)
    except Exception:
        return None
    if not _verify_cached_model(model, stored):
        return None
    return model


def save_cached_model(root: Path, model, config=MODEL_CONFIG, cache_dir=None) -> dict:
    """Store a fitted model with its manifest, atomically.

    The artifact is written first, then the manifest naming its hash, so
    a manifest never points at an artifact that was not fully written.
    Returns the stored manifest.
    """
    import joblib
    directory = model_cache_dir(root, cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    artifact_path = directory / MODEL_CACHE_ARTIFACT
    temp = artifact_path.with_suffix(".joblib.tmp")
    joblib.dump(model, temp)
    os.replace(temp, artifact_path)
    manifest = model_cache_manifest(root, config, cache_dir)
    manifest["artifact_sha256"] = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    atomic_json(directory / MODEL_CACHE_MANIFEST, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Provenance manifest: one machine-readable record naming everything
# behind a snapshot's scores.
#
# The manifest records the exact training-data hash, the feature-recipe
# hash, the dependency versions, the threshold and ranking version, and
# the fitted-model artifact hash, plus one provenance ID naming the
# whole set and the historical evaluation record the scores rest on.
# It is built by score_snapshot and carried in the snapshot's model
# record, so any reader can check what trained the model that scored
# a snapshot without trusting a comment or a filename.
# ---------------------------------------------------------------------------

# Runtime dependencies whose versions can change a fit. The manifest
# records the installed version of each; a version change invalidates
# the model cache and changes the provenance ID by construction.
PROVENANCE_DEPENDENCIES = (
    "requests", "beautifulsoup4", "lxml", "pandas", "numpy",
    "scikit-learn", "joblib", "plotly", "matplotlib", "pillow",
    "icalendar", "tzdata",
)


def _dependency_versions() -> dict:
    """Installed versions of the dependencies that can change a fit."""
    import importlib.metadata
    versions = {}
    for name in PROVENANCE_DEPENDENCIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _fitted_model_hash(model) -> str:
    """SHA-256 of a freshly fitted model's artifact bytes (joblib dump).

    Only valid for a model fitted in this process: a model loaded back
    from disk and re-dumped does not reproduce the same bytes, so a
    cached artifact's hash is always read from its manifest instead.
    """
    import io
    import joblib
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _labeled_rows(root: Path) -> int | None:
    """Data rows in the labeled training file, or None when it is missing."""
    path = _labeled_path(root)
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf8").splitlines()
    return sum(1 for line in lines[1:] if line.strip())


def provenance_inputs(root: Path, config=MODEL_CONFIG) -> dict:
    """The inputs a fit depends on, minus the fitted artifact itself."""
    from .features import ranking_config_hash
    root = Path(root)
    path = _labeled_path(root)
    labeled_sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return dict(config_sha256=model_config_hash(config),
                labeled_sha256=labeled_sha,
                labeled_rows=_labeled_rows(root),
                dependency_versions=_dependency_versions(),
                python_version="%d.%d.%d" % sys.version_info[:3],
                ranking_sha256=ranking_config_hash())


def provenance_id(inputs: dict, model_artifact_sha256) -> str:
    """One ID naming the whole provenance set: inputs plus fitted artifact."""
    return _canonical_hash({**inputs, "model_artifact_sha256": model_artifact_sha256})


def _historical_evaluation(root: Path):
    """The committed evaluation record the scores rest on, if present.

    The historical metrics file is never overwritten by a refresh; the
    manifest names its hash and key figures so the evaluation behind a
    snapshot stays explicit instead of implied.
    """
    path = Path(root) / "models" / "metrics.json"
    try:
        metrics = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    return dict(metrics_file="models/metrics.json",
                metrics_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                accuracy=metrics.get("accuracy"), f1=metrics.get("f1"),
                seed=metrics.get("seed"), n_test=metrics.get("n_test"),
                n_total=metrics.get("n_total"))


def build_provenance_manifest(root: Path, model=None, config=MODEL_CONFIG,
                              artifact_sha256=None, cache_dir=None) -> dict:
    """Build the provenance manifest for one fitted model.

    The artifact hash comes from the caller: the cache manifest after a
    cache save, or the fitted-model hash for a fresh fit. Probe
    predictions are recorded so a later verification can replay them
    without the original snapshot events.
    """
    root = Path(root)
    inputs = provenance_inputs(root, config)
    if artifact_sha256 is None and model is not None:
        artifact_sha256 = _fitted_model_hash(model)
    manifest = dict(inputs)
    manifest["model_artifact_sha256"] = artifact_sha256
    manifest["provenance_id"] = provenance_id(inputs, artifact_sha256)
    if model is not None:
        try:
            import numpy as np
            proba = model.predict_proba(list(MODEL_CACHE_PROBE_TEXTS))
            manifest["probe_predictions"] = {
                text: [float(v) for v in row]
                for text, row in zip(MODEL_CACHE_PROBE_TEXTS,
                                     np.asarray(proba, dtype=float))
            }
        except Exception:
            manifest["probe_predictions"] = None
    else:
        manifest["probe_predictions"] = None
    manifest["evaluation"] = _historical_evaluation(root)
    return manifest


def _training_row_count(labeled, split) -> int:
    """Training rows of the frozen split, without fitting."""
    from sklearn.model_selection import train_test_split
    train_idx, _ = train_test_split(range(len(labeled)), test_size=split["test_size"],
                                    random_state=split["seed"],
                                    stratify=labeled.label.tolist())
    return len(train_idx)


def _fit_model(root: Path, config=MODEL_CONFIG):
    """Fit the frozen recipe on its seed-7 training split.

    Returns (model, labeled frame, training-row count). Used by
    score_snapshot and by provenance verification when no trusted
    cached model exists.
    """
    from sklearn.model_selection import train_test_split
    from .classifier import build_pipeline, load_labeled
    path = root / "data/labeled.csv"
    labeled = load_labeled(str(path))
    split = config["training_split"]
    texts, _, labels, _ = train_test_split(labeled.text.tolist(), labeled.label.tolist(),
                                           test_size=split["test_size"], random_state=split["seed"],
                                           stratify=labeled.label.tolist())
    model = build_pipeline()
    model.fit(texts, labels)
    return model, labeled, len(texts)


def verify_provenance(root: Path, manifest: dict, config=MODEL_CONFIG,
                      cache_dir=None, tolerance: float = 1e-9) -> list[str]:
    """Check a recorded manifest still describes the current environment.

    Returns the problems found; an empty list means the manifest
    verifies: the same inputs, the same fitted artifact, and the same
    probe predictions within tolerance. Same-environment fits
    reproduce predictions exactly, so the tolerance covers float
    serialization only, not fit-to-fit drift. A changed dependency,
    recipe, ranking, data file, artifact, or evaluation record is a
    problem, not a silent pass.
    """
    problems = []
    if not isinstance(manifest, dict):
        return ["provenance manifest must be an object"]
    root = Path(root)
    expected_inputs = provenance_inputs(root, config)
    for field in ("config_sha256", "labeled_sha256", "ranking_sha256"):
        if manifest.get(field) != expected_inputs.get(field):
            problems.append(f"provenance.{field} does not match the current {field}")
    if manifest.get("labeled_rows") != expected_inputs.get("labeled_rows"):
        problems.append("provenance.labeled_rows does not match the current labeled file")
    if manifest.get("dependency_versions") != expected_inputs.get("dependency_versions"):
        problems.append("provenance.dependency_versions do not match the installed versions")
    if manifest.get("python_version") != expected_inputs.get("python_version"):
        problems.append("provenance.python_version does not match the running Python")
    recorded_artifact = manifest.get("model_artifact_sha256")
    if manifest.get("provenance_id") != provenance_id(expected_inputs, recorded_artifact):
        problems.append("provenance.provenance_id does not match the recorded inputs")
    recorded_evaluation = manifest.get("evaluation")
    if recorded_evaluation is not None:
        current_evaluation = _historical_evaluation(root)
        if current_evaluation is None:
            problems.append("provenance.evaluation names a metrics file that is missing")
        elif current_evaluation.get("metrics_sha256") != recorded_evaluation.get("metrics_sha256"):
            problems.append("provenance.evaluation metrics file does not match the recorded hash")
    if recorded_artifact is None:
        return problems
    model = None
    artifact_hash = None
    cached = load_cached_model(root, config=config, cache_dir=cache_dir)
    if cached is not None:
        artifact_path = model_cache_dir(root, cache_dir) / MODEL_CACHE_ARTIFACT
        if artifact_path.exists():
            artifact_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            model = cached
    if artifact_hash is None:
        model, _, _ = _fit_model(root, config)
        artifact_hash = _fitted_model_hash(model)
    if artifact_hash != recorded_artifact:
        problems.append("provenance.model_artifact_sha256 does not match the fitted model")
    recorded_probes = manifest.get("probe_predictions")
    if recorded_probes is not None and model is not None:
        try:
            import numpy as np
            proba = np.asarray(model.predict_proba(list(MODEL_CACHE_PROBE_TEXTS)), dtype=float)
            for index, text in enumerate(MODEL_CACHE_PROBE_TEXTS):
                recorded = recorded_probes.get(text)
                if recorded is None:
                    problems.append(f"provenance.probe_predictions is missing {text!r}")
                    continue
                if np.abs(proba[index] - np.asarray(recorded, dtype=float)).max() > tolerance:
                    problems.append(f"provenance.probe_predictions differ for {text!r}")
        except Exception as exc:
            problems.append(f"provenance.probe_predictions could not be replayed ({exc})")
    return problems


def _model_hash(model: dict) -> str:
    """Hash naming the model behind a snapshot.

    A scorer that reports its own config hash (score_snapshot does) is
    quoted directly; any other scorer dict is hashed canonically so the
    lineage still names exactly what ran.
    """
    if isinstance(model, dict) and model.get("config_sha256"):
        return model["config_sha256"]
    return _canonical_hash(model)


def _lineage(source_sha256, source_etag, source_last_modified, model_sha256) -> dict:
    """One explicit source, model and schema lineage record."""
    return dict(schema_version=SCHEMA_VERSION, source_url=FEED_URL,
                source_sha256=source_sha256, source_etag=source_etag,
                source_last_modified=source_last_modified, model_sha256=model_sha256)


def _json_bytes(value) -> bytes:
    """The exact bytes atomic_json writes, so checksums name the file."""
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf8")


def atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def atomic_json(path: Path, value):
    atomic_bytes(path, _json_bytes(value))


def score_snapshot(events: list[dict], root: Path, use_cache: bool = True,
                   config=None, cache_dir=None) -> dict:
    """Refit the existing model recipe on its original seed-7 training split.

    No old model artifact is shipped in the repo. Do not overwrite historical
    metrics.json or claim its held-out accuracy measures these live texts.

    The fit is immutable work (frozen recipe plus labeled file plus library
    versions), so with use_cache it is reused from the model cache when the
    manifest and the artifact verify against the current inputs; any miss
    or failed verification refits from scratch and repairs the cache. The
    scores are identical either way: the cache only skips the refit. The
    returned model record carries the full provenance manifest: training
    data hash, recipe hash, dependency versions, threshold and ranking
    version, fitted-model artifact hash, one provenance ID naming the
    whole set, and the historical evaluation record.
    """
    import sklearn
    from .classifier import load_labeled
    from .dietary import DIETARY_VERSION, dietary_config_hash
    from .models import Event
    from .digest import score_events
    config = config if config is not None else MODEL_CONFIG
    path = root / "data/labeled.csv"
    labeled = load_labeled(str(path))
    split = config["training_split"]
    model = None
    artifact_sha256 = None
    training_rows = None
    if use_cache:
        model = load_cached_model(root, config=config, cache_dir=cache_dir)
        if model is not None:
            manifest_path = model_cache_dir(root, cache_dir) / MODEL_CACHE_MANIFEST
            try:
                artifact_sha256 = json.loads(
                    manifest_path.read_text(encoding="utf8")).get("artifact_sha256")
            except (OSError, ValueError):
                artifact_sha256 = None
    if model is None:
        model, _, training_rows = _fit_model(root, config)
        if use_cache:
            cache_manifest = save_cached_model(root, model, config=config, cache_dir=cache_dir)
            artifact_sha256 = cache_manifest.get("artifact_sha256")
        else:
            artifact_sha256 = _fitted_model_hash(model)
    if training_rows is None:
        # The cached model was fitted on the same frozen split; the
        # training-row count comes from the split, not the artifact.
        training_rows = _training_row_count(labeled, split)
    provenance = build_provenance_manifest(root, model, config=config,
                                           artifact_sha256=artifact_sha256,
                                           cache_dir=cache_dir)
    scored = score_events([Event.from_dict(e) for e in events], model)
    for row, prediction in zip(events, scored):
        row.update(food_probability=prediction.food_probability, score=prediction.score,
                   food_keywords=prediction.food_keywords,
                   offer_likelihood=prediction.offer_likelihood,
                   evidence_categories=prediction.evidence_categories,
                   access_caveats=prediction.access_caveats,
                   eligibility=prediction.eligibility,
                   evidence_status=prediction.evidence_status,
                   evidence_spans=prediction.evidence_spans,
                   dietary_evidence=prediction.dietary_evidence)
    return dict(recipe="Repository TF-IDF + logistic regression + sigmoid calibration, cv=3",
                seed=split["seed"], training_rows=training_rows, labeled_rows=len(labeled),
                labeled_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), sklearn_version=sklearn.__version__,
                config=config, config_sha256=model_config_hash(config),
                dietary_evidence_version=DIETARY_VERSION,
                dietary_config_sha256=dietary_config_hash(),
                provenance=provenance, provenance_id=provenance["provenance_id"],
                validation="Historical labeled-text evaluation is not validated live-feed precision/recall",
                estimate_notice="Snapshot scores are unverified model estimates (classifier signal combined with deterministic text evidence), not confirmed free-food listings")


def _previous_selected(previous) -> int | None:
    """Selected-event count of the last good snapshot, if one exists."""
    if not previous:
        return None
    diagnostics = previous.get("diagnostics") or {}
    if isinstance(diagnostics.get("selected_events"), int):
        return diagnostics["selected_events"]
    events = previous.get("events")
    return len(events) if isinstance(events, list) else None


def _previous_source_http(previous) -> dict:
    """ETag / Last-Modified recorded on the last good snapshot, if any."""
    source = (previous or {}).get("source") or {}
    http = {}
    if source.get("etag"):
        http["etag"] = source["etag"]
    if source.get("last_modified"):
        http["last_modified"] = source["last_modified"]
    return http


def _previous_last_good(previous, previous_status):
    """Latest time the source was confirmed good, from either record.

    A not-modified response advances the status record's
    last_successful_fetch_at without rewriting the snapshot, so after a
    304 the status time is newer than the snapshot's fetched_at. A
    later failed or suspect refresh must carry that newer time
    forward: seeding it from the snapshot alone moves the last-good
    time backwards, the monotonic check in validate_status rejects
    the health record, and the pending suspect observation is never
    persisted, so it can never be confirmed.
    """
    candidates = []
    for value in ((previous_status or {}).get("last_successful_fetch_at"),
                  (previous or {}).get("fetched_at")):
        if isinstance(value, str) and value:
            try:
                candidates.append((datetime.fromisoformat(value), value))
            except ValueError:
                continue
    if not candidates:
        return None
    return max(candidates)[1]


def _previous_model_hash(previous):
    lineage = (previous or {}).get("lineage") or {}
    if lineage.get("model_sha256"):
        return lineage["model_sha256"]
    model = (previous or {}).get("model") or {}
    if model.get("config_sha256"):
        return model["config_sha256"]
    return None


def _count_change(previous_count, diagnostics) -> tuple[str, bool]:
    """Classify a parsed feed against the last good snapshot.

    Returns (state, suspect). A suspect state (empty_suspect,
    severe_shrink_suspect, zero_unverified_suspect) must not replace the
    snapshot until a second, identical observation confirms it. A zero
    follows the same proof rule on the first run, when there is no
    previous snapshot: an unproven zero is held, never published as an
    initial result.
    """
    new = diagnostics["selected_events"]
    if new == 0:
        # Zero selected events is a verified zero ONLY when every newest
        # UID is demonstrably cancelled or out of window and no record was
        # rejected. A zero that includes an invalid or ambiguous component
        # could be hiding an upcoming event, so it is never verified_empty:
        # it is zero_unverified_suspect until a second identical observation
        # confirms it, and even then it is recorded as confirmed-unverified,
        # not as a verified zero. A feed with no components at all breaks
        # the contract the published feed has always satisfied, so it is
        # only a suspicion. Diagnostics missing the proof fields fail closed
        # to the unverified state.
        if diagnostics["source_components"] == 0:
            return "empty_suspect", True
        invalid = diagnostics.get("invalid_records")
        unique = diagnostics.get("unique_uids")
        cancelled = diagnostics.get("cancelled")
        out_of_window = diagnostics.get("out_of_window")
        if (invalid == 0 and unique is not None and unique > 0
                and cancelled is not None and out_of_window is not None
                and cancelled + out_of_window == unique):
            return "verified_empty", False
        return "zero_unverified_suspect", True
    if previous_count is None:
        return "initial", False
    if previous_count >= SHRINK_MIN_PREVIOUS and new < previous_count * SHRINK_RATIO:
        return "severe_shrink_suspect", True
    if new < previous_count:
        return "shrank", False
    if new > previous_count:
        return "grew", False
    return "stable", False


def _call_fetcher(fetcher, previous_http) -> tuple[bool, object]:
    """Call a fetcher, passing the previous fetch record when it accepts one.

    Returns (accepted_previous, result). The default fetcher
    (fetch_calendar) takes `previous` as a keyword; test doubles may take
    one positional argument or none. A fetcher that accepts neither is
    called with no arguments, preserving the old call contract.
    """
    try:
        params = inspect.signature(fetcher).parameters
    except (TypeError, ValueError):
        return False, fetcher()
    if "previous" in params:
        return True, fetcher(previous=previous_http)
    positional = [p for p in params.values()
                  if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if positional or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values()):
        return True, fetcher(previous_http)
    return False, fetcher()


def _refresh_attempt_id(attempted_at: str, previous_attempt_id,
                        previous_accepted_id) -> str:
    """ID naming one refresh attempt, chained to the attempt before it.

    Deterministic given the recorded state, so replaying the same
    sequence of attempts from the same starting record reproduces the
    same IDs, while two attempts at the same timestamp still differ
    because the chain has moved.
    """
    return _canonical_hash({
        "schema_version": SCHEMA_VERSION,
        "attempted_at": attempted_at,
        "previous_refresh_attempt_id": previous_attempt_id,
        "previous_accepted_snapshot_id": previous_accepted_id,
    })


def _previous_attempt_id(previous_status: dict, previous_history: list):
    if previous_status.get("refresh_attempt_id"):
        return previous_status["refresh_attempt_id"]
    if previous_history:
        return previous_history[-1].get("refresh_attempt_id")
    return None


def _finalize_status(status: dict, previous_history: list, outcome: str,
                     source_sha256, rejection_reasons: list,
                     snapshot_path: Path, snapshot_sha256=None) -> dict:
    """Attach the publication link and history entry to a status record.

    The publication block pairs this status revision with the snapshot
    revision it describes: both IDs plus the snapshot file checksum.
    The history entry is metadata only; values the attempt never
    observed (a count or source hash from a failed fetch) stay null
    instead of being filled in from the last good snapshot.
    """
    if snapshot_sha256 is None and snapshot_path.exists():
        snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    status["publication"] = dict(
        snapshot_path="data/sbengaged-events.json",
        snapshot_sha256=snapshot_sha256,
        accepted_snapshot_id=status.get("accepted_snapshot_id"),
        refresh_attempt_id=status.get("refresh_attempt_id"))
    entry = dict(
        refresh_attempt_id=status.get("refresh_attempt_id"),
        attempted_at=status.get("last_attempt_at"),
        outcome=outcome,
        state=status.get("state"),
        count_change=status.get("count_change"),
        selected_events=status.get("selected_in_last_attempt"),
        previous_selected_events=status.get("previous_selected_events"),
        source_sha256=source_sha256,
        rejection_reasons=list(rejection_reasons),
        accepted_snapshot_id=status.get("accepted_snapshot_id"))
    status["refresh_history"] = truncate_refresh_history(
        [*previous_history, entry])
    return status


def _write_finalized_status(status_path, status, previous_status,
                            previous_history, outcome, source_sha256,
                            rejection_reasons, snapshot_path):
    _finalize_status(status, previous_history, outcome, source_sha256,
                     rejection_reasons, snapshot_path)
    _write_status(status_path, status, previous_status)


# Recorded attempts needed before an adaptive guard threshold could even
# be discussed. Below this, the summary reports the evidence and
# proposes nothing.
HISTORY_EVIDENCE_MINIMUM = 30


def summarize_refresh_history(history: list) -> dict:
    """Summarize recorded refresh outcomes; propose nothing unsupported.

    Rolling-window change is measured only between consecutive accepted
    snapshots in the recorded history, grouped by the weekday of the
    later attempt. A suspect hold counts as confirmed when a later
    accepted attempt carries the confirmed transition, and as
    unconfirmed when the next accepted refresh simply moved on, which
    is the guard false-alarm signal. No observation is synthesized:
    failed attempts with no observed count contribute no delta, and an
    adaptive threshold is never proposed from this summary alone.
    """
    entries = [e for e in (history or []) if isinstance(e, dict)]
    outcomes = {name: 0 for name in ("success", "not_modified", "suspect", "failed")}
    for entry in entries:
        if entry.get("outcome") in outcomes:
            outcomes[entry["outcome"]] += 1
    by_weekday: dict = {}
    accepted = [e for e in entries
                if e.get("outcome") in ("success", "not_modified")
                and isinstance(e.get("selected_events"), int)]
    for earlier, later in zip(accepted, accepted[1:]):
        try:
            weekday = datetime.fromisoformat(
                later["attempted_at"].replace("Z", "+00:00")).strftime("%A")
        except (KeyError, ValueError, AttributeError):
            continue
        bucket = by_weekday.setdefault(
            weekday, {"accepted_transitions": 0, "total_selected_change": 0})
        bucket["accepted_transitions"] += 1
        bucket["total_selected_change"] += (
            later["selected_events"] - earlier["selected_events"])
    for bucket in by_weekday.values():
        bucket["mean_selected_change"] = (
            bucket["total_selected_change"] / bucket["accepted_transitions"])
    suspect_holds = confirmed = unconfirmed = 0
    for index, entry in enumerate(entries):
        if entry.get("outcome") != "suspect":
            continue
        suspect_holds += 1
        following = [e for e in entries[index + 1:]
                     if e.get("outcome") in ("success", "not_modified")]
        if following and str(following[0].get("count_change") or "").endswith(
                "_confirmed"):
            confirmed += 1
        elif following:
            unconfirmed += 1
    if len(entries) < HISTORY_EVIDENCE_MINIMUM:
        basis = (f"insufficient recorded history: {len(entries)} recorded "
                 f"attempts, {HISTORY_EVIDENCE_MINIMUM} needed before an "
                 "adaptive threshold can be assessed")
    else:
        basis = (f"{len(entries)} recorded attempts summarized; any threshold "
                 "change still requires owner review of this evidence")
    return dict(
        recorded_attempts=len(entries),
        outcomes=outcomes,
        rolling_window_change_by_weekday=by_weekday,
        guard=dict(suspect_holds=suspect_holds, confirmed=confirmed,
                   unconfirmed=unconfirmed),
        history_retention_limit=REFRESH_HISTORY_LIMIT,
        adaptive_threshold_proposal=None,
        adaptive_threshold_basis=basis)


def refresh(root: Path, days: int = 14, now=None, fetcher=fetch_calendar, scorer=score_snapshot) -> bool:
    root = Path(root)
    now = now or datetime.now(timezone.utc)
    snapshot_path = root / "data/sbengaged-events.json"
    status_path = root / "data/sbengaged-status.json"
    try:
        previous = json.loads(snapshot_path.read_text(encoding="utf8")) if snapshot_path.exists() else None
    except ValueError:
        raise ValueError("Invalid previous public snapshot: not valid JSON")
    try:
        previous_status = json.loads(status_path.read_text(encoding="utf8")) if status_path.exists() else {}
    except ValueError:
        raise ValueError("Invalid previous refresh status: not valid JSON")
    if previous is not None:
        problems = validate_snapshot(previous)
        if problems:
            raise ValueError("Invalid previous public snapshot: " + "; ".join(problems))
    # Schema migration: a pre-P5 status has no history or revision IDs,
    # and an over-long history truncates deterministically to the newest
    # entries before validation. Nothing is backfilled: attempts that
    # were never recorded stay unrecorded.
    previous_history = truncate_refresh_history(
        previous_status.get("refresh_history"))
    if status_path.exists():
        migrated = dict(previous_status)
        if "refresh_history" in migrated:
            migrated["refresh_history"] = previous_history
        problems = validate_status(migrated)
        if problems:
            raise ValueError("Invalid previous refresh status: " + "; ".join(problems))
    previous_count = _previous_selected(previous)
    previous_accepted_id = snapshot_accepted_id(previous)
    attempt_id = _refresh_attempt_id(
        now.isoformat(), _previous_attempt_id(previous_status, previous_history),
        previous_accepted_id)
    observed_source_sha256 = None
    previous_http = _previous_source_http(previous)
    previous_lineage = dict((previous or {}).get("lineage") or {})
    previous_lineage["schema_version"] = SCHEMA_VERSION
    # Status etag / last_modified always describe the snapshot on disk
    # (the last good one), never a suspect or failed fetch.
    status = dict(schema_version=SCHEMA_VERSION, last_attempt_at=now.isoformat(), success=False,
                  last_successful_fetch_at=_previous_last_good(previous, previous_status),
                  count_change=None, previous_selected_events=previous_count,
                  selected_events=None,
                  pending_count_change=previous_status.get("pending_count_change"),
                  state="failed" if previous is None else "stale",
                  not_modified=False, conditional_request=False,
                  etag=previous_http.get("etag"), last_modified=previous_http.get("last_modified"),
                  attempts=None, lineage=previous_lineage,
                  model_sha256=_previous_model_hash(previous),
                  refresh_attempt_id=attempt_id,
                  accepted_snapshot_id=previous_accepted_id,
                  selected_at_last_success=previous_count,
                  selected_in_last_attempt=None,
                  refresh_history=previous_history)
    try:
        accepted_previous, fetched = _call_fetcher(fetcher, previous_http)
        raw, http = fetched
        http = http or {}
        if "conditional_request" in http:
            status["conditional_request"] = bool(http.get("conditional_request"))
        else:
            status["conditional_request"] = bool(previous_http) and accepted_previous
        status["attempts"] = http.get("attempts")
        if raw is None or http.get("not_modified"):
            # 304: the source is unchanged, so the snapshot file is not
            # rewritten at all; only health moves forward. A pending suspect
            # is cleared because the source now matches the last good fetch.
            if previous is None:
                status.update(success=False, state="failed", not_modified=True,
                              error="Not-modified response with no previous snapshot to preserve")
                _write_finalized_status(
                    status_path, status, previous_status, previous_history,
                    "failed", None, [status["error"]], snapshot_path)
                return False
            status.update(success=True, state="fresh", not_modified=True,
                          last_successful_fetch_at=now.isoformat(),
                          selected_events=previous_count,
                          selected_in_last_attempt=previous_count,
                          count_change="not_modified",
                          pending_count_change=None, error=None,
                          etag=http.get("etag") or previous_http.get("etag"),
                          last_modified=http.get("last_modified") or previous_http.get("last_modified"),
                          lineage=previous_lineage or _lineage(
                              (previous.get("diagnostics") or {}).get("source_sha256"),
                              http.get("etag") or previous_http.get("etag"),
                              http.get("last_modified") or previous_http.get("last_modified"),
                              _previous_model_hash(previous)),
                          model_sha256=_previous_model_hash(previous))
            _write_finalized_status(
                status_path, status, previous_status, previous_history,
                "not_modified",
                (previous.get("diagnostics") or {}).get("source_sha256"),
                [], snapshot_path)
            return True
        events, diagnostics = parse_calendar(raw, now, days)
        diagnostics["schema_version"] = SCHEMA_VERSION
        observed_source_sha256 = diagnostics["source_sha256"]
        status["selected_events"] = diagnostics["selected_events"]
        status["selected_in_last_attempt"] = diagnostics["selected_events"]
        state, suspect = _count_change(previous_count, diagnostics)
        if suspect:
            pending = dict(state=state, selected_events=diagnostics["selected_events"],
                           source_sha256=diagnostics["source_sha256"])
            if status["pending_count_change"] == pending:
                # A second, identical observation confirms the change is
                # real rather than a one-off source glitch.
                state = state.replace("_suspect", "_confirmed")
                status["pending_count_change"] = None
            else:
                if previous_count is None:
                    error = (f"Suspected source problem: {state} (no previous snapshot -> "
                             f"{diagnostics['selected_events']} selected events); publishing "
                             "nothing until a repeat observation confirms it")
                else:
                    error = (f"Suspected source problem: {state} ({previous_count} -> "
                             f"{diagnostics['selected_events']} selected events); keeping the "
                             "last good snapshot until a repeat observation confirms it")
                status.update(
                    count_change=state, pending_count_change=pending,
                    state="stale" if previous is not None else "failed",
                    error=error)
                _write_finalized_status(
                    status_path, status, previous_status, previous_history,
                    "suspect", observed_source_sha256, [error], snapshot_path)
                return False
        model = scorer(events, root)
        model = dict(model)
        model["schema_version"] = SCHEMA_VERSION
        for event in events:
            event["schema_version"] = SCHEMA_VERSION
        model_hash = _model_hash(model)
        # Change-impact analysis runs only here, on an accepted
        # snapshot, against the last good snapshot on disk. A suspect
        # result returned above and a failed fetch never reaches this
        # point, so no delta is ever measured from an unaccepted
        # suspect snapshot and a cancelled event cannot be reanimated
        # by a later failure. The raw cancelled-id list is folded into
        # the delta and not stored separately in diagnostics.
        event_delta = compute_event_delta(
            previous.get("events") if previous is not None else None,
            events,
            cancelled_event_ids=diagnostics.get("cancelled_event_ids", ()),
            out_of_window_event_ids=diagnostics.get("out_of_window_event_ids", ()))
        diagnostics = {key: value for key, value in diagnostics.items()
                       if key not in ("cancelled_event_ids",
                                      "out_of_window_event_ids")}
        diagnostics = {**diagnostics, "count_change": state,
                       "previous_selected_events": previous_count,
                       "event_delta": event_delta}
        lineage = _lineage(diagnostics["source_sha256"], http.get("etag"),
                           http.get("last_modified"), model_hash)
        new_accepted_id = accepted_snapshot_id(
            diagnostics["source_sha256"], diagnostics["window_start"],
            diagnostics["window_end"], model_hash)
        payload = dict(schema_version=SCHEMA_VERSION, classification="public_source_snapshot",
                       fetched_at=now.isoformat(),
                       accepted_snapshot_id=new_accepted_id,
                       refresh_attempt_id=attempt_id,
                       source={"name": "SB Engaged public calendar", "url": FEED_URL, "listing_url": LISTING_URL, **http},
                       coverage="Public calendar only; private events and withheld locations are unavailable",
                       model=model, diagnostics=diagnostics, events=events, lineage=lineage)
        problems = validate_snapshot(payload)
        if problems:
            raise ValueError("Invalid public snapshot: " + "; ".join(problems))
        # Publish the snapshot and its success status as one revision:
        # both records are fully built and validated, with linked IDs
        # and the snapshot checksum, before either file is replaced. If
        # the status write fails after the snapshot lands, the snapshot
        # rolls back to the previous revision so a success status can
        # never describe a snapshot that is not on disk, or the reverse.
        success_status = deepcopy(status)
        success_status.update(
            success=True, state="fresh", last_successful_fetch_at=now.isoformat(),
            error=None, count_change=state, pending_count_change=None,
            etag=http.get("etag"), last_modified=http.get("last_modified"),
            lineage=lineage, model_sha256=model_hash,
            accepted_snapshot_id=new_accepted_id,
            selected_at_last_success=diagnostics["selected_events"],
            selected_in_last_attempt=diagnostics["selected_events"])
        _finalize_status(success_status, previous_history, "success",
                         observed_source_sha256, [], snapshot_path,
                         snapshot_sha256=hashlib.sha256(
                             _json_bytes(payload)).hexdigest())
        problems = validate_status(success_status, previous_last_success=previous_status.get(
            "last_successful_fetch_at"))
        if problems:
            raise ValueError("Invalid refresh status: " + "; ".join(problems))
        previous_snapshot_bytes = (snapshot_path.read_bytes()
                                   if snapshot_path.exists() else None)
        atomic_json(snapshot_path, payload)
        try:
            _write_status(status_path, success_status, previous_status)
        except Exception:
            if previous_snapshot_bytes is None:
                snapshot_path.unlink(missing_ok=True)
            else:
                atomic_bytes(snapshot_path, previous_snapshot_bytes)
            raise
        return True
    except Exception as exc:
        # Deliberately keep the last good source data, with explicit failed status.
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["state"] = "stale" if previous is not None else "failed"
        status["success"] = False
    _write_finalized_status(status_path, status, previous_status,
                            previous_history, "failed",
                            observed_source_sha256, [status["error"]],
                            snapshot_path)
    return status["success"]


def _write_status(path, status, previous_status):
    """Validate the health record before it becomes visible to consumers."""
    previous_last_good = previous_status.get("last_successful_fetch_at")
    problems = validate_status(status, previous_last_success=previous_last_good)
    if problems:
        raise ValueError("Invalid refresh status: " + "; ".join(problems))
    atomic_json(path, status)
