"""P5: status-driven, revision-consistent publication and refresh history.

Every refresh attempt carries an ID, every accepted snapshot carries an ID
derived from its source hash, coverage window, and model recipe, and the
status, snapshot, and rendered dashboard are linked by those IDs plus file
checksums. Failure injection at fetch, parse, scorer, snapshot write,
status write, and renderer must never publish a mismatched success
revision. Counts are three distinct fields, and the bounded metadata-only
history records failures and confirmed or unconfirmed transitions without
inventing observations that never happened. Fixture feeds are used only
inside these tests, never as published data.
"""
import hashlib
import json
import shutil
import sys
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "portfolio_ui"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from radar import live
from radar.live import refresh, summarize_refresh_history
from radar.schema import (
    REFRESH_HISTORY_LIMIT,
    accepted_snapshot_id,
    snapshot_accepted_id,
    validate_snapshot,
    validate_status,
)
from radar.scrapers.sbengaged import FeedError
from refresh_sbengaged import run_refresh
import validate_publication

NOW = datetime(2026, 10, 17, 12, tzinfo=timezone.utc)
FIXTURES = REPO_ROOT / "tests" / "fixtures"
MODEL_HASH = "ab" * 32
SCORER = lambda rows, root: {"recipe": "fixture scorer", "config_sha256": MODEL_HASH}
URL = "https://sbengaged.stonybrook.edu/rsvp?id=1"


def fixture(name):
    return (FIXTURES / name).read_bytes()


def feed(name):
    return lambda: (fixture(name), {})


def status_of(root):
    return json.loads((Path(root) / "data/sbengaged-status.json").read_text())


def snapshot_of(root):
    return json.loads((Path(root) / "data/sbengaged-events.json").read_text())


def snapshot_bytes(root):
    return (Path(root) / "data/sbengaged-events.json").read_bytes()


def seed(root, name="sbengaged_full.ics", now=NOW):
    assert refresh(root, now=now, fetcher=feed(name), scorer=SCORER)
    return snapshot_of(root)


def make_dashboard_root(tmp_path):
    root = tmp_path / "root"
    for sub in ("data", "models", "docs", "portfolio_ui"):
        (root / sub).mkdir(parents=True)
    shutil.copy(REPO_ROOT / "models/metrics.json", root / "models/metrics.json")
    shutil.copy(REPO_ROOT / "data/seed_events.json", root / "data/seed_events.json")
    shutil.copy(REPO_ROOT / "portfolio_ui/original-dashboard-snapshot.html",
                root / "portfolio_ui/original-dashboard-snapshot.html")
    return root


def evidence_of(root):
    html = (Path(root) / "docs/dashboard.html").read_text(encoding="utf8")
    match = __import__("re").search(r"const EVIDENCE=(.*?);\n", html, __import__("re").S)
    assert match
    return json.loads(match.group(1).replace("<\\/", "</"))


def calendar(*events):
    return ("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//tests//EN\r\n"
            + "".join(events) + "END:VCALENDAR\r\n").encode()


def vevent(uid="one", extra="", summary="Free pizza",
           start="20261018T160000Z", end="20261018T180000Z"):
    return (f"BEGIN:VEVENT\r\nUID:{uid}\r\nDTSTART:{start}\r\nDTEND:{end}\r\n"
            f"SUMMARY:{summary}\r\nDESCRIPTION:Food provided\r\n"
            f"LOCATION:SAC 302\r\nURL:{URL}\r\n{extra}END:VEVENT\r\n")


# ---------------------------------------------------------------------------
# Identity: accepted snapshot ID and refresh attempt ID
# ---------------------------------------------------------------------------

def test_stage3_freefood_radar_5_accepted_id_names_source_window_and_recipe(tmp_path):
    snapshot = seed(tmp_path)
    diagnostics = snapshot["diagnostics"]
    expected = accepted_snapshot_id(
        diagnostics["source_sha256"], diagnostics["window_start"],
        diagnostics["window_end"], MODEL_HASH)
    assert snapshot["accepted_snapshot_id"] == expected
    assert snapshot_accepted_id(snapshot) == expected
    status = status_of(tmp_path)
    assert status["accepted_snapshot_id"] == expected
    assert status["refresh_attempt_id"] == snapshot["refresh_attempt_id"]
    assert status["publication"]["accepted_snapshot_id"] == expected
    assert status["publication"]["refresh_attempt_id"] == status["refresh_attempt_id"]
    assert status["publication"]["snapshot_sha256"] == hashlib.sha256(
        snapshot_bytes(tmp_path)).hexdigest()
    # A different model recipe is a different accepted snapshot.
    assert accepted_snapshot_id(diagnostics["source_sha256"], diagnostics["window_start"],
                                diagnostics["window_end"], "cd" * 32) != expected
    # A different coverage window is a different accepted snapshot.
    assert accepted_snapshot_id(diagnostics["source_sha256"], diagnostics["window_start"],
                                "2026-11-01T12:00:00+00:00", MODEL_HASH) != expected


def test_stage3_freefood_radar_5_ids_are_deterministic_and_attempts_chain(tmp_path):
    roots = [tmp_path / "a", tmp_path / "b"]
    sequences = []
    for root in roots:
        root.mkdir()
        seed(root)
        assert refresh(root, now=NOW, fetcher=feed("sbengaged_moderate.ics"),
                       scorer=SCORER)
        history = status_of(root)["refresh_history"]
        sequences.append([(e["refresh_attempt_id"], e["accepted_snapshot_id"])
                          for e in history])
    # Same starting state and same attempts reproduce the same IDs.
    assert sequences[0] == sequences[1]
    # Two attempts at the same timestamp still get distinct attempt IDs.
    assert sequences[0][0][0] != sequences[0][1][0]


def test_stage3_freefood_radar_5_schema_rejects_tampered_ids(tmp_path):
    snapshot = seed(tmp_path)
    tampered = deepcopy(snapshot)
    tampered["accepted_snapshot_id"] = "0" * 64
    assert any("accepted_snapshot_id" in p for p in validate_snapshot(tampered))
    status = status_of(tmp_path)
    assert validate_status(status) == []
    bad_history = deepcopy(status)
    bad_history["refresh_history"] = [{"outcome": "success"}]
    assert validate_status(bad_history)
    over_limit = deepcopy(status)
    over_limit["refresh_history"] = status["refresh_history"] * (
        REFRESH_HISTORY_LIMIT + 1)
    assert any("refresh_history" in p for p in validate_status(over_limit))


# ---------------------------------------------------------------------------
# Three distinct counts
# ---------------------------------------------------------------------------

def test_stage3_freefood_radar_5_three_counts_stay_distinct_on_suspect(tmp_path):
    seed(tmp_path)  # 30 selected at last success
    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_shrunk.ics"),
                   scorer=SCORER) is False  # suspect: 5 observed, held
    status = status_of(tmp_path)
    assert status["selected_at_last_success"] == 30
    assert status["selected_in_last_attempt"] == 5
    assert len(snapshot_of(tmp_path)["events"]) == 30


def test_stage3_freefood_radar_5_unobserved_attempt_count_is_null(tmp_path):
    seed(tmp_path)

    def fail():
        raise FeedError("HTTP 503")

    assert refresh(tmp_path, now=NOW, fetcher=fail, scorer=SCORER) is False
    status = status_of(tmp_path)
    assert status["selected_at_last_success"] == 30
    assert status["selected_in_last_attempt"] is None
    entry = status["refresh_history"][-1]
    assert entry["outcome"] == "failed"
    assert entry["selected_events"] is None
    assert entry["source_sha256"] is None
    assert entry["rejection_reasons"]
    assert entry["accepted_snapshot_id"] == status["accepted_snapshot_id"]


def test_stage3_freefood_radar_5_dashboard_counts_and_manifest(tmp_path):
    root = make_dashboard_root(tmp_path)
    assert run_refresh(root, 14, fetcher=feed("sbengaged_full.ics"),
                       scorer=SCORER, now=NOW) == 0
    # A suspect attempt moves only the last-attempt count; the dashboard
    # header fields must source from this status revision, not the snapshot.
    assert run_refresh(root, 14, fetcher=feed("sbengaged_shrunk.ics"),
                       scorer=SCORER, now=NOW) == 1
    status, snapshot = status_of(root), snapshot_of(root)
    evidence = evidence_of(root)
    counts = evidence["sbengaged_counts"]
    assert counts["selected_at_last_success"] == 30
    assert counts["selected_in_last_attempt"] == 5
    # Fixture events end in October 2026, so none is active at render time;
    # the active count is derived from the snapshot, not copied from either
    # status count.
    assert counts["active_right_now_derived_from_snapshot"] == 0
    manifest = evidence["publication_manifest"]
    assert manifest["accepted_snapshot_id"] == snapshot["accepted_snapshot_id"]
    assert manifest["accepted_snapshot_id"] == status["accepted_snapshot_id"]
    assert manifest["refresh_attempt_id"] == status["refresh_attempt_id"]
    assert manifest["snapshot"]["sha256"] == hashlib.sha256(
        snapshot_bytes(root)).hexdigest()
    assert manifest["status"]["sha256"] == hashlib.sha256(
        (root / "data/sbengaged-status.json").read_bytes()).hexdigest()
    assert validate_publication.validate(root) == []


def test_stage3_freefood_radar_5_renderer_refuses_mismatched_revision(tmp_path):
    from bs4 import BeautifulSoup
    import renderer
    root = make_dashboard_root(tmp_path)
    seed(root)
    status = status_of(root)
    status["accepted_snapshot_id"] = "f" * 64
    (root / "data/sbengaged-status.json").write_text(json.dumps(status))
    data = {"repo": "freefood-radar", "figures": [], "tables": [],
            "recommendations": []}
    with pytest.raises(ValueError, match="accepted_snapshot_id"):
        renderer.enrich(data, BeautifulSoup("", "html.parser"), root)


# ---------------------------------------------------------------------------
# Failure injection: fetch, parse, scorer, snapshot write, status write,
# renderer. The snapshot never changes and no success revision is mismatched.
# ---------------------------------------------------------------------------

def assert_failure_keeps_revision(root, before_bytes, before_status):
    assert snapshot_bytes(root) == before_bytes
    status = status_of(root)
    assert status["success"] is False
    assert status["accepted_snapshot_id"] == before_status["accepted_snapshot_id"]
    assert status["selected_at_last_success"] == 30
    assert status["publication"]["snapshot_sha256"] == hashlib.sha256(
        before_bytes).hexdigest()
    assert status["refresh_history"][-1]["outcome"] == "failed"
    assert status["refresh_history"][-1]["accepted_snapshot_id"] == \
        before_status["accepted_snapshot_id"]
    return status


def test_stage3_freefood_radar_5_fetch_failure_injection(tmp_path):
    seed(tmp_path)
    before, before_status = snapshot_bytes(tmp_path), status_of(tmp_path)

    def fail():
        raise FeedError("HTTP 503")

    assert refresh(tmp_path, now=NOW, fetcher=fail, scorer=SCORER) is False
    assert_failure_keeps_revision(tmp_path, before, before_status)


def test_stage3_freefood_radar_5_parse_failure_injection(tmp_path):
    seed(tmp_path)
    before, before_status = snapshot_bytes(tmp_path), status_of(tmp_path)
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (b"not a calendar", {}),
                   scorer=SCORER) is False
    status = assert_failure_keeps_revision(tmp_path, before, before_status)
    assert status["selected_in_last_attempt"] is None
    assert status["refresh_history"][-1]["source_sha256"] is None


def test_stage3_freefood_radar_5_scorer_failure_injection(tmp_path):
    seed(tmp_path)
    before, before_status = snapshot_bytes(tmp_path), status_of(tmp_path)

    def bad_scorer(rows, root):
        raise RuntimeError("scorer exploded")

    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_moderate.ics"),
                   scorer=bad_scorer) is False
    status = assert_failure_keeps_revision(tmp_path, before, before_status)
    # The parse was observed before the scorer failed, so the attempt count
    # and source hash are recorded; nothing else is invented.
    assert status["selected_in_last_attempt"] == 20
    assert status["refresh_history"][-1]["selected_events"] == 20
    assert status["refresh_history"][-1]["source_sha256"]


def test_stage3_freefood_radar_5_snapshot_write_failure_injection(tmp_path, monkeypatch):
    seed(tmp_path)
    before, before_status = snapshot_bytes(tmp_path), status_of(tmp_path)
    real_atomic = live.atomic_json

    def failing_atomic(path, value):
        if Path(path).name == "sbengaged-events.json":
            raise OSError("disk full during snapshot write")
        return real_atomic(path, value)

    monkeypatch.setattr(live, "atomic_json", failing_atomic)
    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_moderate.ics"),
                   scorer=SCORER) is False
    assert_failure_keeps_revision(tmp_path, before, before_status)


def test_stage3_freefood_radar_5_status_write_failure_rolls_back_snapshot(
        tmp_path, monkeypatch):
    seed(tmp_path)
    before, before_status = snapshot_bytes(tmp_path), status_of(tmp_path)
    real_atomic = live.atomic_json
    calls = {"status": 0}

    def failing_atomic(path, value):
        if Path(path).name == "sbengaged-status.json":
            calls["status"] += 1
            if calls["status"] == 1:
                raise OSError("disk full during status write")
        return real_atomic(path, value)

    monkeypatch.setattr(live, "atomic_json", failing_atomic)
    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_moderate.ics"),
                   scorer=SCORER) is False
    # The new snapshot was rolled back: the published pair is still the old
    # revision, and the status honestly records the failed attempt instead
    # of claiming the new snapshot succeeded.
    status = assert_failure_keeps_revision(tmp_path, before, before_status)
    assert status["selected_in_last_attempt"] == 20


def test_stage3_freefood_radar_5_renderer_failure_keeps_old_dashboard_and_gate_rejects(
        tmp_path, monkeypatch):
    root = make_dashboard_root(tmp_path)
    assert run_refresh(root, 14, fetcher=feed("sbengaged_full.ics"),
                       scorer=SCORER, now=NOW) == 0
    dashboard_before = (root / "docs/dashboard.html").read_bytes()
    import renderer

    def bad_render(*args, **kwargs):
        raise RuntimeError("renderer exploded")

    monkeypatch.setattr(renderer, "render", bad_render)
    assert run_refresh(root, 14, fetcher=feed("sbengaged_moderate.ics"),
                       scorer=SCORER, now=NOW) == 1
    # The old dashboard generation is intact, and the publication validator
    # (the pre-commit gate) rejects pairing it with the new snapshot/status.
    assert (root / "docs/dashboard.html").read_bytes() == dashboard_before
    problems = validate_publication.validate(root)
    assert problems


# ---------------------------------------------------------------------------
# Suspect, confirmed, cancelled, and expired behavior
# ---------------------------------------------------------------------------

def test_stage3_freefood_radar_5_history_records_suspect_then_confirmed(tmp_path):
    seed(tmp_path)
    before = snapshot_bytes(tmp_path)
    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_shrunk.ics"),
                   scorer=SCORER) is False
    assert snapshot_bytes(tmp_path) == before
    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_shrunk.ics"),
                   scorer=SCORER) is True
    history = status_of(tmp_path)["refresh_history"]
    assert [e["outcome"] for e in history] == ["success", "suspect", "success"]
    assert history[1]["count_change"] == "severe_shrink_suspect"
    assert history[1]["selected_events"] == 5
    assert history[1]["rejection_reasons"]
    assert history[2]["count_change"] == "severe_shrink_confirmed"
    assert history[2]["selected_events"] == 5
    assert len(snapshot_of(tmp_path)["events"]) == 5


def test_stage3_freefood_radar_5_cancelled_and_expired_listings(tmp_path):
    active = calendar(vevent("one"), vevent("two", summary="Free bagels"))
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (active, {}), scorer=SCORER)
    cancelled = calendar(
        vevent("one", extra="SEQUENCE:2\r\nSTATUS:CANCELLED\r\n"),
        vevent("two", summary="Free bagels"))
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (cancelled, {}), scorer=SCORER)
    assert [row["uid"] for row in snapshot_of(tmp_path)["events"]] == ["two"]
    before = snapshot_bytes(tmp_path)

    def fail():
        raise FeedError("HTTP 503")

    assert refresh(tmp_path, now=NOW, fetcher=fail, scorer=SCORER) is False
    # The cancelled listing is not reanimated by the failed attempt.
    assert snapshot_bytes(tmp_path) == before
    # A verified empty feed (cancelled or out of window only) is accepted.
    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_verified_empty.ics"),
                   scorer=SCORER) is True
    status = status_of(tmp_path)
    assert snapshot_of(tmp_path)["events"] == []
    assert status["selected_at_last_success"] == 0
    assert status["selected_in_last_attempt"] == 0
    assert status["count_change"] == "verified_empty"


def test_stage3_freefood_radar_5_not_modified_keeps_revision(tmp_path):
    seed(tmp_path)
    before, before_status = snapshot_bytes(tmp_path), status_of(tmp_path)
    assert refresh(tmp_path, now=NOW + timedelta(days=1),
                   fetcher=lambda: (None, {"not_modified": True, "attempts": 1}),
                   scorer=SCORER) is True
    assert snapshot_bytes(tmp_path) == before
    status = status_of(tmp_path)
    assert status["accepted_snapshot_id"] == before_status["accepted_snapshot_id"]
    assert status["selected_at_last_success"] == 30
    assert status["selected_in_last_attempt"] == 30
    assert status["refresh_history"][-1]["outcome"] == "not_modified"


# ---------------------------------------------------------------------------
# History retention, schema migration, and evidence summary
# ---------------------------------------------------------------------------

def test_stage3_freefood_radar_5_legacy_artifacts_migrate(tmp_path):
    snapshot = seed(tmp_path)
    legacy_snapshot = deepcopy(snapshot)
    for key in ("accepted_snapshot_id", "refresh_attempt_id"):
        legacy_snapshot.pop(key)
    (tmp_path / "data/sbengaged-events.json").write_text(
        json.dumps(legacy_snapshot, indent=2) + "\n")
    legacy_status = status_of(tmp_path)
    for key in ("accepted_snapshot_id", "refresh_attempt_id",
                "selected_at_last_success", "selected_in_last_attempt",
                "refresh_history", "publication"):
        legacy_status.pop(key)
    (tmp_path / "data/sbengaged-status.json").write_text(
        json.dumps(legacy_status, indent=2) + "\n")

    def fail():
        raise FeedError("HTTP 503")

    assert refresh(tmp_path, now=NOW, fetcher=fail, scorer=SCORER) is False
    status = status_of(tmp_path)
    # The legacy snapshot identity is derived from its own recorded source,
    # window, and model recipe; history starts from this attempt only.
    assert status["accepted_snapshot_id"] == snapshot["accepted_snapshot_id"]
    assert status["selected_at_last_success"] == 30
    assert len(status["refresh_history"]) == 1
    assert status["refresh_history"][0]["outcome"] == "failed"
    assert validate_status(status) == []


def test_stage3_freefood_radar_5_history_retention_is_bounded_and_deterministic(tmp_path):
    seed(tmp_path)
    status = status_of(tmp_path)
    entry = status["refresh_history"][0]
    # Fixture history entries, used only to exercise retention.
    status["refresh_history"] = [
        {**entry, "refresh_attempt_id": "%064x" % i,
         "attempted_at": (NOW + timedelta(days=i)).isoformat()}
        for i in range(REFRESH_HISTORY_LIMIT + 40)]
    (tmp_path / "data/sbengaged-status.json").write_text(
        json.dumps(status, indent=2) + "\n")
    assert refresh(tmp_path, now=NOW, fetcher=feed("sbengaged_moderate.ics"),
                   scorer=SCORER) is True
    history = status_of(tmp_path)["refresh_history"]
    assert len(history) == REFRESH_HISTORY_LIMIT
    # The newest entries survive, in order, with the current attempt last.
    assert history[-1]["outcome"] == "success"
    assert history[-2]["refresh_attempt_id"] == "%064x" % (REFRESH_HISTORY_LIMIT + 39)
    assert validate_status(status_of(tmp_path)) == []


def history_entry(day_offset, outcome, selected, count_change=None, source="a" * 64):
    return {
        "refresh_attempt_id": "%064x" % (day_offset + 1000),
        "attempted_at": (datetime(2026, 10, 5, 12, tzinfo=timezone.utc)
                         + timedelta(days=day_offset)).isoformat(),
        "outcome": outcome, "state": "fresh" if outcome == "success" else "stale",
        "count_change": count_change, "selected_events": selected,
        "previous_selected_events": None, "source_sha256": source,
        "rejection_reasons": [], "accepted_snapshot_id": "b" * 64,
    }


def test_stage3_freefood_radar_5_history_summary_uses_recorded_evidence_only():
    # Fixture history: two accepted Mondays, one suspect that the next
    # accepted refresh did not confirm (a guard false alarm candidate).
    history = [
        history_entry(0, "success", 30, "initial"),          # Monday
        history_entry(1, "suspect", 5, "severe_shrink_suspect"),
        history_entry(7, "success", 28, "shrank"),           # Monday
        history_entry(8, "failed", None, None, source=None),
    ]
    summary = summarize_refresh_history(history)
    assert summary["recorded_attempts"] == 4
    assert summary["outcomes"] == {"success": 2, "suspect": 1, "failed": 1,
                                   "not_modified": 0}
    assert summary["guard"]["suspect_holds"] == 1
    assert summary["guard"]["confirmed"] == 0
    assert summary["guard"]["unconfirmed"] == 1
    monday = summary["rolling_window_change_by_weekday"]["Monday"]
    assert monday["accepted_transitions"] == 1
    assert monday["mean_selected_change"] == -2.0
    # Four recorded attempts cannot support an adaptive threshold.
    assert summary["adaptive_threshold_proposal"] is None
    assert "insufficient" in summary["adaptive_threshold_basis"]


def test_stage3_freefood_radar_5_history_summary_empty_history_proposes_nothing():
    summary = summarize_refresh_history([])
    assert summary["recorded_attempts"] == 0
    assert summary["adaptive_threshold_proposal"] is None
    assert summary["rolling_window_change_by_weekday"] == {}


# ---------------------------------------------------------------------------
# Checksum and link validator rejects divergent generations
# ---------------------------------------------------------------------------

def good_dashboard_root(tmp_path):
    root = make_dashboard_root(tmp_path)
    assert run_refresh(root, 14, fetcher=feed("sbengaged_full.ics"),
                       scorer=SCORER, now=NOW) == 0
    assert validate_publication.validate(root) == []
    return root


def test_stage3_freefood_radar_5_validator_rejects_tampered_snapshot(tmp_path):
    root = good_dashboard_root(tmp_path)
    snapshot = snapshot_of(root)
    snapshot["events"][0]["title"] = "Tampered title"
    (root / "data/sbengaged-events.json").write_text(
        json.dumps(snapshot, indent=2) + "\n")
    problems = validate_publication.validate(root)
    assert any("sha256" in p or "checksum" in p or "manifest" in p
               for p in problems)


def test_stage3_freefood_radar_5_validator_rejects_tampered_status(tmp_path):
    root = good_dashboard_root(tmp_path)
    status = status_of(root)
    status["selected_at_last_success"] = 999
    (root / "data/sbengaged-status.json").write_text(
        json.dumps(status, indent=2) + "\n")
    problems = validate_publication.validate(root)
    assert any("selected_at_last_success" in p or "manifest" in p
               for p in problems)


def test_stage3_freefood_radar_5_validator_rejects_tampered_dashboard(tmp_path):
    root = good_dashboard_root(tmp_path)
    html = (root / "docs/dashboard.html").read_text(encoding="utf8")
    status = status_of(root)
    html = html.replace(status["refresh_attempt_id"], "0" * 64)
    (root / "docs/dashboard.html").write_text(html, encoding="utf8")
    problems = validate_publication.validate(root)
    assert any("manifest" in p or "refresh_attempt_id" in p for p in problems)


def test_stage3_freefood_radar_5_validator_rejects_half_migrated_generation(tmp_path):
    # The committed pre-P5 generation (no IDs, no manifest) stays valid
    # until the next refresh regenerates it, which the validator run on
    # the committed artifacts in CI proves. Rolling the JSON files back
    # to legacy while the dashboard names the new revision is a
    # divergent, half-migrated generation and is rejected.
    root = good_dashboard_root(tmp_path)
    status, snapshot = status_of(root), snapshot_of(root)
    for key in ("accepted_snapshot_id", "refresh_attempt_id"):
        snapshot.pop(key)
    for key in ("accepted_snapshot_id", "refresh_attempt_id",
                "selected_at_last_success", "selected_in_last_attempt",
                "refresh_history", "publication"):
        status.pop(key)
    (root / "data/sbengaged-events.json").write_text(
        json.dumps(snapshot, indent=2) + "\n")
    (root / "data/sbengaged-status.json").write_text(
        json.dumps(status, indent=2) + "\n")
    problems = validate_publication.validate(root)
    assert any("manifest" in p for p in problems)  # dashboard is newer
