"""Invariant and contract regression tests for freefood-radar-sbu.

Covers:
1. iCalendar (.ics) timezone and America/New_York DST transition handling.
2. Malformed calendar feed fail-closed behavior.
3. Deduplication idempotency, permutation invariance, and similarity axioms.
4. Classifier edge-case probability bounds and SHA-256 tamper rejection.
5. validate_publication.py contract enforcement against synthetic mutations.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import validate_publication  # noqa: E402
from radar.classifier import build_pipeline, load_labeled, load_model, predict_proba  # noqa: E402
from radar.event_dedupe import (  # noqa: E402
    EventRecord,
    deduplicate_events,
    jaccard_similarity,
    tokenize_title,
)
from radar.features import analyze_evidence  # noqa: E402
from radar.scrapers.sbengaged import (  # noqa: E402
    FeedError,
    _date,
    _local_time_status,
    parse_calendar,
)

NY = ZoneInfo("America/New_York")


def _wrap_ics(body: str) -> bytes:
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Test//freefood-radar-sbu//EN",
        body.strip(),
        "END:VCALENDAR",
    ]
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def test_dst_spring_forward_and_fall_back_classification() -> None:
    # 2026-03-08 02:30 does not exist in America/New_York (spring-forward gap).
    gap = datetime(2026, 3, 8, 2, 30, tzinfo=NY)
    assert _local_time_status(gap) == "nonexistent"

    # 2026-11-01 01:30 occurs twice in America/New_York (fall-back overlap).
    overlap = datetime(2026, 11, 1, 1, 30, tzinfo=NY)
    assert _local_time_status(overlap) == "ambiguous"

    # Ordinary winter EST and summer EDT wall times are unambiguous.
    est = datetime(2026, 1, 15, 12, 0, tzinfo=NY)
    edt = datetime(2026, 7, 15, 12, 0, tzinfo=NY)
    assert _local_time_status(est) is None
    assert _local_time_status(edt) is None

    # UTC-aware datetimes return None for local DST status.
    assert _local_time_status(datetime(2026, 3, 8, 7, 30, tzinfo=timezone.utc)) is None


def test_date_helper_handles_floating_utc_and_all_day() -> None:
    floating_dt, all_day, floating, status = _date(datetime(2026, 1, 20, 18, 0))
    assert floating is True
    assert all_day is False
    assert floating_dt.tzinfo == NY
    assert status is None

    utc_dt, all_day_u, floating_u, _ = _date(datetime(2026, 7, 20, 22, 0, tzinfo=timezone.utc))
    assert floating_u is False
    assert all_day_u is False
    assert utc_dt.astimezone(NY).hour == 18

    day_dt, all_day_d, floating_d, status_d = _date(datetime(2026, 1, 20).date())
    assert all_day_d is True
    assert floating_d is False
    assert day_dt.tzinfo == NY
    assert day_dt.hour == 0 and day_dt.minute == 0
    assert status_d is None

    with pytest.raises(ValueError, match="DTSTART"):
        _date("2026-01-20")


def test_parse_calendar_utc_roundtrip_and_dst_offsets() -> None:
    # Two events spanning EST (-05:00) and EDT (-04:00) boundaries.
    ics = _wrap_ics(
        "\r\n".join(
            [
                "BEGIN:VEVENT",
                "UID:evt-est-1",
                "DTSTAMP:20260301T120000Z",
                "DTSTART:20260307T230000Z",
                "DTEND:20260308T010000Z",
                "SUMMARY:Free Pizza Study Break",
                "LOCATION:Student Union",
                "URL:https://sbengaged.stonybrook.edu/event/1",
                "END:VEVENT",
                "BEGIN:VEVENT",
                "UID:evt-edt-2",
                "DTSTAMP:20260301T120000Z",
                "DTSTART:20260309T220000Z",
                "DTEND:20260309T233000Z",
                "SUMMARY:Free Bagels Meetup",
                "LOCATION:SAC Ballroom",
                "URL:https://sbengaged.stonybrook.edu/event/2",
                "END:VEVENT",
            ]
        )
    )
    now = datetime(2026, 3, 7, 12, 0, tzinfo=timezone.utc)
    events, diag = parse_calendar(ics, now=now, days=7)
    assert len(events) == 2
    assert diag["selected_events"] == 2

    by_id = {e["uid"]: e for e in events}
    # 23:00Z on Mar 7 is 18:00 EST (-05:00).
    start_est = datetime.fromisoformat(by_id["evt-est-1"]["starts_at"])
    assert start_est.astimezone(NY).utcoffset().total_seconds() == -5 * 3600
    assert start_est.astimezone(timezone.utc) == datetime(2026, 3, 7, 23, 0, tzinfo=timezone.utc)

    # 22:00Z on Mar 9 is 18:00 EDT (-04:00).
    start_edt = datetime.fromisoformat(by_id["evt-edt-2"]["starts_at"])
    assert start_edt.astimezone(NY).utcoffset().total_seconds() == -4 * 3600
    assert start_edt.astimezone(timezone.utc) == datetime(2026, 3, 9, 22, 0, tzinfo=timezone.utc)


def test_parse_calendar_malformed_feeds_fail_closed() -> None:
    now = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(FeedError):
        parse_calendar(b"<html><body>Not a calendar</body></html>", now=now)

    # A single malformed event is quarantined as invalid_uid without emitting a record.
    single_bad, single_diag = parse_calendar(
        _wrap_ics("BEGIN:VEVENT\r\nUID:broken\r\nDTSTART:NOTADATE\r\nEND:VEVENT"),
        now=now,
    )
    assert single_bad == []
    assert single_diag["invalid_records"] == 1

    # Exceeding the invalid-record threshold (> max(3, 5% of components)) fails closed.
    many_bad = "\r\n".join(
        f"BEGIN:VEVENT\r\nUID:broken-{i}\r\nDTSTART:NOTADATE\r\nEND:VEVENT"
        for i in range(4)
    )
    with pytest.raises(FeedError, match="Too many invalid events"):
        parse_calendar(_wrap_ics(many_bad), now=now)

    with pytest.raises(ValueError, match="timezone-aware"):
        parse_calendar(_wrap_ics(""), now=datetime(2026, 3, 1, 12, 0))

    with pytest.raises(ValueError, match="1..90"):
        parse_calendar(_wrap_ics(""), now=now, days=0)

    # Empty valid calendar yields zero events cleanly.
    events, diag = parse_calendar(_wrap_ics(""), now=now, days=7)
    assert events == []
    assert diag["selected_events"] == 0


def test_deduplication_idempotency_and_permutation_invariance() -> None:
    base = [
        EventRecord("e1", "sbengaged", "Free Pizza Night at Student Union", 2000, "Student Union", 2, True),
        EventRecord("e2", "instagram", "Pizza Night at Union (Free!)", 2010, "Student Union", 1, False),
        EventRecord("e3", "corq", "Free Boba Social in SAC", 2000, "SAC", 2, False),
        EventRecord("e4", "sbengaged", "Free Boba Social at SAC", 2015, "SAC", 3, True),
        EventRecord("e5", "sbengaged", "Quantum Computing Seminar", 2500, "Frey Hall", 0, True),
    ]
    baseline = deduplicate_events(base, time_window_minutes=30, title_threshold=0.5)
    baseline_sig = [(c.canonical.event_id, c.member_ids, c.sources) for c in baseline]

    # Idempotency: re-deduplicating canonical records yields singleton clusters with identical IDs.
    reclustered = deduplicate_events(
        [c.canonical for c in baseline],
        time_window_minutes=30,
        title_threshold=0.5,
    )
    assert [c.canonical.event_id for c in reclustered] == [c.canonical.event_id for c in baseline]
    assert all(len(c.member_ids) == 1 for c in reclustered)

    # Permutation invariance across deterministic shuffles.
    rng = random.Random(2027)
    for _ in range(15):
        shuffled = list(base)
        rng.shuffle(shuffled)
        got = deduplicate_events(shuffled, time_window_minutes=30, title_threshold=0.5)
        got_sig = [(c.canonical.event_id, c.member_ids, c.sources) for c in got]
        assert got_sig == baseline_sig


def test_jaccard_similarity_axioms_and_tie_breaking() -> None:
    t1 = tokenize_title("The Free Tacos & Chips Night!")
    t2 = tokenize_title("Free Tacos Night")
    assert jaccard_similarity(t1, t2) == pytest.approx(jaccard_similarity(t2, t1))
    assert jaccard_similarity(t1, t1) == pytest.approx(1.0)
    assert jaccard_similarity(frozenset(), t1) == 0.0
    assert 0.0 <= jaccard_similarity(t1, t2) <= 1.0

    # Equal evidence/description/location length breaks ties by lexicographical event_id.
    a = EventRecord("id-b", "s1", "Free Bagels", 500, "SAC", 2, True)
    b = EventRecord("id-a", "s2", "Free Bagels", 500, "SAC", 2, True)
    clusters = deduplicate_events([a, b], time_window_minutes=15, title_threshold=0.8)
    assert len(clusters) == 1
    assert clusters[0].canonical.event_id == "id-a"


def test_classifier_edge_inputs_and_sha256_tamper_rejection(tmp_path: Path) -> None:
    df = load_labeled()
    model = build_pipeline().fit(df["text"].tolist(), df["label"].tolist())
    edge_texts = [
        "",
        "   \t\n  ",
        "!!! ??? ...",
        "pizza " * 500,
        "Free\u00a0pizza\u00a0for\u00a0everyone",
    ]
    probs = predict_proba(model, edge_texts)
    assert len(probs) == len(edge_texts)
    for p in probs:
        assert 0.0 <= float(p) <= 1.0

    # Mismatched SHA-256 must fail closed before unpickling.
    fake_artifact = tmp_path / "classifier.joblib"
    fake_artifact.write_bytes(b"corrupted-not-a-pickle")
    wrong_hash = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(path=str(fake_artifact), expected_sha256=wrong_hash)

    # Evidence analyzer handles whitespace/punctuation and negated-offer edge cases cleanly.
    ev_empty = analyze_evidence("")
    assert ev_empty.status == "insufficient_evidence"
    assert 0.0 <= ev_empty.offer_likelihood <= 1.0
    ev_neg = analyze_evidence("Free Pizza Night. Just kidding, no food will be served.")
    assert "negated_offer" in ev_neg.caveats
    assert ev_neg.status != "verified"


def _copy_publication_tree(tmp_path: Path) -> Path:
    root = tmp_path / "pub"
    (root / "data").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    for rel in (
        "data/sbengaged-status.json",
        "data/sbengaged-events.json",
        "docs/dashboard.html",
    ):
        shutil.copy2(REPO_ROOT / rel, root / rel)
    return root


def test_validate_publication_contract_mutations_fail_closed(tmp_path: Path) -> None:
    # Unmodified snapshot copy passes validation.
    clean = _copy_publication_tree(tmp_path)
    assert validate_publication.validate(clean) == []

    # Missing status file fails closed.
    missing_status = _copy_publication_tree(tmp_path / "m1")
    (missing_status / "data/sbengaged-status.json").unlink()
    assert any("missing refresh status" in p for p in validate_publication.validate(missing_status))

    # Failed status without error message fails closed.
    failed_no_err = _copy_publication_tree(tmp_path / "m2")
    status_path = failed_no_err / "data/sbengaged-status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["state"] = "failed"
    status["error"] = ""
    status_path.write_text(json.dumps(status), encoding="utf-8")
    assert any("error message" in p for p in validate_publication.validate(failed_no_err))

    # Model hash mismatch between status and snapshot fails closed.
    model_mismatch = _copy_publication_tree(tmp_path / "m3")
    status_path = model_mismatch / "data/sbengaged-status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["model_sha256"] = "f" * 64
    status_path.write_text(json.dumps(status), encoding="utf-8")
    assert any("model_sha256" in p for p in validate_publication.validate(model_mismatch))

    # Tampering snapshot bytes invalidates dashboard provenance SHA-256 check.
    tampered_snap = _copy_publication_tree(tmp_path / "m4")
    snap_path = tampered_snap / "data/sbengaged-events.json"
    snap_bytes = snap_path.read_bytes() + b"\n"
    snap_path.write_bytes(snap_bytes)
    assert hashlib.sha256(snap_bytes).hexdigest() != hashlib.sha256(
        (REPO_ROOT / "data/sbengaged-events.json").read_bytes()
    ).hexdigest()
    assert any("sha256" in p.lower() for p in validate_publication.validate(tampered_snap))

    # Seeded record marker injected into dashboard HTML fails closed.
    seeded = _copy_publication_tree(tmp_path / "m5")
    dash_path = seeded / "docs/dashboard.html"
    dash_path.write_text(dash_path.read_text(encoding="utf-8") + "\n<!-- seed-999 -->\n", encoding="utf-8")
    assert any("seeded" in p for p in validate_publication.validate(seeded))
