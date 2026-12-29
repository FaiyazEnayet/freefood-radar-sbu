"""Unit tests for cross-source event deduplication and clustering."""

from __future__ import annotations

import math

import pytest

from radar.event_dedupe import (
    EventRecord,
    deduplicate_events,
    jaccard_similarity,
    tokenize_title,
)


def test_merges_near_duplicate_events_and_picks_richest_canonical() -> None:
    events = [
        EventRecord(
            event_id="e1",
            source="sbengaged",
            title="Free Pizza Night at the Union",
            start_epoch_minutes=1000,
            location="Student Union",
            evidence_score=1,
            has_description=False,
        ),
        EventRecord(
            event_id="e2",
            source="instagram",
            title="Pizza Night at Student Union (Free!)",
            start_epoch_minutes=1015,
            location="Student Union",
            evidence_score=3,
            has_description=True,
        ),
        EventRecord(
            event_id="e3",
            source="sbengaged",
            title="Career Fair Coffee Chat",
            start_epoch_minutes=1000,
            location="SAC Ballroom",
            evidence_score=2,
            has_description=True,
        ),
    ]
    clusters = deduplicate_events(events, time_window_minutes=30, title_threshold=0.5)
    assert len(clusters) == 2

    # Sorted by (canonical.start_epoch_minutes, canonical.event_id): e3 (1000), e2 (1015).
    assert [c.canonical.event_id for c in clusters] == ["e3", "e2"]

    solo = clusters[0]
    assert solo.member_ids == ("e3",)

    merged = clusters[1]
    assert merged.canonical.event_id == "e2"
    assert merged.member_ids == ("e1", "e2")
    assert merged.sources == ("instagram", "sbengaged")


def test_respects_time_window_and_location_mismatch() -> None:
    e_a = EventRecord("a", "s1", "Boba Social", 1000, location="SAC")
    e_b = EventRecord("b", "s2", "Boba Social", 1060, location="SAC")
    e_c = EventRecord("c", "s2", "Boba Social", 1005, location="Melville Library")

    clusters = deduplicate_events([e_a, e_b, e_c], time_window_minutes=30)
    assert len(clusters) == 3

    relaxed = deduplicate_events(
        [e_a, e_c],
        time_window_minutes=30,
        require_location_match=False,
    )
    assert len(relaxed) == 1


def test_similarity_and_validation() -> None:
    t1 = tokenize_title("The Free Taco Social!")
    t2 = tokenize_title("Free Taco Social at Union")
    assert math.isclose(jaccard_similarity(t1, t2), 0.75)

    dup = EventRecord("x", "s1", "Demo", 100)
    with pytest.raises(ValueError, match="duplicate event_id"):
        deduplicate_events([dup, dup])

    with pytest.raises(ValueError, match="title_threshold"):
        deduplicate_events([dup], title_threshold=0.0)
