"""Deterministic cross-source event deduplication and clustering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "of",
        "on",
        "the",
        "to",
        "with",
    }
)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_text(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace into single spaces."""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def tokenize_title(title: str) -> frozenset[str]:
    """Return meaningful lowercase tokens for title similarity checks."""
    norm = normalize_text(title)
    if not norm:
        return frozenset()
    tokens = [tok for tok in norm.split() if tok not in _STOPWORDS]
    return frozenset(tokens) if tokens else frozenset(norm.split())


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Compute Jaccard similarity in [0, 1] between two token sets."""
    if not left or not right:
        return 0.0
    inter = len(left & right)
    union = len(left | right)
    return inter / union if union else 0.0


@dataclass(frozen=True)
class EventRecord:
    """Minimal normalized event payload for deduplication."""

    event_id: str
    source: str
    title: str
    start_epoch_minutes: int
    location: str = ""
    evidence_score: int = 0
    has_description: bool = False

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id must be non-empty")
        if not self.source.strip():
            raise ValueError("source must be non-empty")
        if isinstance(self.start_epoch_minutes, bool) or not isinstance(
            self.start_epoch_minutes, int
        ):
            raise TypeError("start_epoch_minutes must be an integer")


@dataclass(frozen=True)
class EventCluster:
    """Representative event merged from one or more duplicate listings."""

    canonical: EventRecord
    member_ids: tuple[str, ...]
    sources: tuple[str, ...]


def _is_duplicate(
    a: EventRecord,
    b: EventRecord,
    *,
    time_window_minutes: int,
    title_threshold: float,
    require_location_match: bool,
) -> bool:
    if abs(a.start_epoch_minutes - b.start_epoch_minutes) > time_window_minutes:
        return False

    loc_a = normalize_text(a.location)
    loc_b = normalize_text(b.location)
    if require_location_match and loc_a and loc_b and loc_a != loc_b:
        return False

    sim = jaccard_similarity(tokenize_title(a.title), tokenize_title(b.title))
    return sim >= title_threshold


def _rank_canonical(record: EventRecord) -> tuple[int, int, int, str]:
    """Higher evidence score and fuller metadata win deterministically."""
    return (
        record.evidence_score,
        1 if record.has_description else 0,
        len(record.location.strip()),
        "" if record.event_id else "",
    )


def deduplicate_events(
    events: Sequence[EventRecord],
    *,
    time_window_minutes: int = 30,
    title_threshold: float = 0.6,
    require_location_match: bool = True,
) -> list[EventCluster]:
    """Cluster duplicate cross-source events and pick a deterministic canonical record."""
    if isinstance(time_window_minutes, bool) or time_window_minutes < 0:
        raise ValueError("time_window_minutes must be a non-negative integer")
    if isinstance(title_threshold, bool) or not (0.0 < title_threshold <= 1.0):
        raise ValueError("title_threshold must lie in (0, 1]")

    seen_ids: set[str] = set()
    for ev in events:
        if ev.event_id in seen_ids:
            raise ValueError(f"duplicate event_id: {ev.event_id}")
        seen_ids.add(ev.event_id)

    ordered = sorted(
        events,
        key=lambda e: (e.start_epoch_minutes, e.event_id),
    )

    groups: list[list[EventRecord]] = []
    for ev in ordered:
        placed = False
        for group in groups:
            if any(
                _is_duplicate(
                    ev,
                    existing,
                    time_window_minutes=time_window_minutes,
                    title_threshold=title_threshold,
                    require_location_match=require_location_match,
                )
                for existing in group
            ):
                group.append(ev)
                placed = True
                break
        if not placed:
            groups.append([ev])

    clusters: list[EventCluster] = []
    for group in groups:
        ranked = sorted(
            group,
            key=lambda e: (
                -_rank_canonical(e)[0],
                -_rank_canonical(e)[1],
                -_rank_canonical(e)[2],
                e.event_id,
            ),
        )
        canonical = ranked[0]
        member_ids = tuple(sorted(e.event_id for e in group))
        sources = tuple(sorted({e.source for e in group}))
        clusters.append(
            EventCluster(
                canonical=canonical,
                member_ids=member_ids,
                sources=sources,
            )
        )

    clusters.sort(key=lambda c: (c.canonical.start_epoch_minutes, c.canonical.event_id))
    return clusters
