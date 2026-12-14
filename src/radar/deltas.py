"""Event-identity and change-impact analysis between accepted snapshots.

Students care about what changed since the last successful snapshot, not
only raw counts. This module compares two accepted snapshots from the
same public feed and classifies every event identity into one
deterministic transition: added, removed, cancelled, updated (with the
specific change categories), or unchanged.

Identity is the canonical UID from the source, carried as its stable
hashed id (the same id the parser and the snapshot schema use), so an
edit to a title, time, or venue keeps the same identity instead of
looking like a removal plus an addition. A content fingerprint over
the public event fields distinguishes an edit from no change; scores
are compared separately, so a model refit alone never rewrites an
event's fingerprint.

Explicit cancellation is distinguished from plain source
disappearance: the parser records the canonical ids the source marked
cancelled, and only a disappeared identity in that set is reported as
cancelled. Anything else that vanishes is reported as removed, with no
inferred reason, event, or location.

The comparison basis must be an accepted snapshot. A suspect snapshot
that was held back pending confirmation is never a basis: comparing
against it would publish changes measured from data that was never
accepted. Callers pass ``previous_accepted=False`` for such a basis
and the comparison is refused. The refresh path only ever compares
against the last good snapshot on disk, and only after the new
snapshot has been accepted, so a failed or suspect fetch produces no
delta and cannot reanimate a cancelled event.
"""
from __future__ import annotations

import hashlib
import json
import re

# Public content fields that make up an event's fingerprint. Scores,
# evidence, and source timestamps are excluded on purpose: a rescore or
# a republish with identical content is not an event edit.
FINGERPRINT_FIELDS = (
    "title", "description", "club", "location", "location_visibility",
    "starts_at", "ends_at", "all_day", "url",
)

CATEGORIES = (
    "added", "removed", "cancelled", "out_of_window", "time_rescheduled",
    "venue_disclosed", "venue_withheld", "venue_changed",
    "title_updated", "description_updated", "score_changed",
)

# Scores closer than this are the same score; the tolerance covers
# float serialization only, not a real rescore.
SCORE_TOLERANCE = 1e-9


def canonical_id(uid: str) -> str:
    """The stable event id for a source UID, as used across snapshots."""
    return hashlib.sha256(str(uid).encode("utf8")).hexdigest()[:20]


def _norm_text(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _fingerprint_payload(event: dict) -> dict:
    payload = {}
    for field in FINGERPRINT_FIELDS:
        value = event.get(field)
        if isinstance(value, str):
            value = _norm_text(value)
        payload[field] = value
    return payload


def event_fingerprint(event: dict) -> str:
    """SHA-256 of the event's public content, excluding identity and score."""
    return hashlib.sha256(
        json.dumps(_fingerprint_payload(event), sort_keys=True,
                   separators=(",", ":"), default=str).encode("utf8")
    ).hexdigest()


def _identity(event: dict) -> str:
    uid = event.get("uid")
    if not isinstance(uid, str) or not uid.strip():
        raise ValueError("event without a UID has no defensible identity")
    return uid


def _winner_key(event: dict) -> tuple:
    """Deterministic precedence among duplicate rows for one identity.

    The parser already resolves duplicate UIDs by SEQUENCE, then
    LAST-MODIFIED. This is the same rule applied defensively at the
    delta layer, with the content fingerprint and the canonical row as
    final tie-breaks, so duplicate records collapse to one transition
    regardless of the order they arrive in.
    """
    sequence = event.get("sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        sequence = -1
    return (
        sequence,
        str(event.get("source_updated_at") or ""),
        event_fingerprint(event),
        json.dumps(event, sort_keys=True, separators=(",", ":"), default=str),
    )


def _collapse(events) -> dict:
    """One row per identity, chosen deterministically from any duplicates."""
    collapsed = {}
    for event in events or []:
        uid = _identity(event)
        if uid not in collapsed or _winner_key(event) > _winner_key(collapsed[uid]):
            collapsed[uid] = event
    return collapsed


def _has_public_venue(event: dict) -> bool:
    return (event.get("location_visibility") == "public"
            and bool(_norm_text(event.get("location"))))


def _score(event: dict):
    value = event.get("score")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _change_categories(before: dict, after: dict) -> list[str]:
    categories = []
    if (before.get("starts_at") != after.get("starts_at")
            or before.get("ends_at") != after.get("ends_at")
            or before.get("all_day") != after.get("all_day")):
        categories.append("time_rescheduled")
    before_venue, after_venue = _has_public_venue(before), _has_public_venue(after)
    if after_venue and not before_venue:
        categories.append("venue_disclosed")
    elif before_venue and not after_venue:
        # The venue stopped being public. Whether the source withheld
        # it or stopped listing it, no location is inferred either way.
        categories.append("venue_withheld")
    elif before_venue and after_venue and (
            _norm_text(before.get("location")) != _norm_text(after.get("location"))):
        categories.append("venue_changed")
    if _norm_text(before.get("title")) != _norm_text(after.get("title")):
        categories.append("title_updated")
    if _norm_text(before.get("description")) != _norm_text(after.get("description")):
        categories.append("description_updated")
    before_score, after_score = _score(before), _score(after)
    if (before_score is not None and after_score is not None
            and abs(before_score - after_score) > SCORE_TOLERANCE):
        categories.append("score_changed")
    return categories


def compute_event_delta(previous_events, current_events, *,
                        cancelled_event_ids=(), out_of_window_event_ids=(),
                        previous_accepted=True) -> dict:
    """Classify what changed between two accepted snapshots.

    ``previous_events`` is None for the first accepted snapshot, which
    is reported on an ``initial`` basis with every current identity
    added. ``cancelled_event_ids`` carries the canonical ids the
    source explicitly cancelled in the current feed; a disappeared
    identity is cancelled only when it is in that set, and removed
    otherwise. A basis that was never accepted (a held-back suspect
    snapshot) is refused outright.

    The result is metadata only: canonical ids, categories, counts,
    and content fingerprints. No titles, descriptions, or locations
    are copied into it, and nothing is inferred about a withheld
    venue or a disappeared event.
    """
    if not previous_accepted:
        raise ValueError(
            "refusing to compare against an unaccepted suspect snapshot")
    current = _collapse(current_events)
    cancelled_ids = {str(value) for value in cancelled_event_ids or ()}
    out_of_window_ids = {str(value) for value in out_of_window_event_ids or ()}
    if previous_events is None:
        previous = {}
        basis = "initial"
    else:
        previous = _collapse(previous_events)
        basis = "previous_accepted_snapshot"

    by_category = {category: [] for category in CATEGORIES}
    transitions = []
    unchanged = 0
    for uid in sorted(set(previous) | set(current),
                      key=lambda value: canonical_id(value)):
        event_id = canonical_id(uid)
        before, after = previous.get(uid), current.get(uid)
        if before is None:
            kind, categories = "added", ["added"]
        elif after is None:
            # Cancellation is the explicit source statement and wins;
            # a disappearance the feed itself places outside the
            # selection window (ended, or rescheduled beyond it) is
            # reported as such, and anything else is a plain removal
            # with no inferred reason.
            if event_id in cancelled_ids:
                kind = "cancelled"
            elif event_id in out_of_window_ids:
                kind = "out_of_window"
            else:
                kind = "removed"
            categories = [kind]
        else:
            categories = _change_categories(before, after)
            kind = "updated" if categories else "unchanged"
            if not categories:
                unchanged += 1
        for category in categories:
            by_category[category].append(event_id)
        transitions.append(dict(
            id=event_id, kind=kind, categories=categories,
            fingerprint_before=event_fingerprint(before) if before else None,
            fingerprint_after=event_fingerprint(after) if after else None,
        ))

    counts = {category: len(by_category[category]) for category in CATEGORIES}
    counts["updated"] = sum(1 for t in transitions if t["kind"] == "updated")
    counts["unchanged"] = unchanged
    counts["previous_events"] = len(previous)
    counts["current_events"] = len(current)
    return dict(
        basis=basis,
        counts=counts,
        categories={category: sorted(ids)
                    for category, ids in by_category.items()},
        transitions=transitions,
    )
