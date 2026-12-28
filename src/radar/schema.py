"""Versioned contracts for public snapshots and refresh health records."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import re
from copy import deepcopy

from .dietary import (
    ALLERGENS,
    ALLERGEN_STATUSES,
    CERTAINTIES,
    DIETARY_VERSION,
    NOTICE as DIETARY_NOTICE,
    PATTERNS,
    PATTERN_STATUSES,
    SCOPES,
)

SCHEMA_VERSION = 2
SNAPSHOT_CLASSIFICATION = "public_source_snapshot"
EVENT_SOURCE = "sbengaged"
STATUS_STATES = {"fresh", "stale", "failed"}
COUNT_STATES = {
    "initial", "empty_suspect", "empty_confirmed", "verified_empty",
    "zero_unverified_suspect", "zero_unverified_confirmed",
    "severe_shrink_suspect", "severe_shrink_confirmed", "shrank", "grew",
    "stable", "not_modified",
}
LOCATION_VISIBILITY = {"public", "not_listed", "withheld_by_source"}
HEX_64 = re.compile(r"^[0-9a-f]{64}$")

# Bounded metadata-only refresh history carried in the status record. One
# entry per attempt, newest last; at the daily refresh cadence the limit
# keeps roughly six months of outcomes, which is the evidence base for
# rolling-window change by weekday and guard false-alarm inspection.
REFRESH_HISTORY_LIMIT = 180
HISTORY_OUTCOMES = {"success", "not_modified", "suspect", "failed"}


def _canonical_hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"),
                   default=str).encode("utf8")).hexdigest()


def accepted_snapshot_id(source_sha256, window_start, window_end, model_sha256):
    """ID naming one accepted snapshot revision.

    Derived from the source hash, the coverage window, and the model
    recipe hash, so the same source scored by the same recipe over the
    same window is the same revision, and any change to those inputs is
    a different revision. Returns None when an input is missing, rather
    than minting an ID from partial evidence.
    """
    if not all(isinstance(v, str) and v for v in
               (source_sha256, window_start, window_end, model_sha256)):
        return None
    return _canonical_hash({
        "schema_version": SCHEMA_VERSION,
        "source_sha256": source_sha256,
        "window_start": window_start,
        "window_end": window_end,
        "model_sha256": model_sha256,
    })


def snapshot_accepted_id(snapshot):
    """The accepted revision ID of a snapshot, stored or derived.

    Snapshots written before revision IDs existed carry every input the
    ID is derived from (diagnostics source hash and window, lineage
    model hash), so their identity migrates deterministically instead
    of being invented.
    """
    if not isinstance(snapshot, dict):
        return None
    stored = snapshot.get("accepted_snapshot_id")
    if isinstance(stored, str) and HEX_64.fullmatch(stored):
        return stored
    diagnostics = snapshot.get("diagnostics") or {}
    lineage = snapshot.get("lineage") or {}
    model = snapshot.get("model") or {}
    return accepted_snapshot_id(
        diagnostics.get("source_sha256"), diagnostics.get("window_start"),
        diagnostics.get("window_end"),
        lineage.get("model_sha256") or model.get("config_sha256"))


def truncate_refresh_history(history):
    """Deterministic retention: keep the newest entries, in order."""
    if not isinstance(history, list):
        return []
    return history[-REFRESH_HISTORY_LIMIT:]


def _validate_history_entry(entry, index, errors):
    label = f"status.refresh_history[{index}]"
    if not isinstance(entry, dict):
        errors.append(f"{label} must be an object")
        return
    for key in ("refresh_attempt_id", "accepted_snapshot_id"):
        value = entry.get(key)
        if value is not None and (not isinstance(value, str)
                                  or not HEX_64.fullmatch(value)):
            errors.append(f"{label}.{key} must be a SHA-256 hex digest or null")
    if not isinstance(entry.get("refresh_attempt_id"), str):
        errors.append(f"{label}.refresh_attempt_id must be a SHA-256 hex digest")
    _date(entry.get("attempted_at"), f"{label}.attempted_at", errors)
    if entry.get("outcome") not in HISTORY_OUTCOMES:
        errors.append(f"{label}.outcome is not recognized")
    if entry.get("state") not in STATUS_STATES:
        errors.append(f"{label}.state is not recognized")
    if entry.get("count_change") is not None and \
            entry.get("count_change") not in COUNT_STATES:
        errors.append(f"{label}.count_change is not recognized")
    for key in ("selected_events", "previous_selected_events"):
        _nonnegative_int(entry.get(key), f"{label}.{key}", errors, nullable=True)
    source = entry.get("source_sha256")
    if source is not None and (not isinstance(source, str)
                               or not HEX_64.fullmatch(source)):
        errors.append(f"{label}.source_sha256 must be a SHA-256 hex digest or null")
    reasons = entry.get("rejection_reasons")
    if not isinstance(reasons, list) or \
            any(not isinstance(r, str) for r in reasons):
        errors.append(f"{label}.rejection_reasons must be an array of strings")
    # An accepted attempt observed a count by construction; a suspect hold
    # observed one too. Only failures may leave the count unobserved.
    if entry.get("outcome") in ("success", "not_modified", "suspect") and \
            entry.get("selected_events") is None:
        errors.append(f"{label}.selected_events must be observed for "
                      f"a {entry.get('outcome')} outcome")


def _date(value, label, errors, *, nullable=False):
    if value is None and nullable:
        return None
    if not isinstance(value, str):
        errors.append(f"{label} must be an ISO timestamp" if not nullable else
                      f"{label} must be an ISO timestamp or null")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        errors.append(f"{label} must be an ISO timestamp")
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        errors.append(f"{label} must include a timezone")
        return None
    return parsed


def _v2_record(value, label, errors):
    if not isinstance(value, dict):
        errors.append(f"{label} must be an object")
    elif value.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"{label}.schema_version must be {SCHEMA_VERSION}")


def _nonnegative_int(value, label, errors, *, nullable=False):
    if nullable and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        errors.append(f"{label} must be a non-negative integer" if not nullable else
                      f"{label} must be a non-negative integer or null")


def _dietary_evidence(event, label, errors):
    """Validate dietary and allergen evidence against its source text.

    The contract is the safety property in data form: every pattern
    and allergen is either an entry with a recognized status or named
    in the unknown list, never both and never neither, and every span
    quotes the title or description exactly at its recorded offsets.
    A status outside the enumerated set, including any wording that
    calls a listing safe, is rejected.
    """
    value = event.get("dietary_evidence")
    dlabel = f"{label}.dietary_evidence"
    if not isinstance(value, dict):
        errors.append(f"{dlabel} must be an object")
        return
    if value.get("version") != DIETARY_VERSION:
        errors.append(f"{dlabel}.version must be {DIETARY_VERSION}")
    if value.get("notice") != DIETARY_NOTICE:
        errors.append(f"{dlabel}.notice must carry the uncertainty notice")
    for section, names, statuses in (
            ("patterns", PATTERNS, PATTERN_STATUSES),
            ("allergens", ALLERGENS, ALLERGEN_STATUSES)):
        entries = value.get(section)
        unknown = value.get(f"unknown_{section}")
        if not isinstance(entries, dict):
            errors.append(f"{dlabel}.{section} must be an object")
            continue
        if not isinstance(unknown, list) or any(
                not isinstance(item, str) for item in unknown):
            errors.append(f"{dlabel}.unknown_{section} must be an array "
                          "of strings")
            unknown = []
        if set(entries) & set(unknown):
            errors.append(f"{dlabel}.{section} and unknown_{section} "
                          "must not overlap")
        if set(entries) | set(unknown) != set(names):
            errors.append(f"{dlabel}.{section} plus unknown_{section} "
                          "must name every recognized entry exactly once")
        for name, entry in entries.items():
            elabel = f"{dlabel}.{section}.{name}"
            if name not in names:
                errors.append(f"{elabel} is not recognized")
                continue
            if not isinstance(entry, dict):
                errors.append(f"{elabel} must be an object")
                continue
            if entry.get("status") not in statuses:
                errors.append(f"{elabel}.status is not recognized")
            if entry.get("certainty") not in CERTAINTIES:
                errors.append(f"{elabel}.certainty is not recognized")
            if entry.get("scope") not in SCOPES:
                errors.append(f"{elabel}.scope is not recognized")
            spans = entry.get("spans")
            if not isinstance(spans, list) or not spans:
                errors.append(f"{elabel}.spans must be a non-empty array")
                continue
            for index, span in enumerate(spans):
                slabel = f"{elabel}.spans[{index}]"
                if not isinstance(span, dict):
                    errors.append(f"{slabel} must be an object")
                    continue
                field = span.get("field")
                if field not in ("title", "description"):
                    errors.append(f"{slabel}.field is not recognized")
                    continue
                source = event.get(field)
                start, end = span.get("start"), span.get("end")
                if (isinstance(start, bool) or not isinstance(start, int)
                        or isinstance(end, bool)
                        or not isinstance(end, int)
                        or not isinstance(source, str)
                        or not 0 <= start < end <= len(source)):
                    errors.append(f"{slabel} offsets do not fit the "
                                  f"{field} text")
                    continue
                if source[start:end] != span.get("text"):
                    errors.append(f"{slabel}.text does not quote the "
                                  f"{field} at its recorded offsets")
                if not isinstance(span.get("signal"), str) \
                        or not span["signal"]:
                    errors.append(f"{slabel}.signal must be a string")


def _event(event, index, errors):
    label = f"events[{index}]"
    _v2_record(event, label, errors)
    if not isinstance(event, dict):
        return
    for key in ("id", "uid", "title", "description", "club", "location", "url", "source"):
        if not isinstance(event.get(key), str):
            errors.append(f"{label}.{key} must be a string")
    uid, event_id = event.get("uid"), event.get("id")
    if isinstance(uid, str) and uid and isinstance(event_id, str):
        if event_id != hashlib.sha256(uid.encode("utf8")).hexdigest()[:20]:
            errors.append(f"{label}.id is not the canonical UID identifier")
    elif not uid:
        errors.append(f"{label}.uid must not be empty")
    if event.get("source") != EVENT_SOURCE or str(event.get("id", "")).startswith("seed-"):
        errors.append(f"{label} has a non-public or demonstration source")
    if event.get("location_visibility") not in LOCATION_VISIBILITY:
        errors.append(f"{label}.location_visibility is not recognized")
    for key in ("all_day", "floating_time_assumed", "duration_unknown", "food_verified"):
        if not isinstance(event.get(key), bool):
            errors.append(f"{label}.{key} must be boolean")
    if "ambiguous_local_time" in event and not isinstance(
            event["ambiguous_local_time"], bool):
        errors.append(f"{label}.ambiguous_local_time must be boolean")
    if event.get("food_verified") is True:
        errors.append(f"{label}.food_verified cannot be asserted by a classifier")
    for key in ("food_probability", "offer_likelihood"):
        number = event.get(key)
        if number is not None and (isinstance(number, bool) or not isinstance(number, (int, float))
                                   or not math.isfinite(number)):
            errors.append(f"{label}.{key} must be finite or null")
        elif number is not None and not 0 <= number <= 1:
            errors.append(f"{label}.{key} must be between 0 and 1")
    # The ranking score is offer likelihood times a food-quality
    # weight of up to 1.5 (radar.features.quality_score), so it is not
    # a probability and legitimately exceeds 1 for exactly the
    # strongest listings: a catered pizza buffet scores about 1.41.
    # Capping it at 1 here rejected those snapshots outright and left
    # the refresh publishing the stale snapshot until the event left
    # the window.
    score = event.get("score")
    if score is not None and (isinstance(score, bool)
                              or not isinstance(score, (int, float))
                              or not math.isfinite(score)):
        errors.append(f"{label}.score must be finite or null")
    elif score is not None and not 0 <= score <= 1.5:
        errors.append(f"{label}.score must be between 0 and 1.5")
    for key in ("food_keywords", "evidence_categories", "access_caveats"):
        if key in event and (not isinstance(event[key], list) or
                             any(not isinstance(item, str) for item in event[key])):
            errors.append(f"{label}.{key} must be an array of strings")
    if "eligibility" in event and event["eligibility"] not in {"general", "restricted", "unspecified"}:
        errors.append(f"{label}.eligibility is not recognized")
    if "evidence_status" in event and event["evidence_status"] not in {
            "scored", "uncertain", "insufficient_evidence", "unscored"}:
        errors.append(f"{label}.evidence_status is not recognized")
    if "dietary_evidence" in event:
        _dietary_evidence(event, label, errors)
    starts = _date(event.get("starts_at"), f"{label}.starts_at", errors)
    ends = _date(event.get("ends_at"), f"{label}.ends_at", errors, nullable=True)
    if starts is not None and ends is not None and ends < starts:
        errors.append(f"{label}.ends_at precedes starts_at")
    _date(event.get("source_updated_at"), f"{label}.source_updated_at", errors,
          nullable=True)


def validate_snapshot(snapshot):
    """Validate current snapshots and structurally migrate complete v1 records."""
    if isinstance(snapshot, dict) and snapshot.get("schema_version") == 1:
        legacy = deepcopy(snapshot)
        legacy["schema_version"] = SCHEMA_VERSION
        for key in ("diagnostics", "model", "lineage"):
            if isinstance(legacy.get(key), dict):
                legacy[key]["schema_version"] = SCHEMA_VERSION
        for event in legacy.get("events", []) if isinstance(legacy.get("events"), list) else []:
            if isinstance(event, dict):
                event["schema_version"] = SCHEMA_VERSION
        return _validate_snapshot_v2(legacy)
    return _validate_snapshot_v2(snapshot)


def _validate_snapshot_v2(snapshot):
    """Return contract errors for a v2 snapshot."""
    errors = []
    if not isinstance(snapshot, dict):
        return ["snapshot must be an object"]
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        return [f"snapshot.schema_version must be {SCHEMA_VERSION}"]
    if snapshot.get("classification") != SNAPSHOT_CLASSIFICATION:
        errors.append("snapshot.classification is not public_source_snapshot")
    _date(snapshot.get("fetched_at"), "snapshot.fetched_at", errors)
    source = snapshot.get("source")
    if not isinstance(source, dict):
        errors.append("snapshot.source must be an object")
    elif source.get("url") != "https://sbengaged.stonybrook.edu/ical/stonybrook/ical_stonybrook.ics":
        errors.append("snapshot.source.url is not the approved calendar")
    diagnostics = snapshot.get("diagnostics")
    _v2_record(diagnostics, "diagnostics", errors)
    if isinstance(diagnostics, dict):
        for key in ("source_components", "unique_uids", "cancelled", "invalid_records",
                    "invalid_uid_records", "no_uid_records", "unorderable_records",
                    "unsupported_recurrence", "unknown_duration_events", "out_of_window",
                    "selected_events"):
            _nonnegative_int(diagnostics.get(key), f"diagnostics.{key}", errors)
        for key in ("source_sha256",):
            if not isinstance(diagnostics.get(key), str) or not HEX_64.fullmatch(diagnostics[key]):
                errors.append(f"diagnostics.{key} must be a SHA-256 hex digest")
        start = _date(diagnostics.get("window_start"), "diagnostics.window_start", errors)
        end = _date(diagnostics.get("window_end"), "diagnostics.window_end", errors)
        if start is not None and end is not None and end <= start:
            errors.append("diagnostics.window_end must follow window_start")
        if diagnostics.get("count_change") not in COUNT_STATES:
            errors.append("diagnostics.count_change is not recognized")
        _nonnegative_int(diagnostics.get("previous_selected_events"),
                         "diagnostics.previous_selected_events", errors, nullable=True)
        if "revision_tie_conflicts" in diagnostics:
            _nonnegative_int(diagnostics.get("revision_tie_conflicts"),
                             "diagnostics.revision_tie_conflicts", errors)
    model = snapshot.get("model")
    _v2_record(model, "model", errors)
    if isinstance(model, dict):
        config_hash = model.get("config_sha256")
        if config_hash is not None and (not isinstance(config_hash, str) or not HEX_64.fullmatch(config_hash)):
            errors.append("model.config_sha256 must be a SHA-256 hex digest or null")
        for key in ("training_rows", "labeled_rows", "seed"):
            if key in model:
                _nonnegative_int(model[key], f"model.{key}", errors)
        provenance = model.get("provenance")
        if provenance is not None:
            if not isinstance(provenance, dict):
                errors.append("model.provenance must be an object")
            else:
                provenance_id = provenance.get("provenance_id")
                if provenance_id is not None and (not isinstance(provenance_id, str)
                                                  or not HEX_64.fullmatch(provenance_id)):
                    errors.append("model.provenance.provenance_id must be a SHA-256 hex digest or null")
                for key in ("config_sha256", "labeled_sha256", "ranking_sha256",
                            "model_artifact_sha256"):
                    value = provenance.get(key)
                    if value is not None and (not isinstance(value, str)
                                              or not HEX_64.fullmatch(value)):
                        errors.append(f"model.provenance.{key} must be a SHA-256 hex digest or null")
                if (provenance.get("config_sha256") is not None and config_hash is not None
                        and provenance["config_sha256"] != config_hash):
                    errors.append("model.provenance.config_sha256 must match model.config_sha256")
    lineage = snapshot.get("lineage")
    _v2_record(lineage, "lineage", errors)
    if isinstance(lineage, dict):
        for key in ("source_sha256", "model_sha256"):
            value = lineage.get(key)
            if not isinstance(value, str) or not HEX_64.fullmatch(value):
                errors.append(f"lineage.{key} must be a SHA-256 hex digest")
        if isinstance(diagnostics, dict) and lineage.get("source_sha256") != diagnostics.get("source_sha256"):
            errors.append("lineage.source_sha256 must match diagnostics.source_sha256")
        if isinstance(model, dict) and model.get("config_sha256") is not None and lineage.get("model_sha256") != model.get("config_sha256"):
            errors.append("lineage.model_sha256 must match model.config_sha256")
    stored_id = snapshot.get("accepted_snapshot_id")
    if stored_id is not None:
        if not isinstance(stored_id, str) or not HEX_64.fullmatch(stored_id):
            errors.append("snapshot.accepted_snapshot_id must be a SHA-256 hex digest")
        elif isinstance(diagnostics, dict) and isinstance(lineage, dict):
            derived = accepted_snapshot_id(
                diagnostics.get("source_sha256"), diagnostics.get("window_start"),
                diagnostics.get("window_end"), lineage.get("model_sha256"))
            if derived is not None and stored_id != derived:
                errors.append("snapshot.accepted_snapshot_id does not match the "
                              "source, window, and model recipe it names")
    attempt_id = snapshot.get("refresh_attempt_id")
    if attempt_id is not None and (not isinstance(attempt_id, str)
                                   or not HEX_64.fullmatch(attempt_id)):
        errors.append("snapshot.refresh_attempt_id must be a SHA-256 hex digest")
    events = snapshot.get("events")
    if not isinstance(events, list):
        errors.append("snapshot.events must be an array")
    else:
        ids = set()
        for index, event in enumerate(events):
            _event(event, index, errors)
            if isinstance(event, dict) and isinstance(event.get("id"), str):
                if event["id"] in ids:
                    errors.append(f"events[{index}] has a duplicate canonical ID")
                ids.add(event["id"])
        if isinstance(diagnostics, dict) and diagnostics.get("selected_events") != len(events):
            errors.append("diagnostics.selected_events must equal the event-array length")
    return errors


def validate_status(status, *, previous_last_success=None):
    """Validate current health records and complete pre-v2 refresh records."""
    if isinstance(status, dict) and status.get("schema_version") != SCHEMA_VERSION:
        legacy = deepcopy(status)
        if legacy.get("schema_version") not in (None, 1):
            return [f"status.schema_version must be {SCHEMA_VERSION}"]
        legacy["schema_version"] = SCHEMA_VERSION
        if isinstance(legacy.get("lineage"), dict):
            legacy["lineage"]["schema_version"] = SCHEMA_VERSION
        status = legacy
    return _validate_status_v2(status, previous_last_success=previous_last_success)


def _validate_status_v2(status, *, previous_last_success=None):
    """Return contract errors for a refresh health record."""
    errors = []
    _v2_record(status, "status", errors)
    if not isinstance(status, dict):
        return errors
    attempt = _date(status.get("last_attempt_at"), "status.last_attempt_at", errors)
    success_at = _date(status.get("last_successful_fetch_at"),
                       "status.last_successful_fetch_at", errors, nullable=True)
    if status.get("state") not in STATUS_STATES:
        errors.append("status.state is not recognized")
    if not isinstance(status.get("success"), bool):
        errors.append("status.success must be boolean")
    elif status.get("success") != (status.get("state") == "fresh"):
        errors.append("status.success must match the fresh state")
    for key in ("not_modified", "conditional_request"):
        if not isinstance(status.get(key), bool):
            errors.append(f"status.{key} must be boolean")
    if status.get("error") is not None and not isinstance(status.get("error"), str):
        errors.append("status.error must be a string or null")
    if status.get("count_change") is not None and status.get("count_change") not in COUNT_STATES:
        errors.append("status.count_change is not recognized")
    for key in ("selected_events", "previous_selected_events", "attempts"):
        _nonnegative_int(status.get(key), f"status.{key}", errors, nullable=True)
    if status.get("pending_count_change") is not None:
        pending = status["pending_count_change"]
        if not isinstance(pending, dict) or pending.get("state") not in {
                "empty_suspect", "severe_shrink_suspect", "zero_unverified_suspect"}:
            errors.append("status.pending_count_change is not a recognized suspect state")
    if attempt is not None and success_at is not None and success_at > attempt:
        errors.append("status last-good time must not follow the refresh attempt")
    if previous_last_success is not None and success_at is not None:
        previous = _date(previous_last_success, "previous last-good time", errors)
        if previous is not None and success_at < previous:
            errors.append("status last-good time must be monotonic")
    if status.get("lineage") is not None:
        _v2_record(status["lineage"], "status.lineage", errors)
        if isinstance(status["lineage"], dict):
            lineage_hash = status["lineage"].get("model_sha256")
            if status.get("model_sha256") is not None and lineage_hash != status.get("model_sha256"):
                errors.append("status.model_sha256 must match status.lineage.model_sha256")
    # Revision identity and the three distinct counts. Absent fields are
    # the pre-P5 legacy record and migrate on the next refresh; present
    # fields must be well formed.
    for key in ("refresh_attempt_id", "accepted_snapshot_id"):
        value = status.get(key)
        if value is not None and (not isinstance(value, str)
                                  or not HEX_64.fullmatch(value)):
            errors.append(f"status.{key} must be a SHA-256 hex digest or null")
    for key in ("selected_at_last_success", "selected_in_last_attempt"):
        if key in status:
            _nonnegative_int(status.get(key), f"status.{key}", errors, nullable=True)
    if "refresh_history" in status:
        history = status.get("refresh_history")
        if not isinstance(history, list):
            errors.append("status.refresh_history must be an array")
        else:
            if len(history) > REFRESH_HISTORY_LIMIT:
                errors.append("status.refresh_history exceeds the retention "
                              f"limit of {REFRESH_HISTORY_LIMIT} entries")
            for index, entry in enumerate(history):
                _validate_history_entry(entry, index, errors)
    if "publication" in status and status.get("publication") is not None:
        publication = status["publication"]
        if not isinstance(publication, dict):
            errors.append("status.publication must be an object or null")
        else:
            for key in ("refresh_attempt_id", "accepted_snapshot_id",
                        "snapshot_sha256"):
                value = publication.get(key)
                if value is not None and (not isinstance(value, str)
                                          or not HEX_64.fullmatch(value)):
                    errors.append(f"status.publication.{key} must be a SHA-256 "
                                  "hex digest or null")
            if publication.get("refresh_attempt_id") != status.get("refresh_attempt_id"):
                errors.append("status.publication.refresh_attempt_id must match "
                              "status.refresh_attempt_id")
            if publication.get("accepted_snapshot_id") != status.get("accepted_snapshot_id"):
                errors.append("status.publication.accepted_snapshot_id must match "
                              "status.accepted_snapshot_id")
    return errors
