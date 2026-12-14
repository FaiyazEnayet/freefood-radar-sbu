"""P7: event-identity and change-impact analysis from the same public feed.

Identity is the canonical UID, so edits keep a stable id and are
classified by what changed (reschedule, venue disclosed or withheld,
title or description update, score change) instead of looking like a
removal plus an addition. Explicit cancellation is distinguished from
plain disappearance, duplicate UID records collapse to one
deterministic transition, and no delta is ever measured from an
unaccepted suspect snapshot or produced by a failed fetch. No network
needed.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from radar.deltas import canonical_id, compute_event_delta, event_fingerprint
from radar.live import refresh
from radar.scrapers.sbengaged import parse_calendar

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / 'fixtures'
NOW = datetime(2026, 10, 17, 12, tzinfo=timezone.utc)
SCORER = lambda rows, root: {'test_model': True}
URL = 'https://sbengaged.stonybrook.edu/rsvp?id=1'


def event(uid='one', **overrides):
    row = dict(
        id=canonical_id(uid), uid=uid, sequence=1, title='Free pizza',
        description='Food provided', club='Club', location='SAC 302',
        location_visibility='public',
        starts_at='2026-10-18T16:00:00+00:00',
        ends_at='2026-10-18T18:00:00+00:00', all_day=False, url=URL,
        source_updated_at='2026-10-16T00:00:00+00:00', score=0.5,
    )
    row.update(overrides)
    return row


def calendar(*events):
    return ('BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//tests//EN\r\n'
            + ''.join(events) + 'END:VCALENDAR\r\n').encode()


def vevent(uid='one', extra='', summary='Free pizza',
           start='20261018T160000Z', end='20261018T180000Z',
           location='SAC 302'):
    return (f'BEGIN:VEVENT\r\nUID:{uid}\r\nDTSTART:{start}\r\nDTEND:{end}\r\n'
            f'SUMMARY:{summary}\r\nDESCRIPTION:Food provided\r\n'
            f'LOCATION:{location}\r\nURL:{URL}\r\n{extra}END:VEVENT\r\n')


def transition(delta, uid):
    matches = [t for t in delta['transitions'] if t['id'] == canonical_id(uid)]
    assert len(matches) == 1, f'expected one transition for {uid}, got {matches}'
    return matches[0]


def test_stage3_freefood_radar_7_p7_stable_id_survives_edits():
    before = [event()]
    after = [event(title='Free pizza and wings',
                   starts_at='2026-10-18T17:00:00+00:00',
                   ends_at='2026-10-18T19:00:00+00:00', sequence=2)]
    assert before[0]['id'] == after[0]['id'] == canonical_id('one')
    delta = compute_event_delta(before, after)
    assert delta['counts']['added'] == 0
    assert delta['counts']['removed'] == 0
    assert delta['counts']['updated'] == 1
    found = transition(delta, 'one')
    assert found['kind'] == 'updated'
    assert found['categories'] == ['time_rescheduled', 'title_updated']
    assert found['fingerprint_before'] != found['fingerprint_after']


def test_stage3_freefood_radar_7_p7_all_change_categories():
    before = [
        event('gone'), event('cancelled-one'), event('moved'),
        event('disclosed', location='', location_visibility='withheld_by_source'),
        event('withheld'), event('venue-moved'), event('retitled'),
        event('redescribed'), event('rescored'), event('same'),
    ]
    after = [
        event('new-one'),
        event('moved', starts_at='2026-10-19T16:00:00+00:00',
              ends_at='2026-10-19T18:00:00+00:00'),
        event('disclosed', location='SAC 303', location_visibility='public'),
        event('withheld', location='', location_visibility='withheld_by_source'),
        event('venue-moved', location='SAC 304'),
        event('retitled', title='Free bagels'),
        event('redescribed', description='Bagels and coffee'),
        event('rescored', score=0.9),
        event('same'),
    ]
    delta = compute_event_delta(
        before, after,
        cancelled_event_ids=[canonical_id('cancelled-one')])
    counts = delta['counts']
    assert counts['added'] == 1
    assert counts['removed'] == 1
    assert counts['cancelled'] == 1
    assert counts['time_rescheduled'] == 1
    assert counts['venue_disclosed'] == 1
    assert counts['venue_withheld'] == 1
    assert counts['venue_changed'] == 1
    assert counts['title_updated'] == 1
    assert counts['description_updated'] == 1
    assert counts['score_changed'] == 1
    assert counts['unchanged'] == 1
    assert counts['previous_events'] == 10
    assert counts['current_events'] == 9
    assert delta['categories']['cancelled'] == [canonical_id('cancelled-one')]
    assert delta['categories']['removed'] == [canonical_id('gone')]
    # A withheld venue is reported as withheld only; no location is
    # inferred or copied into the metadata-only delta.
    assert 'SAC 302' not in json.dumps(delta)
    assert 'Free pizza' not in json.dumps(delta)


def test_stage3_freefood_radar_7_p7_cancellation_needs_explicit_source_record():
    before = [event('one'), event('two')]
    # Without a source cancellation record, disappearance is removal,
    # never an inferred cancellation.
    delta = compute_event_delta(before, [event('one')])
    assert transition(delta, 'two')['kind'] == 'removed'
    delta = compute_event_delta(
        before, [event('one')],
        cancelled_event_ids=[canonical_id('two'), canonical_id('two')])
    assert transition(delta, 'two')['kind'] == 'cancelled'
    # A disappearance the feed places outside the window is reported
    # as out_of_window, and cancellation still wins over it.
    delta = compute_event_delta(
        before, [event('one')],
        out_of_window_event_ids=[canonical_id('two')])
    assert transition(delta, 'two')['kind'] == 'out_of_window'
    delta = compute_event_delta(
        before, [event('one')],
        cancelled_event_ids=[canonical_id('two')],
        out_of_window_event_ids=[canonical_id('two')])
    assert transition(delta, 'two')['kind'] == 'cancelled'


def test_stage3_freefood_radar_7_p7_duplicate_uid_conflict_one_deterministic_transition():
    before = [event(sequence=1)]
    older = event(title='Free pizza', sequence=1)
    newer = event(title='Free pizza and wings', sequence=2,
                  source_updated_at='2026-10-16T01:00:00+00:00')
    forward = compute_event_delta(before, [older, newer])
    backward = compute_event_delta(before, [newer, older])
    assert forward == backward
    found = transition(forward, 'one')
    assert found['categories'] == ['title_updated']
    assert forward['counts']['current_events'] == 1


def test_stage3_freefood_radar_7_p7_parser_duplicate_sequence_conflict_is_single():
    active = vevent(extra='SEQUENCE:1\r\nLAST-MODIFIED:20261016T000000Z\r\n')
    cancelled = vevent(extra='SEQUENCE:2\r\nLAST-MODIFIED:20261015T000000Z\r\n'
                             'STATUS:CANCELLED\r\n')
    for feed in (calendar(active, cancelled), calendar(cancelled, active)):
        rows, stats = parse_calendar(feed, NOW)
        assert rows == []
        assert stats['cancelled'] == 1
        assert stats['cancelled_event_ids'] == [canonical_id('one')]
    rows, stats = parse_calendar(calendar(active), NOW)
    assert rows[0]['sequence'] == 1
    assert stats['cancelled_event_ids'] == []


def test_stage3_freefood_radar_7_p7_no_comparison_against_unaccepted_suspect():
    with pytest.raises(ValueError, match='unaccepted suspect'):
        compute_event_delta([event()], [event()], previous_accepted=False)


def test_stage3_freefood_radar_7_p7_initial_basis_and_fingerprint_stability():
    delta = compute_event_delta(None, [event('one'), event('two')])
    assert delta['basis'] == 'initial'
    assert delta['counts']['added'] == 2
    assert delta['counts']['previous_events'] == 0
    # A rescore alone does not rewrite the content fingerprint.
    assert event_fingerprint(event(score=0.1)) == event_fingerprint(event(score=0.9))
    delta = compute_event_delta([event(score=0.1)], [event(score=0.9)])
    assert transition(delta, 'one')['categories'] == ['score_changed']
    delta = compute_event_delta([event()], [event()])
    assert delta['counts']['unchanged'] == 1
    assert delta['counts']['updated'] == 0


def snapshot_of(tmp_path):
    return json.loads((tmp_path / 'data/sbengaged-events.json').read_text())


def test_stage3_freefood_radar_7_p7_cancelled_event_not_reanimated_by_failed_fetch(tmp_path):
    active = calendar(vevent('one'), vevent('two', summary='Free bagels'))
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (active, {}), scorer=SCORER)
    first = snapshot_of(tmp_path)
    assert first['diagnostics']['event_delta']['basis'] == 'initial'
    assert first['diagnostics']['event_delta']['counts']['added'] == 2

    cancelled = calendar(
        vevent('one', extra='SEQUENCE:2\r\nSTATUS:CANCELLED\r\n'),
        vevent('two', summary='Free bagels'))
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (cancelled, {}), scorer=SCORER)
    second = snapshot_of(tmp_path)
    assert [row['uid'] for row in second['events']] == ['two']
    delta = second['diagnostics']['event_delta']
    assert delta['basis'] == 'previous_accepted_snapshot'
    assert delta['categories']['cancelled'] == [canonical_id('one')]
    assert delta['counts']['removed'] == 0

    def failing_fetch():
        raise RuntimeError('source unavailable')

    assert refresh(tmp_path, now=NOW, fetcher=failing_fetch, scorer=SCORER) is False
    # The failed fetch leaves the accepted snapshot, and its delta,
    # exactly as they were: the cancelled event stays gone.
    assert snapshot_of(tmp_path) == second


def test_stage3_freefood_radar_7_p7_suspect_snapshot_is_never_the_delta_basis(tmp_path):
    full = (FIXTURES / 'sbengaged_full.ics').read_bytes()
    shrunk = (FIXTURES / 'sbengaged_shrunk.ics').read_bytes()
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (full, {}), scorer=SCORER)
    good = snapshot_of(tmp_path)
    assert len(good['events']) == 30

    # The severe shrink is held as a suspect: no new snapshot, no delta.
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (shrunk, {}),
                   scorer=SCORER) is False
    assert snapshot_of(tmp_path) == good

    # A repeat observation confirms it. The delta is measured from the
    # last good snapshot (30 events), not from the held suspect (5),
    # so the 25 disappeared identities are reported, not hidden.
    assert refresh(tmp_path, now=NOW, fetcher=lambda: (shrunk, {}),
                   scorer=SCORER) is True
    delta = snapshot_of(tmp_path)['diagnostics']['event_delta']
    assert delta['counts']['previous_events'] == 30
    assert delta['counts']['current_events'] == 5
    counts = delta['counts']
    assert counts['removed'] + counts['cancelled'] + counts['out_of_window'] == 25


def test_stage3_freefood_radar_7_p7_real_snapshot_self_delta_is_zero():
    snapshot = json.loads((ROOT / 'data/sbengaged-events.json').read_text())
    events = snapshot['events']
    assert events, 'committed real snapshot has no events to measure'
    delta = compute_event_delta(events, events)
    assert delta['counts']['unchanged'] == len(events)
    assert delta['counts']['added'] == 0
    assert delta['counts']['removed'] == 0
    assert delta['counts']['cancelled'] == 0
    assert delta['counts']['updated'] == 0
