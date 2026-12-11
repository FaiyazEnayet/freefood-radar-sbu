"""Stage 3 P6: conservative evidence-span extraction.

The evidence layer reports categories but never points at the exact
source text behind each call. These fixtures are hand-written event
texts, not published events. Every span must quote the source exactly:
the span text is the literal slice of the title or description at the
recorded character offsets, never a paraphrase. A negated or paid
statement is never a confirmed free-food event, however confident the
classifier is, and ambiguous text abstains instead of guessing.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from radar import digest as digest_mod
from radar import features
from radar import live as live_mod
from radar.models import Event


class StubModel:
    """Classifier stand-in with a fixed free-food probability."""

    def __init__(self, prob):
        self.prob = prob

    def predict_proba(self, texts):
        p = np.full(len(texts), self.prob)
        return np.column_stack([1 - p, p])


# --- The twenty explicit fixtures ---------------------------------------
# (title, description, labels that must appear, labels that must not
# appear, whether the event ranks as a confirmed free-food event)
# Groups: 4 affirmative, 4 paid, 4 negated, 4 limited, 4 ambiguous.

FIXTURES = [
    # Affirmative: a literal complimentary offer in the source text.
    ("Free pizza night",
     "Free pizza and wings for all, come hungry.",
     {"offer"}, set(), True),
    ("Lunch provided",
     "Lunch provided for all attendees.",
     {"offer"}, set(), True),
    ("Complimentary refreshments",
     "Complimentary coffee and donuts on us.",
     {"offer"}, set(), True),
    ("Free boba social",
     "Free boba for the first 50 students.",
     {"offer", "restriction"}, set(), True),
    # Paid: food is sold, so there is no complimentary offer.
    ("Pizza sale",
     "Pizza slices sold for $3 each.",
     {"payment"}, {"offer"}, False),
    ("Free to attend",
     "Entry is free to attend. Food sold at the door, cash only.",
     {"payment"}, {"offer"}, False),
    ("Bake sale",
     "Cookies and brownies for sale, $2 each.",
     {"payment"}, {"offer"}, False),
    ("Dinner tickets",
     "Dinner tickets $10, available for purchase at the door.",
     {"payment"}, {"offer"}, False),
    # Negated: the text says the food is not provided.
    ("Budget meeting",
     "No food served at this meeting.",
     {"negation"}, {"offer"}, False),
    ("Study session",
     "No pizza this week, bring your own snacks.",
     {"negation"}, {"offer"}, False),
    ("Club social",
     "There will be no free pizza at this event.",
     {"negation"}, {"offer"}, False),
    ("Workshop",
     "Food will not be provided; please eat beforehand.",
     {"negation"}, {"offer"}, False),
    # Limited: a real offer with a stated restriction on who or how much.
    ("Members only pizza night",
     "Free pizza for club members only.",
     {"offer", "restriction"}, set(), True),
    ("RSVP pizza night",
     "Free pizza, RSVP required to attend.",
     {"offer", "restriction"}, set(), True),
    ("First come pizza",
     "Free pizza while supplies last.",
     {"offer", "restriction"}, set(), True),
    ("Free pizza",
     "Free pizza for the first 30 students, while supplies last.",
     {"offer", "restriction"}, set(), True),
    # Ambiguous: a mention or a hedge, never a confirmed offer.
    ("Food for thought",
     "A seminar on food for thought and campus dining.",
     {"uncertainty"}, {"offer"}, False),
    ("Pizza, maybe?",
     "We might have pizza, possibly free, details TBD.",
     {"uncertainty"}, {"offer"}, False),
    ("Free food?",
     "Free food? We are still confirming with catering.",
     {"uncertainty"}, {"offer"}, False),
    ("", "", set(), {"offer", "negation", "payment", "restriction",
                     "uncertainty"}, False),
]


def _round_trip_ok(title, description, span):
    """A span must quote its source field exactly, in UTF-8 too."""
    source = title if span.field == "title" else description
    assert 0 <= span.start < span.end <= len(source)
    assert source[span.start:span.end] == span.text
    decoded = source.encode("utf8").decode("utf8")
    assert decoded[span.start:span.end] == span.text


@pytest.mark.parametrize(
    "title,description,present,absent,should_rank", FIXTURES,
    ids=[f"fixture-{i + 1:02d}" for i in range(len(FIXTURES))])
def test_stage3_freefood_radar_6_fixture(
        title, description, present, absent, should_rank):
    spans = features.extract_evidence_spans(title, description)
    labels = {s.label for s in spans}
    assert present <= labels
    assert not (absent & labels)
    for span in spans:
        _round_trip_ok(title, description, span)
    # Spans never overlap inside one source field.
    for field in ("title", "description"):
        ordered = sorted((s for s in spans if s.field == field),
                         key=lambda s: (s.start, s.end))
        for first, second in zip(ordered, ordered[1:]):
            assert first.end <= second.start
    # Even a maximally confident classifier cannot turn a negated, paid,
    # ambiguous, or empty statement into a confirmed free-food event.
    event = Event(title=title, description=description)
    scored = digest_mod.score_events([event], StubModel(0.99))
    assert isinstance(scored[0].evidence_spans, list)
    for span_dict in scored[0].evidence_spans:
        assert set(span_dict) == {"label", "category", "text",
                                  "start", "end", "field"}
        assert span_dict["label"] in features.SPAN_LABELS
    ranked = digest_mod.rank(scored)
    assert (len(ranked) == 1) == should_rank


def test_stage3_freefood_radar_6_free_to_attend_food_sold_has_no_offer_span():
    spans = features.extract_evidence_spans(
        "Free to attend", "Food sold at the door, cash only.")
    assert {s.label for s in spans} == {"payment"}
    assert not any(s.label == "offer" for s in spans)


def test_stage3_freefood_radar_6_no_free_pizza_is_negation_not_offer():
    spans = features.extract_evidence_spans(
        "Club social", "There will be no free pizza at this event.")
    assert {s.label for s in spans} == {"negation"}
    assert spans[0].text == "no free pizza"
    assert spans[0].category == features.NEGATED_OFFER


def test_stage3_freefood_radar_6_overlapping_keywords_deduplicate():
    spans = features.extract_evidence_spans(
        "Lunch", "Free food will be provided for all.")
    offers = [s for s in spans if s.label == "offer"]
    assert len(offers) == 1
    assert offers[0].text == "Free food"


def test_stage3_freefood_radar_6_repeated_keyword_keeps_distinct_occurrences():
    spans = features.extract_evidence_spans(
        "Pizza night", "Free pizza! Free pizza for all!")
    offers = [s for s in spans if s.label == "offer"]
    assert len(offers) == 2
    assert offers[0].text == "Free pizza"
    assert offers[1].text == "Free pizza"
    assert offers[0].start != offers[1].start
    assert offers[0].end <= offers[1].start


def test_stage3_freefood_radar_6_empty_source_yields_no_affirmative_evidence():
    assert features.extract_evidence_spans("", "") == ()
    assessment = features.analyze_evidence("")
    assert "explicit_complimentary_offer" not in assessment.categories
    assert assessment.status == "insufficient_evidence"


def test_stage3_freefood_radar_6_offsets_round_trip_non_ascii_source():
    title = "Free pizza"
    description = "Free pizza y café ☕ for everyone!"
    spans = features.extract_evidence_spans(title, description)
    offers = [s for s in spans
              if s.label == "offer" and s.field == "description"]
    assert len(offers) == 1
    assert offers[0].text == "Free pizza"
    _round_trip_ok(title, description, offers[0])


def test_stage3_freefood_radar_6_spans_survive_event_serialization():
    event = Event(title="Pizza night",
                  description="Free pizza, RSVP required.")
    scored = digest_mod.score_events([event], StubModel(0.9))
    loaded = Event.from_dict(scored[0].to_dict())
    assert loaded.evidence_spans == scored[0].evidence_spans
    assert {s["label"] for s in loaded.evidence_spans} == {
        "offer", "restriction"}


def test_stage3_freefood_radar_6_snapshot_rows_carry_spans(tmp_path):
    root = Path(__file__).resolve().parent.parent
    rows = [
        {"title": "Pizza night",
         "description": "Free pizza for all, come hungry."},
        {"title": "Pizza sale",
         "description": "Pizza slices sold for $3 each."},
    ]
    live_mod.score_snapshot(rows, root, cache_dir=tmp_path)
    offer_row, paid_row = rows
    assert {s["label"] for s in offer_row["evidence_spans"]} == {"offer"}
    assert {s["label"] for s in paid_row["evidence_spans"]} == {"payment"}
    for row in rows:
        for span in row["evidence_spans"]:
            source = row["title"] if span["field"] == "title" \
                else row["description"]
            assert source[span["start"]:span["end"]] == span["text"]
