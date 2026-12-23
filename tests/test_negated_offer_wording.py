"""Negated offers stated after the food words are not offers.

The evidence layer caught "no free pizza" and "food will not be
provided", but the same negation placed after a specific food noun
slipped through: "Free pizza will not be served" scored as an
explicit complimentary offer at 0.9 and ranked in the digest, as did
"Free boba will not be provided", "Free coffee is not available",
"Free donuts won't be served", and "We are no longer offering free
pizza". A student reading the digest would walk to an event whose
own listing says the food will not be there.

Post-position and "no longer offering" negations now classify the
match as negated evidence, so the combined likelihood stays under
the ranking threshold however confident the classifier is. Genuine
offers, including "not just" phrasing and a negated cover charge in
a separate clause, still score as offers.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from radar import features
from radar.digest import rank
from radar.models import Event

NEGATED = [
    "Free pizza will not be served at this meeting.",
    "Free boba will not be provided this week.",
    "Free coffee is not available at the venue.",
    "Free donuts won't be served.",
    "We are no longer offering free pizza at meetings.",
    "Complimentary lunch will no longer be provided.",
    "Pizza will not be served at this event.",
    "Boba won't be provided this week.",
]

GENUINE = [
    "Free pizza will be served at this meeting.",
    "Free lunch provided for all attendees.",
    "No cover charge, free pizza for everyone.",
    "Free pizza, not just snacks, will be served at noon.",
    "Free pizza not just for members: all students welcome.",
]


@pytest.mark.parametrize("text", NEGATED)
def test_negated_offer_is_not_an_explicit_offer(text):
    assessment = features.analyze_evidence(text)
    assert "explicit_complimentary_offer" not in assessment.categories
    assert "negated_offer" in assessment.categories
    assert assessment.status == "scored"
    assert assessment.offer_likelihood == pytest.approx(0.05)
    # Even a maximally confident classifier stays under the
    # digest ranking threshold.
    combined = features.combine_offer_likelihood(1.0, assessment)
    assert combined < features.RANK_MIN_PROB


@pytest.mark.parametrize("text", GENUINE)
def test_genuine_offer_still_scores_as_offer(text):
    assessment = features.analyze_evidence(text)
    assert "explicit_complimentary_offer" in assessment.categories
    assert "negated_offer" not in assessment.categories
    assert assessment.offer_likelihood == pytest.approx(0.9)


def test_negated_event_is_held_out_of_the_ranking():
    cancelled = Event(title="Club meeting",
                      description="Free pizza will not be served at this meeting.")
    real = Event(title="Pizza social",
                 description="Free pizza will be served at noon.")
    for event in (cancelled, real):
        assessment = features.analyze_evidence(event.text())
        event.food_probability = features.combine_offer_likelihood(0.95, assessment)
        event.evidence_status = assessment.status
        event.score = event.food_probability
    assert [e.title for e in rank([cancelled, real])] == ["Pizza social"]


def test_negated_span_quotes_the_negation_not_an_offer():
    spans = features.extract_evidence_spans(
        "Club meeting", "Free pizza will not be served at this meeting.")
    labels = {s.label for s in spans}
    assert "offer" not in labels
    assert "negation" in labels
    negation = next(s for s in spans if s.label == "negation")
    assert "will not be served" in negation.text
