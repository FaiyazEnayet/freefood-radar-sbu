"""A free offer of a known food is explicit evidence, whatever the food.

The quality score knew 33 cuisine keywords, but the offer patterns
only named a handful of them: "Free tacos for everyone", "Free sushi
night", and "Free bagels in the lobby" all classified as a bare
mention with insufficient evidence, so the combined likelihood was
capped under the ranking threshold however confident the classifier
was. Only 6 of the 33 cuisine keywords read as an explicit offer in
"free <food>" wording, and singular forms ("free taco", "a bagel")
were invisible to the quality score while substrings inside other
words ("subs" in "substance", "wings" in "drawings", "soda" in
"sodality") scored as food.

The offer, complimentary, and negation patterns now derive from the
same cuisine vocabulary as the quality score, matched as whole words
in singular and plural form, except the ambiguous singulars chip,
wing, and sub, whose non-food senses (a chip design workshop, a wing
of the museum, a sub for the teacher) must not read as offers while
their plurals still do. On the repository labeled set, explicit
evidence on positive examples rises from 19 of 80 to 41 of 80 with
no explicit evidence appearing on the 80 negatives; on the seed
events it rises from 10 of 48 to 24 of 48.
"""

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from radar import features
from radar.digest import rank
from radar.models import Event

REPO = os.path.join(os.path.dirname(__file__), "..")

# One "free <food>" phrasing per cuisine keyword the quality score
# knows, plus generic meal nouns the old pattern list missed.
FREE_OFFERS = [f"Free {food} for everyone at noon."
               for food in features.CUISINE_WEIGHTS] + [
    "Free breakfast before the fun run.",
    "Free meal for all attendees.",
    "Free snack at the door.",
    "Free taco Tuesday in the Union.",
    "Free burger and a cookie at the quad.",
    "Free bagel in the lobby.",
    "Free bubble-tea for new members.",
    "Lunch will be provided at the workshop.",
    "Bagels will be served at the transfer student breakfast.",
    "Complimentary tacos at the fiesta.",
    "Tacos on us at the fiesta.",
]

# Wording that must not become an offer: priced, negated, bring your
# own, free admission with food merely mentioned, food keywords
# hiding inside unrelated words, and the ambiguous singulars chip,
# wing, and sub in their non-food senses (their plurals stay offers,
# covered by FREE_OFFERS above).
NOT_OFFERS = [
    "Free chip design workshop",
    "Free wing of the museum",
    "Free sub for the teacher",
    "Tacos for sale at the food truck, $5 each.",
    "No free tacos tonight.",
    "Free tacos will not be served.",
    "No tacos at this meeting.",
    "Tacos will not be served at this event.",
    "Bring your own tacos to the picnic.",
    "Free admission to the gallery opening, no refreshments.",
    "Free entry to the career fair, bring resumes.",
    "Substance use awareness panel, free and open to all.",
    "Drawings exhibition, free entry for students.",
    "Sodality meeting, free for all members.",
    "Gloves and bags provided for the campus cleanup.",
    "Snacks not provided, bring your own.",
]


@pytest.mark.parametrize("text", FREE_OFFERS)
def test_free_known_food_is_an_explicit_offer(text):
    assessment = features.analyze_evidence(text)
    assert "explicit_complimentary_offer" in assessment.categories
    assert assessment.offer_likelihood == pytest.approx(0.9)
    # An explicit offer clears the ranking threshold even when the
    # classifier is lukewarm.
    assert features.combine_offer_likelihood(0.5, assessment) >= features.RANK_MIN_PROB


@pytest.mark.parametrize("text", NOT_OFFERS)
def test_priced_negated_and_substring_wording_is_not_an_offer(text):
    assessment = features.analyze_evidence(text)
    assert "explicit_complimentary_offer" not in assessment.categories
    assert features.combine_offer_likelihood(1.0, assessment) < features.RANK_MIN_PROB \
        or assessment.status == "uncertain"


def test_every_cuisine_keyword_reads_as_an_offer_when_free():
    covered = [
        food for food in features.CUISINE_WEIGHTS
        if "explicit_complimentary_offer" in features.analyze_evidence(
            f"Free {food} for everyone.").categories
    ]
    assert covered == list(features.CUISINE_WEIGHTS)


def test_quality_score_matches_whole_words_in_either_number():
    singular, singular_kw = features.quality_score("A taco, a burger, and a cookie.")
    plural, plural_kw = features.quality_score("Tacos, burgers, and cookies.")
    assert singular == plural
    assert singular_kw == plural_kw == ["burgers", "cookies", "tacos"]
    # The same letters inside other words are not food.
    for text in ("Substance use panel.", "Drawings exhibition.",
                 "Sodality meeting.", "A lunchbox discussion."):
        score, keywords = features.quality_score(text)
        assert keywords == [], text
        assert score == pytest.approx(0.45), text


def test_offer_span_quotes_the_free_food_phrase():
    spans = features.extract_evidence_spans(
        "Taco Tuesday", "Free tacos for the first 100 students.")
    offers = [s for s in spans if s.label == "offer"]
    assert [s.text for s in offers] == ["Free tacos"]
    assert features.free_food_keywords("Free tacos and free bubble-tea!") == [
        "free bubble tea", "free tacos"]


def test_free_taco_event_ranks_and_negated_one_does_not():
    real = Event(title="Taco Tuesday",
                 description="Free tacos for the first 100 students.")
    cancelled = Event(title="Club meeting",
                      description="Free tacos will not be served.")
    for event in (real, cancelled):
        assessment = features.analyze_evidence(event.text())
        event.food_probability = features.combine_offer_likelihood(0.9, assessment)
        event.evidence_status = assessment.status
        event.score = event.food_probability
    assert [e.title for e in rank([cancelled, real])] == ["Taco Tuesday"]


def test_labeled_and_seed_explicit_coverage_without_new_false_offers():
    with open(os.path.join(REPO, "data", "labeled.csv"), newline="",
              encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    positives = [r["text"] for r in rows if r["label"] == "1"]
    negatives = [r["text"] for r in rows if r["label"] == "0"]
    assert len(positives) == len(negatives) == 80
    explicit = lambda texts: sum(  # noqa: E731
        "explicit_complimentary_offer" in features.analyze_evidence(t).categories
        for t in texts)
    # Was 19 of 80 positives and 0 of 80 negatives before this change.
    assert explicit(positives) >= 37
    assert explicit(negatives) == 0

    with open(os.path.join(REPO, "data", "seed_events.json"),
              encoding="utf8") as handle:
        seed = json.load(handle)
    events = seed["events"] if isinstance(seed, dict) else seed
    texts = [f"{e.get('title') or ''} {e.get('description') or ''}"
             for e in events]
    # Was 10 of 48 seed events before this change.
    assert explicit(texts) >= 24
