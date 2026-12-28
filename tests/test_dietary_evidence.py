"""Dietary and allergen evidence: stated, contradicted, or unknown.

The safety property under test throughout: absence of evidence is
unknown, never suitable. A listing that does not mention peanuts has
not said the food is peanut-free, and only an explicit statement in
the organizer's own text can satisfy a dietary requirement.
"""
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar import watchlist as watchlist_mod
from radar.dietary import (
    ALLERGENS,
    PATTERNS,
    analyze_dietary,
    dietary_config_hash,
    dietary_summary,
    evaluate_dietary,
)
from radar.digest import render_digest, score_events
from radar.features import RANKING_CONFIG
from radar.live import refresh
from radar.models import Event
from radar.schema import validate_snapshot

NOW = datetime(2026, 10, 17, 12, tzinfo=timezone.utc)


def patterns(title, description):
    return analyze_dietary(title, description)["patterns"]


def allergens(title, description):
    return analyze_dietary(title, description)["allergens"]


# --- Patterns: scope, negation, conflict, and false friends ---

def test_stated_available_is_not_stated_all():
    found = patterns("Dinner", "Halal and vegan options available.")
    assert found["halal"]["status"] == "stated_available"
    assert found["vegan"]["status"] == "stated_available"
    assert found["vegan"]["scope"] == "options"


def test_stated_all_needs_a_whole_menu_statement():
    found = patterns("Dinner", "All food is halal. Entire menu is vegan.")
    assert found["halal"]["status"] == "stated_all"
    assert found["vegan"]["status"] == "stated_all"
    labelled = patterns("Dinner", "All vegan options are labeled.")
    assert labelled["vegan"]["status"] == "stated_available"
    hundred = patterns("Dinner", "100% vegan menu, free dinner.")
    assert hundred["vegan"]["status"] == "stated_all"


def test_negated_pattern_is_stated_unavailable():
    found = patterns("Dinner", "No vegan options. Not halal.")
    assert found["vegan"]["status"] == "stated_unavailable"
    assert found["halal"]["status"] == "stated_unavailable"
    after = patterns("Dinner", "Vegan options are not available.")
    assert after["vegan"]["status"] == "stated_unavailable"


def test_conflicting_pattern_statements_abstain():
    found = patterns(
        "Dinner", "Vegan options available. No vegan options today.")
    assert found["vegan"]["status"] == "conflicting"
    verdict = evaluate_dietary(
        analyze_dietary("Dinner", "Vegan options available. "
                                   "No vegan options today."),
        require_patterns=["vegan"])
    assert verdict["verdict"] == "conflicts"


def test_club_name_and_talk_topic_are_not_food_statements():
    assert "vegan" not in patterns("Vegan Society meeting",
                                   "Free pizza for members.")
    assert "halal" not in patterns("Talk", "Lecture on halal finance, "
                                           "free coffee.")
    assert "kosher" not in patterns(
        "Lunch", "Kosher-style deli sandwiches, free lunch.")


def test_plant_based_does_not_satisfy_vegan():
    evidence = analyze_dietary("Dinner", "Plant-based options available.")
    assert evidence["patterns"]["plant_based"]["status"] == \
        "stated_available"
    verdict = evaluate_dietary(evidence, require_patterns=["vegan"])
    assert verdict["verdict"] == "unknown"
    assert "not vegan" in verdict["results"][0]["reason"]


def test_vegan_implies_vegetarian_and_says_so():
    found = patterns("Dinner", "Vegan options available.")
    assert found["vegetarian"]["status"] == "stated_available"
    assert found["vegetarian"]["certainty"] == "logical_implication"
    assert any("implied by vegan" in line
               for line in dietary_summary(
                   analyze_dietary("Dinner", "Vegan options available.")))


# --- Allergens: explicit, named, inferred, and contradicted ---

def test_contains_list_reads_every_item():
    found = allergens("Bake sale",
                      "Contains peanuts, milk, and soy. "
                      "May contain traces of sesame.")
    assert found["peanut"]["status"] == "stated_contains"
    assert found["milk"]["status"] == "stated_contains"
    assert found["soy"]["status"] == "stated_contains"
    assert found["sesame"]["status"] == "may_contain"


def test_facility_and_shared_equipment_are_may_contain():
    found = allergens(
        "Dinner",
        "Prepared in a facility that also processes tree nuts.")
    assert found["tree_nut"]["status"] == "may_contain"


def test_free_from_claim_and_conflict_with_contains():
    found = allergens("Lunch", "Peanut-free facility. Dairy-free pizza.")
    assert found["peanut"]["status"] == "stated_free_from"
    assert found["peanut"]["scope"] == "facility"
    assert found["milk"]["status"] == "stated_free_from"
    conflict = allergens("Lunch", "Peanut-free snacks. Contains peanuts.")
    assert conflict["peanut"]["status"] == "conflicting"


def test_named_ingredient_and_false_friends():
    found = allergens("Social", "Free peanut butter sandwiches.")
    assert found["peanut"]["status"] == "stated_contains"
    assert found["peanut"]["certainty"] == "named_ingredient"
    # Peanut butter is not dairy butter.
    assert found.get("milk", {}).get("status") != "stated_contains"
    hunt = allergens("Egg hunt", "Free candy for everyone.")
    assert "egg" not in hunt
    gallery = allergens("Social", "Peanut gallery comments, free soda.")
    assert "peanut" not in gallery


def test_typical_recipe_is_labelled_inference_and_yields_to_text():
    found = allergens("Free pizza night", "Free pizza and wings.")
    assert found["milk"]["status"] == "likely_contains"
    assert found["milk"]["certainty"] == "typical_recipe"
    assert found["wheat"]["status"] == "likely_contains"
    dairy_free = allergens("Lunch", "Dairy-free pizza for everyone.")
    assert dairy_free["milk"]["status"] == "stated_free_from"


def test_gluten_free_is_never_contains_wheat():
    evidence = analyze_dietary("Dinner", "Gluten-free options available.")
    assert evidence["patterns"]["gluten_free"]["status"] == \
        "stated_available"
    assert "wheat" not in evidence["allergens"]
    verdict = evaluate_dietary(evidence, avoid_allergens=["wheat"])
    assert verdict["verdict"] == "unknown"
    assert "not a wheat free-from claim" in verdict["results"][0]["reason"]


def test_nut_free_wording_does_not_name_an_allergen():
    evidence = analyze_dietary("Social", "Nut-free snacks provided.")
    assert evidence["patterns"]["nut_free"]["status"] == "stated_available"
    verdict = evaluate_dietary(evidence, avoid_allergens=["peanut"])
    assert verdict["verdict"] == "unknown"
    assert "does not name peanuts" in verdict["results"][0]["reason"]


def test_stated_all_vegan_implies_absent_but_never_free_from():
    evidence = analyze_dietary("Dinner", "Entire menu is vegan.")
    assert evidence["allergens"]["milk"]["status"] == "implied_absent"
    verdict = evaluate_dietary(evidence, avoid_allergens=["milk"])
    assert verdict["verdict"] == "unknown"


def test_options_scope_free_from_does_not_cover_the_whole_event():
    evidence = analyze_dietary(
        "Lunch", "Peanut-free options available at the desk.")
    assert evidence["allergens"]["peanut"]["scope"] == "options"
    verdict = evaluate_dietary(evidence, avoid_allergens=["peanut"])
    assert verdict["verdict"] == "unknown"


# --- The three-valued guarantee ---

@pytest.mark.parametrize("name", PATTERNS)
def test_unknown_pattern_never_matches(name):
    evidence = analyze_dietary("Social", "Free food for everyone.")
    assert name in evidence["unknown_patterns"]
    verdict = evaluate_dietary(evidence, require_patterns=[name])
    assert verdict["verdict"] == "unknown"


@pytest.mark.parametrize("name", ALLERGENS)
def test_unknown_allergen_never_matches(name):
    evidence = analyze_dietary("Social", "Free food for everyone.")
    assert name in evidence["unknown_allergens"]
    verdict = evaluate_dietary(evidence, avoid_allergens=[name])
    assert verdict["verdict"] == "unknown"


def test_verdict_precedence_and_bad_requirement_names():
    evidence = analyze_dietary("Dinner", "Vegan options. Contains peanuts.")
    verdict = evaluate_dietary(
        evidence, require_patterns=["vegan", "halal"],
        avoid_allergens=["peanut"])
    assert verdict["verdict"] == "conflicts"
    with pytest.raises(ValueError):
        evaluate_dietary(evidence, require_patterns=["keto"])
    with pytest.raises(ValueError):
        evaluate_dietary(evidence, avoid_allergens=["gluten"])


def test_spans_quote_the_source_and_unknowns_partition():
    corpus = [
        ("Free pizza night", "Free pizza and wings for all."),
        ("Dinner", "Halal and vegan options. Contains peanuts, milk."),
        ("Bake sale", "May contain traces of sesame. Nut-free snacks."),
        ("Social", "Free food, bring friends."),
        ("Lunch", "Entire menu is vegan and gluten-free."),
    ]
    for title, description in corpus:
        evidence = analyze_dietary(title, description)
        assert set(evidence["patterns"]) | set(
            evidence["unknown_patterns"]) == set(PATTERNS)
        assert set(evidence["allergens"]) | set(
            evidence["unknown_allergens"]) == set(ALLERGENS)
        assert not set(evidence["patterns"]) & set(
            evidence["unknown_patterns"])
        sources = {"title": title, "description": description}
        for section in ("patterns", "allergens"):
            for entry in evidence[section].values():
                assert entry["spans"]
                for span in entry["spans"]:
                    source = sources[span["field"]]
                    assert source[span["start"]:span["end"]] == span["text"]


# --- Integration: scoring, digest, snapshot schema, watchlist ---

class _FakeModel:
    def predict_proba(self, texts):
        return np.array([[0.1, 0.9]] * len(texts))


def test_score_events_attaches_dietary_and_digest_renders_it():
    event = Event(title="Dinner", description="Free dinner. Halal options "
                                              "available. Contains peanuts.",
                  club="Club", location="SAC")
    scored = score_events([event], _FakeModel())
    assert scored[0].dietary_evidence["patterns"]["halal"]["status"] == \
        "stated_available"
    rendered = render_digest(scored)
    assert "halal options stated" in rendered
    assert "contains peanut (stated)" in rendered
    assert "Anything not listed is not stated." in rendered


def _calendar(description="Free catered pizza buffet dinner. "
                           "Vegan options available."):
    return (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//tests//EN\r\n"
        "BEGIN:VEVENT\r\nUID:one\r\nDTSTART:20261018T160000Z\r\n"
        "DTEND:20261018T180000Z\r\nSUMMARY:Free pizza\r\n"
        f"DESCRIPTION:{description}\r\nLOCATION:SAC\r\n"
        "URL:https://sbengaged.stonybrook.edu/rsvp?id=1\r\n"
        "END:VEVENT\r\nEND:VCALENDAR\r\n").encode()


def test_refresh_publishes_dietary_and_strongest_score(tmp_path):
    """Regression: a catered pizza buffet scores about 1.41, and the
    snapshot schema used to cap score at 1, rejecting exactly the
    strongest listings and leaving the refresh stale."""
    def scorer(rows, root):
        for row in rows:
            row.update(food_probability=0.94, offer_likelihood=0.94,
                       score=1.41,
                       dietary_evidence=analyze_dietary(
                           row["title"], row["description"]))
        return {"test_model": True}

    assert refresh(tmp_path, now=NOW,
                   fetcher=lambda: (_calendar(), {}), scorer=scorer)
    snapshot = json.loads(
        (tmp_path / "data/sbengaged-events.json").read_text())
    assert validate_snapshot(snapshot) == []
    event = snapshot["events"][0]
    assert event["score"] == 1.41
    assert event["dietary_evidence"]["patterns"]["vegan"]["status"] == \
        "stated_available"


def test_schema_rejects_tampered_dietary_evidence(tmp_path):
    def scorer(rows, root):
        for row in rows:
            row.update(food_probability=0.9, offer_likelihood=0.9,
                       score=0.9,
                       dietary_evidence=analyze_dietary(
                           row["title"], row["description"]))
        return {"test_model": True}

    assert refresh(tmp_path, now=NOW,
                   fetcher=lambda: (_calendar(), {}), scorer=scorer)
    snapshot = json.loads(
        (tmp_path / "data/sbengaged-events.json").read_text())

    tampered = copy.deepcopy(snapshot)
    entry = tampered["events"][0]["dietary_evidence"]["patterns"]["vegan"]
    entry["spans"][0]["text"] = "not in the listing"
    assert any("does not quote" in problem
               for problem in validate_snapshot(tampered))

    tampered = copy.deepcopy(snapshot)
    tampered["events"][0]["dietary_evidence"]["patterns"]["vegan"][
        "status"] = "safe"
    assert any("status is not recognized" in problem
               for problem in validate_snapshot(tampered))

    tampered = copy.deepcopy(snapshot)
    tampered["events"][0]["score"] = 1.6
    assert any("between 0 and 1.5" in problem
               for problem in validate_snapshot(tampered))


def test_ranking_recipe_hash_covers_dietary_vocabulary():
    assert RANKING_CONFIG["dietary_evidence"]["config_sha256"] == \
        dietary_config_hash()


def _watch_event(title, description, prob=0.9):
    event = Event(title=title, description=description, club="Club",
                  location="SAC", source="test")
    event.food_probability = prob
    event.score = prob
    return event


def test_watchlist_dietary_filter_holds_unknown_and_conflicts():
    events = [
        _watch_event("Pizza", "Free pizza. Vegan options available."),
        _watch_event("Pizza", "Free pizza for everyone."),
        _watch_event("Pizza", "Free pizza. No vegan options."),
    ]
    alerts = watchlist_mod.check(events, ["pizza"],
                                 require_patterns=["vegan"])
    assert len(alerts) == 1
    assert "dietary: matches stated" in alerts[0].reason
    with_unknown = watchlist_mod.check(
        events, ["pizza"], require_patterns=["vegan"],
        include_unknown_dietary=True)
    assert len(with_unknown) == 2


def test_watchlist_dietary_only_alerts_and_bad_names_fail_loudly():
    events = [_watch_event("Dinner", "Free dinner. Halal options.")]
    alerts = watchlist_mod.check(events, [], require_patterns=["halal"])
    assert len(alerts) == 1
    assert alerts[0].food == "dietary match"
    with pytest.raises(ValueError):
        watchlist_mod.check([], ["pizza"], require_patterns=["keto"])


def test_negation_scope_traps():
    # Emphasis is not negation, and a negation in another clause does
    # not reach across it.
    found = patterns("Dinner", "Not only vegan options but also "
                               "halal options.")
    assert found["vegan"]["status"] == "stated_available"
    assert found["halal"]["status"] == "stated_available"
    found = patterns("Dinner", "No cover charge, vegan options available.")
    assert found["vegan"]["status"] == "stated_available"
    # A negated list negates every item in it.
    found = patterns("Dinner", "No vegan, vegetarian, or halal options.")
    assert found["vegan"]["status"] == "stated_unavailable"
    assert found["vegetarian"]["status"] == "stated_unavailable"
    assert found["halal"]["status"] == "stated_unavailable"
    found = allergens("Dinner", "Food does not contain peanuts, milk, "
                                "or soy.")
    assert found["peanut"]["status"] == "stated_free_from"
    assert found["milk"]["status"] == "stated_free_from"
    assert found["soy"]["status"] == "stated_free_from"


def test_questioned_or_hedged_claims_are_unknown():
    assert "vegan" not in patterns("Dinner", "Will there be vegan options?")
    assert "vegan" not in patterns("Dinner", "Maybe vegan options.")
    assert "peanut" not in allergens("Social", "Hopefully peanut-free "
                                               "snacks.")


def test_not_free_from_is_a_warning_not_a_claim():
    found = allergens("Social", "Not peanut-free snacks.")
    assert found["peanut"]["status"] == "may_contain"


def test_questioned_allergen_claims_are_unknown():
    evidence = analyze_dietary("Lunch", "Is the pizza peanut-free?")
    assert "peanut" not in evidence["allergens"]
    verdict = evaluate_dietary(evidence, avoid_allergens=["peanut"])
    assert verdict["verdict"] == "unknown"
    asked_contains = analyze_dietary("Lunch", "Does this contain peanuts?")
    assert "peanut" not in asked_contains["allergens"]


def test_hedged_allergen_contains_and_may_contain():
    assert "peanut" not in allergens("Social", "Maybe contains peanuts.")
    assert "peanut" not in allergens("Social", "Maybe peanut-free snacks.")
    may = allergens("Social", "Might contain traces of peanuts.")
    assert may["peanut"]["status"] == "may_contain"


def test_no_gluten_does_not_mark_wheat_free_from():
    for text in (
        "No gluten in the sauce.",
        "Without gluten ingredients.",
        "Does not contain gluten.",
    ):
        evidence = analyze_dietary("Dinner", text)
        assert "wheat" not in evidence["allergens"], text
        verdict = evaluate_dietary(evidence, avoid_allergens=["wheat"])
        assert verdict["verdict"] == "unknown", text


def test_hyphenated_nut_butter_is_not_dairy():
    found = allergens("Social", "Free peanut-butter sandwiches.")
    assert found["peanut"]["status"] == "stated_contains"
    assert found.get("milk", {}).get("status") != "stated_contains"
    almond = allergens("Social", "Free almond-butter toast.")
    assert almond["tree_nut"]["status"] == "stated_contains"
    assert almond.get("milk", {}).get("status") != "stated_contains"
    gallery = allergens("Social", "Peanut-gallery comments, free soda.")
    assert "peanut" not in gallery


def test_allergen_scope_resolution_is_order_independent():
    first = allergens("Lunch", "Peanut-free options. Peanut-free snacks.")
    second = allergens("Lunch", "Peanut-free snacks. Peanut-free options.")
    assert first["peanut"]["scope"] == "options"
    assert second["peanut"]["scope"] == "options"
    verdict_a = evaluate_dietary(
        analyze_dietary("Lunch", "Peanut-free options. Peanut-free snacks."),
        avoid_allergens=["peanut"])
    verdict_b = evaluate_dietary(
        analyze_dietary("Lunch", "Peanut-free snacks. Peanut-free options."),
        avoid_allergens=["peanut"])
    assert verdict_a["verdict"] == "unknown"
    assert verdict_b["verdict"] == "unknown"
