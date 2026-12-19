"""Watchlist matching: whole words, not substrings.

A favorite used to match anywhere inside a longer word, so "tea"
alerted on every team meeting, "rice" on every price talk, and the
default favorite "wings" on swings. Matching is now token based:
whole words and phrases match, plurals and possessives still count,
and duplicate favorites never produce duplicate alerts.
"""

from radar import watchlist as watchlist_mod
from radar.models import Event


def _ev(title, desc, prob=0.9):
    e = Event(title=title, description=desc, club="Test Club",
              location="SAC", source="test")
    e.food_probability = prob
    e.score = prob
    return e


def test_favorite_inside_longer_word_does_not_alert():
    events = [
        _ev("Team Social", "Meet the team and learn about teamwork."),
        _ev("Budget Talk", "How pricing and price controls work."),
        _ev("Playground Cleanup", "Repair the swings by the entrance."),
        _ev("Cram Session", "Bring your notes, we provide the space."),
    ]
    alerts = watchlist_mod.check(events, ["tea", "rice", "wings", "ramen"])
    assert alerts == []


def test_whole_word_and_plural_still_alert():
    events = [
        _ev("Taco Tuesday", "Free tacos while they last."),
        _ev("Wing Night", "One wing or a whole basket, your call."),
        _ev("Pizza Social", "Two pizzas and soda for everyone."),
    ]
    alerts = watchlist_mod.check(events, ["taco", "wings", "pizza"])
    assert sorted(a.food for a in alerts) == ["pizza", "taco", "wings"]


def test_phrase_favorite_matches_hyphenated_and_plural():
    events = [_ev("Boba Run", "Free bubble-teas for the first fifty students.")]
    alerts = watchlist_mod.check(events, ["bubble tea"])
    assert len(alerts) == 1
    assert alerts[0].food == "bubble tea"


def test_possessive_and_punctuation_still_alert():
    events = [_ev("Pizza Night", "The pizza's on us. Pizza, wings, and soda!")]
    alerts = watchlist_mod.check(events, ["pizza", "wings"])
    assert sorted(a.food for a in alerts) == ["pizza", "wings"]


def test_duplicate_favorites_do_not_duplicate_alerts():
    events = [_ev("Pizza Night", "Free pizza for all!")]
    alerts = watchlist_mod.check(events, ["pizza", "Pizza", " pizza ", "pizza"])
    assert len(alerts) == 1


def test_load_favorites_dedupes_and_skips_comments(tmp_path):
    path = tmp_path / "favorites.txt"
    path.write_text("Pizza\n  # a comment with leading spaces\n\npizza\n  ramen  \nRAMEN\n")
    assert watchlist_mod.load_favorites(str(path)) == ["pizza", "ramen"]
