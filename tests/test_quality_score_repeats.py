"""Quality score: repeated meal/snack words count once.

Cuisine keywords already counted once (via max) and the returned
keyword list was already deduplicated, but meal words added and
snack words subtracted on every repeat. A title and description
both saying "dinner" scored as two dinners. Each distinct signal
now counts once, while distinct signals still stack.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from radar import experiments, features


def test_repeated_meal_word_counts_once():
    once, _ = features.quality_score("Free dinner for everyone.")
    repeated, _ = features.quality_score(
        "Dinner social. Dinner will be provided, come for dinner.")
    assert repeated == pytest.approx(once)
    assert repeated == pytest.approx(0.70)


def test_repeated_snack_word_counts_once():
    once, _ = features.quality_score("Snacks in the lobby.")
    repeated, _ = features.quality_score(
        "Snacks and more snacks, snacks in the lobby.")
    assert repeated == pytest.approx(once)
    assert repeated == pytest.approx(0.30)
    light_once, _ = features.quality_score("Light refreshments served.")
    light_repeated, _ = features.quality_score(
        "Light refreshments. Light refreshments will be available.")
    assert light_repeated == pytest.approx(light_once)


def test_distinct_meal_signals_still_stack():
    dinner_only, _ = features.quality_score("Free dinner.")
    stacked, _ = features.quality_score(
        "Catered dinner buffet for everyone.")
    assert stacked > dinner_only
    assert stacked == pytest.approx(0.45 + 0.25 + 0.25 + 0.25)
    snack_stacked, _ = features.quality_score(
        "Snacks. Refreshments will be served.")
    assert snack_stacked == pytest.approx(0.45 - 0.15 - 0.10)


def test_keyword_list_stays_deduplicated():
    _, keywords = features.quality_score(
        "Pizza pizza. Dinner dinner, snacks snacks.")
    assert keywords == ["dinner", "pizza", "snacks"]


def test_experiments_mirror_counts_repeats_once():
    text = "Dinner dinner. Snacks snacks."
    assert experiments._quality_without(text, set()) == pytest.approx(
        features.quality_score(text)[0])
