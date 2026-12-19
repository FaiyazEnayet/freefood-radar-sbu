"""'Notify me' watchlist: favorite foods -> matching events.

A student keeps a small list of favorite foods ("pizza", "boba",
"tacos"). After scoring, every event whose text mentions a favorite
(and passes the classifier bar) becomes an alert. Pure matching logic;
delivery (email/push) is left to the caller.

Matching is whole-word, never substring: "tea" does not alert on a
team meeting, "rice" does not alert on a price talk, and "wings"
does not alert on swings. Phrases match across punctuation and
hyphens ("bubble tea" finds "bubble-teas"), and a singular favorite
matches its plural in the text and the other way round, so "taco"
finds "tacos" and "wings" finds "wing".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Event


@dataclass
class Alert:
    food: str
    event: Event
    reason: str


DEFAULT_FAVORITES = ["pizza", "boba", "tacos", "sushi", "wings", "ramen"]

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _tokens(text: str) -> list[str]:
    """Lowercase word tokens, with possessive endings folded away."""
    tokens = []
    for token in _WORD.findall(text.lower()):
        if token.endswith("'s"):
            token = token[:-2]
        tokens.append(token)
    return tokens


def _same_word(token: str, favorite: str) -> bool:
    """True when two tokens are the same word, allowing a plural -s/-es."""
    if token == favorite:
        return True
    return (
        token == favorite + "s"
        or token == favorite + "es"
        or favorite == token + "s"
        or favorite == token + "es"
    )


def _mentions(text_tokens: list[str], favorite_tokens: list[str]) -> bool:
    """True when the favorite phrase appears as consecutive whole words."""
    width = len(favorite_tokens)
    if width == 0 or width > len(text_tokens):
        return False
    return any(
        all(_same_word(text_tokens[start + i], favorite_tokens[i])
            for i in range(width))
        for start in range(len(text_tokens) - width + 1)
    )


def _unique_favorites(favorites: list[str]) -> list[str]:
    """Favorites normalized to lowercase, deduplicated, order preserved."""
    seen = set()
    unique = []
    for favorite in favorites:
        normalized = " ".join(_tokens(favorite))
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return unique


def load_favorites(path: str | None = None) -> list[str]:
    if not path:
        return list(DEFAULT_FAVORITES)
    with open(path) as f:
        lines = [
            ln.strip() for ln in f
            if ln.strip() and not ln.strip().startswith("#")
        ]
    return _unique_favorites(lines)


def check(events: list[Event], favorites: list[str],
          min_prob: float = 0.5) -> list[Alert]:
    alerts: list[Alert] = []
    prepared = [(fav, _tokens(fav)) for fav in _unique_favorites(favorites)]
    for ev in events:
        if ev.food_probability < min_prob:
            continue
        text_tokens = _tokens(ev.text())
        for fav, fav_tokens in prepared:
            if _mentions(text_tokens, fav_tokens):
                when = ev.starts_at.strftime("%a %I:%M %p") if ev.starts_at else "TBA"
                alerts.append(
                    Alert(
                        food=fav,
                        event=ev,
                        reason=f"'{fav}' mentioned ({ev.club}, {when}, "
                               f"confidence {ev.food_probability:.0%})",
                    )
                )
    # Best match per (food, event) first, then by heuristic ranking score.
    alerts.sort(key=lambda a: a.event.score, reverse=True)
    return alerts


def render_alerts(alerts: list[Alert]) -> str:
    if not alerts:
        return "No watchlist matches today. Check back tomorrow."
    lines = ["# Watchlist alerts", ""]
    for a in alerts:
        when = a.event.starts_at.strftime("%a %I:%M %p") if a.event.starts_at else "TBA"
        lines.append(
            f"- **{a.food.title()}** @ {a.event.title} "
            f"({a.event.club}, {a.event.location or 'TBA'}, {when})"
        )
    return "\n".join(lines)
