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

Dietary requirements filter alerts through radar.dietary: a required
pattern or an avoided allergen passes only on an explicit statement
in the listing. Unknown dietary evidence is held out unless the
caller explicitly opts to include it, and a conflict never alerts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .dietary import analyze_dietary, evaluate_dietary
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
          min_prob: float = 0.5, require_patterns=(),
          avoid_allergens=(), include_unknown_dietary: bool = False
          ) -> list[Alert]:
    alerts: list[Alert] = []
    prepared = [(fav, _tokens(fav)) for fav in _unique_favorites(favorites)]
    dietary_required = bool(require_patterns or avoid_allergens)
    if dietary_required:
        # Validate requirement names up front, even with no events:
        # a misspelled requirement must fail loudly, not alert on
        # everything or nothing by accident.
        evaluate_dietary({}, require_patterns, avoid_allergens)
    for ev in events:
        if ev.food_probability < min_prob:
            continue
        dietary_note = ""
        if dietary_required:
            evidence = ev.dietary_evidence or analyze_dietary(
                ev.title, ev.description)
            verdict = evaluate_dietary(
                evidence, require_patterns, avoid_allergens)
            if verdict["verdict"] == "conflicts":
                continue
            if verdict["verdict"] == "unknown" \
                    and not include_unknown_dietary:
                continue
            dietary_note = "; dietary: " + verdict["verdict"].replace(
                "_", " ")
        when = ev.starts_at.strftime("%a %I:%M %p") if ev.starts_at else "TBA"
        if not prepared and dietary_required:
            alerts.append(Alert(
                food="dietary match", event=ev,
                reason=f"dietary requirements met by the listing "
                       f"({ev.club}, {when}, confidence "
                       f"{ev.food_probability:.0%}{dietary_note})"))
            continue
        text_tokens = _tokens(ev.text())
        for fav, fav_tokens in prepared:
            if _mentions(text_tokens, fav_tokens):
                alerts.append(
                    Alert(
                        food=fav,
                        event=ev,
                        reason=f"'{fav}' mentioned ({ev.club}, {when}, "
                               f"confidence {ev.food_probability:.0%}"
                               f"{dietary_note})",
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
