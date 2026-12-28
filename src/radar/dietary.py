"""Dietary and allergen evidence read from event text, with uncertainty.

A listing that says nothing about peanuts has not said the food is
peanut-free, and a salad mention has not said the food is vegan. This
module therefore keeps three answers apart for every dietary pattern
and every major allergen: what the text states, what it contradicts,
and what it simply does not say. Unknown is a first-class result and
is never dressed up as suitable or safe.

Two kinds of positive allergen evidence are also kept apart. A named
ingredient ("peanut sauce", "shrimp tacos") is stated evidence. A
dish that typically contains an allergen ("pizza" and wheat) is a
typical-recipe inference, labelled as such, and explicit text always
overrides it: "dairy-free pizza" is not reported as likely to contain
milk. Scope matters the same way. "Vegan options" states that some
food is vegan, not that all of it is, so it never makes milk or egg
absent from the event as a whole.

Every non-unknown result carries literal spans quoting the title or
description at recorded character offsets, the same provenance style
as the offer evidence in radar.features. The snapshot schema checks
those quotes against the source text, so a dietary claim in a
published snapshot can always be traced back to the words behind it.

Nothing here is medical advice and nothing here certifies a listing.
The strongest statement this layer makes is that the organizer's own
text states something; cross-contact and preparation remain the
organizer's to confirm.
"""

from __future__ import annotations

import hashlib
import json
import re

DIETARY_VERSION = 1

NOTICE = (
    "Dietary and allergen status is read from the event text only. "
    "Unknown means the listing does not say; it never means suitable "
    "or safe. Confirm preparation and cross-contact with the organizer."
)

# Dietary patterns a listing can state. plant_based is its own pattern,
# not a synonym for vegan: plant-based food may still include honey,
# egg, or dairy, so it never satisfies a vegan requirement.
PATTERNS = (
    "vegan", "vegetarian", "plant_based", "halal", "kosher",
    "gluten_free", "dairy_free", "nut_free",
)

# The nine major food allergens named in United States labelling law.
ALLERGENS = (
    "milk", "egg", "fish", "shellfish", "tree_nut", "peanut",
    "wheat", "soy", "sesame",
)

PATTERN_STATUSES = (
    "stated_available", "stated_all", "stated_unavailable", "conflicting",
)
ALLERGEN_STATUSES = (
    "stated_contains", "likely_contains", "may_contain",
    "stated_free_from", "implied_absent", "conflicting",
)
CERTAINTIES = (
    "explicit", "named_ingredient", "typical_recipe",
    "logical_implication", "ambiguous_term",
)
SCOPES = ("all", "options", "facility", "unspecified")

_PATTERN_TERMS = {
    "vegan": ("vegan", "vegans"),
    "vegetarian": ("vegetarian", "vegetarians", "veggie"),
    "plant_based": ("plant-based", "plant based"),
    "halal": ("halal",),
    "kosher": ("kosher",),
    "gluten_free": ("gluten-free", "gluten free"),
    "dairy_free": ("dairy-free", "dairy free"),
    "nut_free": ("nut-free", "nut free"),
}

# Words that put a dietary term in a food context. A term with none of
# these nearby is a club name or a talk topic ("Vegan Society",
# "lecture on halal finance"), not a statement about the food served.
_FOOD_CONTEXT = (
    "option", "options", "food", "meal", "meals", "menu", "lunch",
    "dinner", "breakfast", "brunch", "snack", "snacks", "refreshments",
    "choice", "choices", "dish", "dishes", "item", "items", "catering",
    "catered", "buffet", "dessert", "desserts", "treat", "treats",
    "pizza", "sandwich", "sandwiches", "salad", "soup", "served",
    "provided", "available", "friendly", "eats", "bites", "spread",
    "feast", "banquet", "baked goods", "pastries", "tacos", "sushi",
    "burgers", "wings", "ramen", "dumplings", "bagels", "donuts",
    "cookies", "brownies", "cupcakes", "pasta", "biryani", "shawarma",
    "samosas", "empanadas", "boba", "coffee", "drinks", "beverages",
    "meat", "chicken", "beef", "lamb", "rice", "noodles", "bread",
    "cake", "certified", "passover", "kitchen", "restaurant",
)

_ALL_QUANTIFIERS = (
    "all", "entire", "entirely", "fully", "everything", "100%",
    "whole menu", "all food", "all of the food", "every dish",
)

# Allergen vocabulary. Distinctive ingredient names count on their own;
# ambiguous words (egg, milk, fish, cheese, butter) need a food
# context nearby, so an egg hunt, a fish tank, and a big cheese are
# not allergen statements. "Peanut butter" is peanut, not dairy, and
# "peanut gallery" is neither.
_ALLERGEN_TERMS = {
    "milk": ("milk", "dairy", "cheese", "butter", "yogurt", "yoghurt",
             "whey", "casein", "cream"),
    "egg": ("egg", "eggs", "mayonnaise", "mayo"),
    "fish": ("fish", "salmon", "tuna", "anchovy", "anchovies", "cod",
             "tilapia"),
    "shellfish": ("shellfish", "shrimp", "crab", "lobster", "scallop",
                  "scallops", "clam", "clams", "oyster", "oysters",
                  "mussel", "mussels"),
    "tree_nut": ("tree nut", "tree nuts", "almond", "almonds", "walnut",
                 "walnuts", "cashew", "cashews", "pecan", "pecans",
                 "pistachio", "pistachios", "hazelnut", "hazelnuts",
                 "macadamia"),
    "peanut": ("peanut", "peanuts"),
    "wheat": ("wheat", "gluten"),
    "soy": ("soy", "soya", "tofu", "edamame", "tempeh"),
    "sesame": ("sesame", "tahini", "hummus"),
}

# Ingredient words distinctive enough to count without extra context.
_DISTINCTIVE = {
    "whey", "casein", "yogurt", "yoghurt", "mayonnaise", "salmon",
    "tuna", "anchovy", "anchovies", "tilapia", "shellfish", "shrimp",
    "lobster", "scallop", "scallops", "oyster", "oysters", "mussel",
    "mussels", "tree nut", "tree nuts", "almond", "almonds", "walnut",
    "walnuts", "cashew", "cashews", "pecan", "pecans", "pistachio",
    "pistachios", "hazelnut", "hazelnuts", "macadamia", "peanut",
    "peanuts", "wheat", "gluten", "tofu", "edamame", "tempeh",
    "sesame", "tahini", "hummus", "dairy",
}

# Dishes whose typical recipe contains an allergen. This is inference,
# labelled typical_recipe wherever it surfaces, and explicit text
# overrides it. Dishes with genuinely variable recipes (sushi, tacos)
# are deliberately absent: variable means unknown, not likely.
_TYPICAL_RECIPE = {
    "pizza": ("wheat", "milk"),
    "pasta": ("wheat",),
    "ramen": ("wheat",),
    "bagels": ("wheat",),
    "bagel": ("wheat",),
    "sandwiches": ("wheat",),
    "sandwich": ("wheat",),
    "subs": ("wheat",),
    "burgers": ("wheat",),
    "burger": ("wheat",),
    "dumplings": ("wheat", "soy"),
    "samosas": ("wheat",),
    "empanadas": ("wheat",),
    "spring rolls": ("wheat",),
    "cake": ("wheat", "milk", "egg"),
    "cupcakes": ("wheat", "milk", "egg"),
    "cupcake": ("wheat", "milk", "egg"),
    "brownies": ("wheat", "milk", "egg"),
    "brownie": ("wheat", "milk", "egg"),
    "cookies": ("wheat", "milk", "egg"),
    "cookie": ("wheat", "milk", "egg"),
    "donuts": ("wheat", "milk", "egg"),
    "doughnuts": ("wheat", "milk", "egg"),
    "muffins": ("wheat", "milk", "egg"),
    "pancakes": ("wheat", "milk", "egg"),
    "waffles": ("wheat", "milk", "egg"),
    "ice cream": ("milk",),
    "bubble tea": ("milk",),
    "boba": ("milk",),
}

# What a stated-all pattern implies about allergens. Implied absence is
# weaker than a stated free-from claim and never satisfies an allergen
# avoidance requirement on its own; it only suppresses recipe
# inference and informs the reader.
_IMPLIED_ABSENT = {
    "vegan": ("milk", "egg", "fish", "shellfish"),
    "vegetarian": ("fish", "shellfish"),
    "gluten_free": ("wheat",),
    "nut_free": ("peanut", "tree_nut"),
}

_CLAUSE_BOUNDARIES = ".;!?,\n"
_NEGATION_BEFORE = re.compile(
    r"\b(no|not|never|none|without|isn't|aren't|don't|doesn't|"
    r"won't|can't)\b", re.IGNORECASE)
_NEGATION_AFTER = re.compile(
    r"^\s*(options?|food|meals?|choices?)?\s*"
    r"(is|are|will be|was|were)?\s*"
    r"(not available|unavailable|not served|not provided|"
    r"not offered|no longer available)\b", re.IGNORECASE)


def dietary_config() -> dict:
    """The full vocabulary behind the evidence, as hashable data."""
    return {
        "version": DIETARY_VERSION,
        "patterns": {k: list(v) for k, v in _PATTERN_TERMS.items()},
        "allergens": {k: list(v) for k, v in _ALLERGEN_TERMS.items()},
        "distinctive": sorted(_DISTINCTIVE),
        "typical_recipe": {k: list(v) for k, v in _TYPICAL_RECIPE.items()},
        "implied_absent": {k: list(v) for k, v in _IMPLIED_ABSENT.items()},
        "food_context": list(_FOOD_CONTEXT),
    }


def dietary_config_hash() -> str:
    """Immutable hash of the dietary vocabulary and inference tables."""
    return hashlib.sha256(
        json.dumps(dietary_config(), sort_keys=True,
                   separators=(",", ":")).encode("utf8")).hexdigest()


def _phrase_re(phrases) -> re.Pattern:
    parts = [r"[\s-]".join(re.escape(w) for w in p.split())
             for p in sorted(phrases, key=len, reverse=True)]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


# Compiled once: scoring runs this layer over every snapshot event.
_PATTERN_RES = {name: _phrase_re(terms)
                for name, terms in _PATTERN_TERMS.items()}
_ALLERGEN_RES = {name: _phrase_re(terms)
                 for name, terms in _ALLERGEN_TERMS.items()}
_DISH_RES = {dish: _phrase_re((dish,)) for dish in _TYPICAL_RECIPE}
_CONTEXT_RE = _phrase_re(_FOOD_CONTEXT)
_ALL_RE = re.compile(
    r"(?:\b(?:" + "|".join(
        r"[\s-]".join(re.escape(w) for w in q.split())
        for q in _ALL_QUANTIFIERS if q != "100%") + r")\b|100\s*%)",
    re.IGNORECASE)


def _clause_before(text: str, start: int, width: int = 48) -> str:
    begin = max(0, start - width)
    segment = text[begin:start]
    cut = max((segment.rfind(c) for c in _CLAUSE_BOUNDARIES), default=-1)
    return segment[cut + 1:] if cut >= 0 else segment


def _segment_before(text: str, start: int, width: int = 72) -> str:
    """Text before a match, stopping at sentence ends but not commas.

    Allergen lists are comma-separated ("contains peanuts, milk, and
    soy"), so a comma must not cut the contains wording off from the
    later items in its own list.
    """
    begin = max(0, start - width)
    segment = text[begin:start]
    cut = max((segment.rfind(c) for c in ".;!?\n"), default=-1)
    return segment[cut + 1:] if cut >= 0 else segment


_HEDGE_RE = re.compile(
    r"\b(maybe|possibly|might|hopefully|tentative|tentatively|"
    r"not sure|to be determined|to be confirmed|still confirming)\b",
    re.IGNORECASE)


def _negated_list(before: str, vocabulary) -> bool:
    """True when a negation scopes over this item through a list.

    "No vegan, vegetarian, or halal options" negates every item, and
    "contains no peanuts, milk, or soy" frees every item, while "no
    cover charge, vegan options" negates neither: after the negation
    word, only list vocabulary, connectors, and punctuation may
    intervene. "Not only" and "not just" are emphasis, not negation.
    """
    cleaned = re.sub(r"\bnot\s+(only|just)\b", " ", before,
                     flags=re.IGNORECASE)
    negations = list(re.finditer(
        r"\b(no|not|never|none|without|free from|does not contain|"
        r"do not contain|contains no|no longer)\b", cleaned,
        re.IGNORECASE))
    if not negations:
        return False
    tail = cleaned[negations[-1].end():]
    for phrase in sorted(vocabulary, key=len, reverse=True):
        tail = re.sub(r"\b" + r"[\s-]".join(
            re.escape(w) for w in phrase.split()) + r"\b", " ", tail,
            flags=re.IGNORECASE)
    tail = re.sub(r"\b(and|or|options?|food|meals?|longer|offering|"
                  r"serving|providing|available)\b", " ", tail,
                  flags=re.IGNORECASE)
    return not re.search(r"[A-Za-z0-9]", tail)


def _clause_after(text: str, end: int, width: int = 48) -> str:
    segment = text[end:end + width]
    cuts = [segment.find(c) for c in _CLAUSE_BOUNDARIES]
    cuts = [c for c in cuts if c >= 0]
    return segment[:min(cuts)] if cuts else segment


def _has_food_context(text: str, start: int, end: int) -> bool:
    # Clause-bounded: "lecture on halal finance, free coffee" puts a
    # food word near the term without stating anything about the food.
    window = _clause_before(text, start, 40) + " " + _clause_after(
        text, end, 40)
    return bool(_CONTEXT_RE.search(window))


def _span(field: str, text: str, start: int, end: int, signal: str) -> dict:
    return {"field": field, "start": start, "end": end,
            "text": text[start:end], "signal": signal}


def _dedupe_spans(spans: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for span in sorted(spans, key=lambda s: (s["field"], s["start"],
                                             -(s["end"] - s["start"]))):
        if any(span["field"] == other["field"]
               and span["start"] < other["end"]
               and other["start"] < span["end"] for other in kept):
            continue
        kept.append(span)
    return sorted(kept, key=lambda s: (0 if s["field"] == "title" else 1,
                                       s["start"], s["end"]))


class _Signal:
    __slots__ = ("status", "certainty", "scope", "span")

    def __init__(self, status, certainty, scope, span):
        self.status = status
        self.certainty = certainty
        self.scope = scope
        self.span = span


def _pattern_signals(title: str, description: str) -> dict[str, list[_Signal]]:
    signals: dict[str, list[_Signal]] = {name: [] for name in PATTERNS}
    for field, text in (("title", title), ("description", description)):
        if not text:
            continue
        for pattern, terms in _PATTERN_TERMS.items():
            for match in _PATTERN_RES[pattern].finditer(text):
                if re.match(r"[\s-]*(style|ish)\b",
                            text[match.end():match.end() + 8],
                            re.IGNORECASE):
                    # "Kosher-style" and "vegan-ish" explicitly stop
                    # short of the claim itself.
                    continue
                before = _clause_before(text, match.start())
                after = _clause_after(text, match.end())
                questioned = "?" in re.split(
                    r"[.;!\n]", text[match.end():match.end() + 48])[0]
                if questioned or _HEDGE_RE.search(
                        _segment_before(text, match.start(), 48)):
                    # A questioned or hedged claim states nothing:
                    # "Vegan options?" and "maybe vegan options" are
                    # unknown, not stated.
                    continue
                vocabulary = [term for terms in _PATTERN_TERMS.values()
                              for term in terms]
                negated = _negated_list(
                    _segment_before(text, match.start(), 72), vocabulary) \
                    or bool(_NEGATION_AFTER.search(after))
                if negated:
                    # A negated term needs no food context: "no halal
                    # options" and "not vegan" both state absence, and
                    # the negation itself is the statement.
                    signals[pattern].append(_Signal(
                        "stated_unavailable", "explicit", "unspecified",
                        _span(field, text, match.start(), match.end(),
                              pattern)))
                    continue
                if not _has_food_context(text, match.start(), match.end()):
                    continue
                nearby = before[-40:] + " " + after[:40]
                scope_all = bool(_ALL_RE.search(nearby)) and not re.search(
                    r"\boptions?\b", after[:24], re.IGNORECASE)
                status = "stated_all" if scope_all else "stated_available"
                signals[pattern].append(_Signal(
                    status, "explicit",
                    "all" if scope_all else "options",
                    _span(field, text, match.start(), match.end(), pattern)))
    return signals


def _resolve_pattern(signals: list[_Signal]) -> dict | None:
    if not signals:
        return None
    statuses = {s.status for s in signals}
    spans = _dedupe_spans([s.span for s in signals])
    if "stated_unavailable" in statuses and statuses & {
            "stated_available", "stated_all"}:
        return {"status": "conflicting", "certainty": "explicit",
                "scope": "unspecified", "spans": spans}
    if "stated_all" in statuses:
        chosen = [s for s in signals if s.status == "stated_all"]
        return {"status": "stated_all",
                "certainty": chosen[0].certainty, "scope": "all",
                "spans": _dedupe_spans([s.span for s in chosen])}
    if "stated_available" in statuses:
        chosen = [s for s in signals if s.status == "stated_available"]
        return {"status": "stated_available",
                "certainty": chosen[0].certainty, "scope": "options",
                "spans": _dedupe_spans([s.span for s in chosen])}
    return {"status": "stated_unavailable", "certainty": "explicit",
            "scope": "unspecified", "spans": spans}


_CONTAINS_RE = re.compile(
    r"\b(contains?|containing|made with|prepared with|ingredients?"
    r"(?:\s+include)?|includes?)\b", re.IGNORECASE)
_MAY_CONTAIN_RE = re.compile(
    r"\b(may contain|might contain|traces of|facility (?:that )?"
    r"(?:also )?(?:processes|handles)|shared equipment|"
    r"prepared in a (?:kitchen|facility) (?:that|with))\b",
    re.IGNORECASE)
_FREE_FROM_AFTER_RE = re.compile(
    r"^[\s-]*(free|friendly)\b", re.IGNORECASE)


def _allergen_term_matches(text: str):
    """Yield (allergen, term, match) for every allergen word in text."""
    for allergen in _ALLERGEN_TERMS:
        for match in _ALLERGEN_RES[allergen].finditer(text):
            term = " ".join(match.group(0).lower().replace("-", " ").split())
            yield allergen, term, match


def _is_false_friend(text: str, term: str, match) -> bool:
    before = text[max(0, match.start() - 16):match.start()].lower()
    after = text[match.end():match.end() + 16].lower()
    if term == "butter" and re.search(
            r"(peanut|almond|cashew|cocoa|shea)[\s-]+$", before):
        return True
    if term in ("peanut", "peanuts") and re.match(
            r"[\s-]+gallery\b", after):
        return True
    if term in ("egg", "eggs") and re.match(r"\s+(hunt|drop|toss)\b", after):
        return True
    if term == "fish" and re.match(r"\s+(tank|bowl)\b", after):
        return True
    if term == "cream" and re.search(r"(ice|sour|whipped)\s+$", before) \
            is None and not _has_food_context(text, match.start(), match.end()):
        return True
    return False


def _allergen_signals(title: str, description: str,
                      patterns: dict) -> dict[str, list[_Signal]]:
    signals: dict[str, list[_Signal]] = {name: [] for name in ALLERGENS}
    for field, text in (("title", title), ("description", description)):
        if not text:
            continue
        for allergen, term, match in _allergen_term_matches(text):
            if _is_false_friend(text, term, match):
                continue
            before = _segment_before(text, match.start(), 72)
            after = _clause_after(text, match.end(), 48)
            questioned = "?" in re.split(
                r"[.;!\n]", text[match.end():match.end() + 48])[0]
            if questioned:
                # A questioned allergen mention states nothing:
                # "Is the pizza peanut-free?" is unknown, not a claim.
                continue
            hedged = bool(_HEDGE_RE.search(
                _segment_before(text, match.start(), 48)))
            span = _span(field, text, match.start(), match.end(), allergen)
            free_suffix = _FREE_FROM_AFTER_RE.search(after)
            allergen_vocabulary = [t for terms in _ALLERGEN_TERMS.values()
                                   for t in terms]
            if free_suffix and _negated_list(before, allergen_vocabulary):
                # "Not peanut-free" is a warning, not a free-from
                # claim: the allergen may be present.
                signals[allergen].append(_Signal(
                    "may_contain", "explicit", "unspecified", span))
                continue
            if free_suffix and hedged:
                continue
            if free_suffix and term == "gluten":
                # Gluten-free is a dietary pattern, resolved there.
                # It is never evidence that food contains wheat.
                continue
            if free_suffix:
                # "peanut-free", "dairy-free": a stated free-from claim.
                # Gluten-free is a pattern, handled there; wheat itself
                # only gets implied absence, never a free-from claim
                # derived from the gluten wording.
                scope = "options" if re.search(
                    r"\boptions?\b", after[:32], re.IGNORECASE) \
                    else "facility" if re.search(
                        r"\bfacility\b", after[:32], re.IGNORECASE) \
                    else "unspecified"
                signals[allergen].append(_Signal(
                    "stated_free_from", "explicit", scope, span))
                continue
            if _MAY_CONTAIN_RE.search(before):
                signals[allergen].append(_Signal(
                    "may_contain", "explicit", "unspecified", span))
                continue
            if hedged:
                continue
            if _negated_list(before, allergen_vocabulary):
                if term == "gluten":
                    # "No gluten" / "without gluten" is not a wheat
                    # free-from claim.
                    continue
                scope = "options" if re.search(
                    r"\boptions?\b", after[:32], re.IGNORECASE) \
                    else "unspecified"
                signals[allergen].append(_Signal(
                    "stated_free_from", "explicit", scope, span))
                continue
            if _CONTAINS_RE.search(before[-56:]):
                signals[allergen].append(_Signal(
                    "stated_contains", "explicit", "unspecified", span))
                continue
            if term in _DISTINCTIVE or _has_food_context(
                    text, match.start(), match.end()):
                signals[allergen].append(_Signal(
                    "stated_contains", "named_ingredient",
                    "unspecified", span))
        # Typical-recipe inference from named dishes.
        for dish, allergens in _TYPICAL_RECIPE.items():
            for match in _DISH_RES[dish].finditer(text):
                if _NEGATION_BEFORE.search(
                        _clause_before(text, match.start())[-24:]):
                    continue
                for allergen in allergens:
                    signals[allergen].append(_Signal(
                        "likely_contains", "typical_recipe", "unspecified",
                        _span(field, text, match.start(), match.end(),
                              dish)))
    # Pattern implications, scope-respecting: only a stated-all pattern
    # says anything about the event as a whole.
    for pattern, allergens in _IMPLIED_ABSENT.items():
        entry = patterns.get(pattern)
        if entry and entry["status"] == "stated_all":
            for allergen in allergens:
                certainty = "ambiguous_term" if pattern == "nut_free" \
                    else "logical_implication"
                for span in entry["spans"]:
                    signals[allergen].append(_Signal(
                        "implied_absent", certainty, "all", dict(span)))
    dairy = patterns.get("dairy_free")
    if dairy and dairy["status"] == "stated_all":
        for span in dairy["spans"]:
            signals["milk"].append(_Signal(
                "stated_free_from", "explicit", "all", dict(span)))
    return signals


def _resolve_allergen(signals: list[_Signal]) -> dict | None:
    if not signals:
        return None
    by_status: dict[str, list[_Signal]] = {}
    for signal in signals:
        by_status.setdefault(signal.status, []).append(signal)
    contains = by_status.get("stated_contains", [])
    may = by_status.get("may_contain", [])
    free = by_status.get("stated_free_from", [])
    likely = by_status.get("likely_contains", [])
    implied = by_status.get("implied_absent", [])
    global_free = [s for s in free if s.scope != "options"]

    certainty_rank = {
        "explicit": 0,
        "named_ingredient": 1,
        "logical_implication": 2,
        "ambiguous_term": 3,
        "typical_recipe": 4,
    }
    scope_rank = {
        "all": 0,
        "facility": 1,
        "options": 2,
        "unspecified": 3,
    }

    def entry(status, chosen):
        certainty = min(
            (s.certainty for s in chosen),
            key=lambda c: certainty_rank.get(c, 99),
        )
        scope = min(
            (s.scope for s in chosen),
            key=lambda sc: scope_rank.get(sc, 99),
        )
        return {"status": status, "certainty": certainty, "scope": scope,
                "spans": _dedupe_spans([s.span for s in chosen])}

    if contains and global_free:
        return entry("conflicting", contains + global_free)
    if contains:
        return entry("stated_contains", contains)
    if may and global_free:
        return entry("conflicting", may + global_free)
    if may:
        return entry("may_contain", may)
    if free:
        # Explicit free-from text overrides typical-recipe inference:
        # dairy-free pizza is not likely to contain milk.
        return entry("stated_free_from", free)
    if implied:
        return entry("implied_absent", implied)
    if likely:
        return entry("likely_contains", likely)
    return None


def analyze_dietary(title: str, description: str) -> dict:
    """Dietary and allergen evidence in one event title and description.

    Returns only the patterns and allergens the text says something
    about, plus explicit unknown lists naming the rest. A reader can
    therefore tell "the listing does not say" apart from "the listing
    says no" without either being silently coerced into the other.
    """
    title = title or ""
    description = description or ""
    pattern_signals = _pattern_signals(title, description)
    patterns = {}
    for name in PATTERNS:
        resolved = _resolve_pattern(pattern_signals[name])
        if resolved is not None:
            patterns[name] = resolved
    # Vegan food is vegetarian food. The implication keeps the vegan
    # spans and says so in its certainty instead of posing as a
    # separate statement in the text.
    vegan = patterns.get("vegan")
    if vegan and vegan["status"] in ("stated_available", "stated_all") \
            and "vegetarian" not in patterns:
        patterns["vegetarian"] = {
            "status": vegan["status"],
            "certainty": "logical_implication",
            "scope": vegan["scope"],
            "spans": [dict(span) for span in vegan["spans"]],
        }
    allergen_signals = _allergen_signals(title, description, patterns)
    allergens = {}
    for name in ALLERGENS:
        resolved = _resolve_allergen(allergen_signals[name])
        if resolved is not None:
            allergens[name] = resolved
    return {
        "version": DIETARY_VERSION,
        "patterns": patterns,
        "allergens": allergens,
        "unknown_patterns": [n for n in PATTERNS if n not in patterns],
        "unknown_allergens": [n for n in ALLERGENS if n not in allergens],
        "notice": NOTICE,
    }


def _label(name: str) -> str:
    return name.replace("_", " ")


def dietary_summary(evidence: dict) -> list[str]:
    """Short human lines for what the text states, unknowns omitted."""
    lines = []
    for name in PATTERNS:
        entry = (evidence.get("patterns") or {}).get(name)
        if not entry:
            continue
        implied = " (implied by vegan)" if entry.get(
            "certainty") == "logical_implication" else ""
        if entry["status"] == "stated_all":
            lines.append(f"all food stated {_label(name)}{implied}")
        elif entry["status"] == "stated_available":
            lines.append(f"{_label(name)} options stated{implied}")
        elif entry["status"] == "stated_unavailable":
            lines.append(f"no {_label(name)} options stated")
        elif entry["status"] == "conflicting":
            lines.append(f"conflicting {_label(name)} statements")
    for name in ALLERGENS:
        entry = (evidence.get("allergens") or {}).get(name)
        if not entry:
            continue
        if entry["status"] == "stated_contains":
            lines.append(f"contains {_label(name)} (stated)")
        elif entry["status"] == "likely_contains":
            lines.append(f"likely contains {_label(name)} (typical recipe)")
        elif entry["status"] == "may_contain":
            lines.append(f"may contain {_label(name)} (stated)")
        elif entry["status"] == "stated_free_from":
            lines.append(f"{_label(name)}-free stated")
        elif entry["status"] == "implied_absent":
            lines.append(f"{_label(name)} implied absent, not stated free-from")
        elif entry["status"] == "conflicting":
            lines.append(f"conflicting {_label(name)} statements")
    return lines


def evaluate_dietary(evidence: dict, require_patterns=(),
                     avoid_allergens=()) -> dict:
    """Match one event's dietary evidence against a student's needs.

    The verdict is three-valued and safety-first. A requirement is met
    only by an explicit statement in the listing; unknown evidence
    yields an unknown verdict, never a match, and stated or likely
    allergen presence is a conflict. Unrecognized requirement names
    raise instead of being silently ignored.
    """
    require_patterns = tuple(require_patterns or ())
    avoid_allergens = tuple(avoid_allergens or ())
    bad = [n for n in require_patterns if n not in PATTERNS] \
        + [n for n in avoid_allergens if n not in ALLERGENS]
    if bad:
        raise ValueError(
            "unrecognized dietary requirement(s): " + ", ".join(bad))
    patterns = evidence.get("patterns") or {}
    allergens = evidence.get("allergens") or {}
    results = []
    for name in require_patterns:
        entry = patterns.get(name)
        if entry is None:
            reason = f"listing does not state {_label(name)} options"
            if name == "vegan" and patterns.get("plant_based"):
                reason += "; plant-based is stated, which is not vegan"
            results.append({"requirement": name, "kind": "pattern",
                            "result": "unknown", "reason": reason})
        elif entry["status"] in ("stated_available", "stated_all"):
            results.append({
                "requirement": name, "kind": "pattern",
                "result": "matches_stated",
                "reason": f"{_label(name)} stated in the listing"})
        elif entry["status"] == "stated_unavailable":
            results.append({
                "requirement": name, "kind": "pattern",
                "result": "conflicts",
                "reason": f"listing states no {_label(name)} options"})
        else:
            results.append({
                "requirement": name, "kind": "pattern",
                "result": "conflicts",
                "reason": f"listing makes conflicting {_label(name)} "
                          "statements"})
    for name in avoid_allergens:
        entry = allergens.get(name)
        if entry is None:
            reason = (f"listing does not state whether food "
                      f"contains {_label(name)}")
            # A related pattern statement is relevant evidence, but
            # its scope or wording still falls short of a free-from
            # claim for this allergen, so the verdict stays unknown
            # and the reason says why.
            related = {
                "peanut": ("nut_free", "nut-free wording does not name "
                           "peanuts specifically"),
                "tree_nut": ("nut_free", "nut-free wording does not "
                             "name tree nuts specifically"),
                "milk": ("dairy_free", "dairy-free options are stated, "
                         "not that all food is milk-free"),
                "wheat": ("gluten_free", "gluten-free options are "
                          "stated, which is not a wheat free-from claim"),
            }.get(name)
            if related and patterns.get(related[0], {}).get(
                    "status") in ("stated_available", "stated_all"):
                reason = related[1]
            results.append({
                "requirement": name, "kind": "allergen",
                "result": "unknown", "reason": reason})
        elif entry["status"] == "stated_free_from" \
                and entry.get("scope") != "options":
            results.append({
                "requirement": name, "kind": "allergen",
                "result": "matches_stated",
                "reason": f"listing states a {_label(name)}-free claim"})
        elif entry["status"] in ("stated_free_from", "implied_absent"):
            results.append({
                "requirement": name, "kind": "allergen",
                "result": "unknown",
                "reason": f"listing does not state all food is "
                          f"{_label(name)}-free"})
        else:
            wording = {
                "stated_contains": "states food contains",
                "likely_contains": "names food that typically contains",
                "may_contain": "states food may contain",
                "conflicting": "makes conflicting statements about",
            }[entry["status"]]
            results.append({
                "requirement": name, "kind": "allergen",
                "result": "conflicts",
                "reason": f"listing {wording} {_label(name)}"})
    if not results:
        verdict = "no_requirements"
    elif any(r["result"] == "conflicts" for r in results):
        verdict = "conflicts"
    elif any(r["result"] == "unknown" for r in results):
        verdict = "unknown"
    else:
        verdict = "matches_stated"
    return {"verdict": verdict, "results": results, "notice": NOTICE}
