"""Food-quality signals for heuristic ranking.

heuristic_ranking_score = P(free food) x quality_score

quality_score blends: how good the food sounds (cuisine keywords) and
how much of it there is (meal vs snack words). All weights are
transparent and tunable in one place. Scarcity and RSVP phrases are
NOT quality signals: they are access caveats, handled by the evidence
layer below and reported as neutral flags, never as extra value.

The score is a heuristic ranking score, not a measured expected
value: its utility has not been empirically verified, so it orders
candidates for review and never states what an event is worth.

The evidence layer (analyze_evidence) reads the same text separately
from the quality score. It answers a different question than the
trained classifier: what does the text itself actually say about a
complimentary offer, who may take it, and what could prevent that.
The classifier probability stays one candidate signal; deterministic
evidence decides the explicit categories, and the two are combined in
combine_offer_likelihood.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .dietary import DIETARY_VERSION, dietary_config_hash

# Cuisine / item keywords -> desirability weight. Higher = better spread.
CUISINE_WEIGHTS = {
    "pizza": 1.00,
    "bbq": 0.95,
    "barbecue": 0.95,
    "tacos": 0.95,
    "sushi": 0.90,
    "wings": 0.90,
    "chipotle": 0.90,
    "boba": 0.85,
    "bubble tea": 0.85,
    "burgers": 0.85,
    "shawarma": 0.85,
    "biryani": 0.85,
    "dumplings": 0.80,
    "ramen": 0.80,
    "sandwiches": 0.75,
    "subs": 0.75,
    "bagels": 0.70,
    "donuts": 0.70,
    "doughnuts": 0.70,
    "ice cream": 0.70,
    "pasta": 0.70,
    "fried chicken": 0.80,
    "street cart": 0.85,
    "empanadas": 0.75,
    "samosas": 0.70,
    "spring rolls": 0.65,
    "cookies": 0.55,
    "brownies": 0.55,
    "cupcakes": 0.55,
    "popcorn": 0.45,
    "chips": 0.45,
    "soda": 0.40,
    "coffee": 0.50,
}

MEAL_WORDS = {"dinner": 0.25, "lunch": 0.25, "brunch": 0.20, "catered": 0.25,
              "full meal": 0.25, "buffet": 0.25, "feast": 0.25}
SNACK_WORDS = {"light refreshments": -0.25, "snacks": -0.15,
               "refreshments will be served": -0.10, "light snacks": -0.20}


def _word_variants(phrase: str) -> set[str]:
    """Singular and plural forms of a keyword phrase.

    Only the last word inflects: "spring rolls" also matches "spring
    roll", "cookies" also matches "cookie", and "pizza" also matches
    "pizzas". A trailing verb form ("catered", "refreshments will be
    served") has no plural and yields only itself.
    """
    words = phrase.split()
    last = words[-1]
    variants = {phrase}
    if last.endswith("ies"):
        variants.add(" ".join(words[:-1] + [last[:-3] + "ie"]))
    elif last.endswith(("ches", "shes", "sses", "xes", "zes")):
        variants.add(" ".join(words[:-1] + [last[:-2]]))
    elif last.endswith("s"):
        variants.add(" ".join(words[:-1] + [last[:-1]]))
    elif not last.endswith("ed"):
        plural = last + ("es" if last.endswith(("ch", "sh", "s", "x", "z"))
                         else "s")
        variants.add(" ".join(words[:-1] + [plural]))
    return variants


def _variant_map(keywords) -> dict[str, str]:
    """Every singular/plural variant mapped back to its keyword."""
    variants: dict[str, str] = {}
    for keyword in keywords:
        for variant in _word_variants(keyword):
            variants.setdefault(variant, keyword)
    return variants


# One food vocabulary drives the quality score, the mention check,
# and the offer patterns below, in singular and plural form apart
# from the ambiguous singulars named further down. A fork
# that adds a cuisine keyword here gets its quality weight, its
# "free <food>" offer wording, and its negation wording together,
# instead of a food the score values but the evidence layer cannot
# read as an offer.
CUISINE_VARIANTS = _variant_map(CUISINE_WEIGHTS)
MEAL_VARIANTS = _variant_map(MEAL_WORDS)
SNACK_VARIANTS = _variant_map(SNACK_WORDS)

# Generic food nouns that carry no cuisine weight but still name an
# offer in "free breakfast", "lunch will be provided", and the like.
GENERIC_OFFER_NOUNS = (
    "food", "lunch", "dinner", "brunch", "breakfast", "snack",
    "snacks", "meal", "meals", "refreshment", "refreshments",
    "drink", "drinks", "beverage", "beverages",
)

# Singular forms whose common non-food senses would fabricate an
# offer: a chip design workshop, a wing of the museum, and a sub for
# the teacher are not food. The plurals (chips, wings, subs) keep
# their offer reading, and the singulars still count toward the
# quality score, where a bare mention is all they claim.
AMBIGUOUS_SINGULAR_OFFER_NOUNS = frozenset({"chip", "wing", "sub"})

_OFFER_NOUNS = sorted(
    (set(CUISINE_VARIANTS) | set(GENERIC_OFFER_NOUNS))
    - AMBIGUOUS_SINGULAR_OFFER_NOUNS
)

# Explicit-offer phrasings derived from the vocabulary above: a food
# named as free, provided, or to be served is a stated offer, the
# same reading "free pizza" and "food provided" always had, now for
# every food the score knows. Negation, pricing, and bring-your-own
# wording still contradict it in analyze_evidence.
FREE_FOOD_PATTERNS = sorted(
    {f"free {noun}" for noun in _OFFER_NOUNS}
    | {f"{noun} provided" for noun in _OFFER_NOUNS}
    | {f"{noun} will be provided" for noun in _OFFER_NOUNS}
    | {f"{noun} will be served" for noun in _OFFER_NOUNS}
)


def _phrase_pattern(phrase: str) -> str:
    """Regex for a keyword phrase, allowing hyphens between words."""
    return r"[\s-]".join(re.escape(word) for word in phrase.split())


def _alternation(phrases) -> str:
    return "|".join(_phrase_pattern(p)
                    for p in sorted(phrases, key=len, reverse=True))


def canonical_variant(variants: dict[str, str], matched: str) -> str:
    """The keyword a matched variant belongs to ("taco" -> "tacos")."""
    return variants[" ".join(matched.lower().replace("-", " ").split())]


# Whole words only: "subs" inside "substance", "wings" inside
# "drawings", and "soda" inside "sodality" are not food, and a
# singular "taco" is the same signal as "tacos".
FOOD_RE = re.compile(r"\b(?:" + _alternation(CUISINE_VARIANTS) + r")\b")
MEAL_RE = re.compile(r"\b(?:" + _alternation(MEAL_VARIANTS) + r")\b")
SNACK_RE = re.compile(r"\b(?:" + _alternation(SNACK_VARIANTS) + r")\b")
FREE_RE = re.compile(r"\b(?:" + _alternation(FREE_FOOD_PATTERNS) + r")\b")

# The digest ranking threshold, defined once here so it is versioned
# with the rest of the ranking recipe instead of floating as a bare
# default in digest.rank.
RANK_MIN_PROB = 0.5


def _canonical_hash(value) -> str:
    """SHA-256 of a canonical JSON encoding; the same value always hashes alike."""
    import hashlib
    import json
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf8")
    ).hexdigest()


def ranking_config_hash(config=None) -> str:
    """Immutable hash of the threshold and ranking recipe."""
    if config is None:
        config = RANKING_CONFIG
    return _canonical_hash(config)


def quality_score(text: str) -> tuple[float, list[str]]:
    """Return (score in [0, 1.5], matched keywords)."""
    t = text.lower()
    score = 0.45  # prior: an average free-food mention
    hits: list[str] = []
    for m in FOOD_RE.finditer(t):
        keyword = canonical_variant(CUISINE_VARIANTS, m.group(0))
        w = CUISINE_WEIGHTS[keyword]
        score = max(score, 0.35 + 0.65 * w)
        hits.append(keyword)
    # Each distinct meal/snack signal counts once: a title and
    # description both saying "dinner" describe one meal, not two.
    # Distinct signals still stack (dinner plus catered plus buffet).
    meal_hits = {canonical_variant(MEAL_VARIANTS, m.group(0))
                 for m in MEAL_RE.finditer(t)}
    score += sum(MEAL_WORDS[word] for word in meal_hits)
    hits.extend(meal_hits)
    snack_hits = {canonical_variant(SNACK_VARIANTS, m.group(0))
                  for m in SNACK_RE.finditer(t)}
    score += sum(SNACK_WORDS[word] for word in snack_hits)
    hits.extend(snack_hits)
    return min(max(score, 0.05), 1.5), sorted(set(hits))


def free_food_keywords(text: str) -> list[str]:
    t = text.lower()
    return sorted({" ".join(m.group(0).replace("-", " ").split())
                   for m in FREE_RE.finditer(t)})


def heuristic_ranking_score(probability: float, text: str) -> tuple[float, float, list[str]]:
    """Return (heuristic_ranking_score, quality, keywords)."""
    q, kw = quality_score(text)
    return probability * q, q, kw


# Compatibility alias: the earlier name survives for existing callers.
# The public label is heuristic ranking score (see docs/EVIDENCE.md).
expected_value = heuristic_ranking_score


# ---------------------------------------------------------------------------
# Structured evidence inference.
#
# Categories are derived solely from the event title/description text.
# The patterns are deliberately narrow (high precision): each one names
# an explicit statement a reader could point at, not a vibe. A food noun
# by itself is only an indirect mention, and a mention is insufficient
# evidence of a complimentary offer.
# ---------------------------------------------------------------------------

EXPLICIT_COMPLIMENTARY = "explicit_complimentary_offer"
INDIRECT_MENTION = "indirect_mention"
PRICED_SALE = "priced_sale"
BRING_YOUR_OWN = "bring_your_own"
NEGATED_OFFER = "negated_offer"
RESTRICTED_ELIGIBILITY = "restricted_eligibility"
RSVP_PREREQUISITE = "rsvp_prerequisite"
LIMITED_QUANTITY = "limited_quantity"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"

# Categories that travel with an event as neutral access/quality flags.
CAVEAT_CATEGORIES = (
    PRICED_SALE,
    BRING_YOUR_OWN,
    NEGATED_OFFER,
    RESTRICTED_ELIGIBILITY,
    RSVP_PREREQUISITE,
    LIMITED_QUANTITY,
)
# Categories that directly contradict a complimentary offer.
HARD_NEGATIVE_CATEGORIES = (PRICED_SALE, BRING_YOUR_OWN, NEGATED_OFFER)

# The same offer vocabulary as FREE_FOOD_PATTERNS, so "complimentary
# tacos" and "tacos on us" read as offers just as "complimentary
# lunch" and "brunch is on us" always did.
_FOOD_NOUN = r"(?:" + _alternation(_OFFER_NOUNS) + r")"

EXPLICIT_OFFER_RE = re.compile(
    r"\bcomplimentary\b[^.;]{0,40}\b" + _FOOD_NOUN + r"\b"
    r"|\b" + _FOOD_NOUN + r"\b[^.;]{0,25}\bon (us|the house)\b",
)
PRICED_SALE_RE = re.compile(
    r"\bsold\b|\bfor sale\b|\bfor purchase\b|\bavailable for purchase\b"
    r"|\$\s?\d|\bcash only\b",
)
BRING_YOUR_OWN_RE = re.compile(
    r"\bbring your own\b|\bbyob?\b|\bpack your own\b"
    r"|\bbring a (bagged )?lunch\b",
)
# Negation covers the same vocabulary: "no tacos" and "tacos will
# not be served" contradict an offer as plainly as "no pizza" did.
_NEGATED_NOUN = _FOOD_NOUN
NEGATED_OFFER_RE = re.compile(
    r"\bno " + _NEGATED_NOUN + r"\b"
    # Negation after the food words negates just as surely as negation
    # before them: "free pizza will not be served", "boba won't be
    # provided", "complimentary lunch will no longer be provided".
    # The clause bound keeps a negation in the next clause from
    # reaching back, and "not just/only" is emphasis, not negation.
    r"|\b" + _NEGATED_NOUN + r"\b[^.;,]{0,20}?"
    r"\b(will not|won't|is not|isn't|are not|aren't|was not|were not|"
    r"will no longer|no longer|not)\b(?!\s+(just|only)\b)"
    r"[^.;,]{0,15}?\b(served|provided|included|available|offered|free)\b"
    r"|\bno longer\b[^.;,]{0,30}?\b(free|complimentary)\b"
    r"[^.;,]{0,15}?\b" + _NEGATED_NOUN + r"\b",
)
_ROLE = (r"(members?|officers?|majors?|seniors?|juniors?|sophomores?|"
         r"first[- ]years?|grad(uate)? students?|faculty|staff|residents?|"
         r"e[- ]?board|board members?|volunteers?|club members?)")
RESTRICTED_ELIGIBILITY_RE = re.compile(
    r"\b" + _ROLE + r"\s+only\b"
    r"|\bonly (open )?to\b|\brestricted to\b|\bmembers[- ]only\b"
    r"|\bopen exclusively to\b|\bexclusively for\b"
    r"|\bmust be a (member|major)\b",
)
RSVP_PREREQUISITE_RE = re.compile(
    r"\brsvp\b[^.;]{0,25}\b(required|needed|necessary)\b"
    r"|\bmust rsvp\b|\bregistration (is )?required\b|\bmust register\b"
    r"|\bsign[- ]?up required\b|\bpre[- ]?registration required\b",
)
LIMITED_QUANTITY_RE = re.compile(
    r"\bwhile supplies last\b|\bwhile it lasts\b|\bsupplies are limited\b"
    r"|\blimited (quantities|quantity|availability|supplies)\b"
    r"|\bfirst \d+\b|\bfirst come\b"
    r"|\bonly \d+ (spots|seats|servings|portions)\b",
)
GENERIC_FOOD_RE = re.compile(
    r"\b(food|refreshments?|snacks?|lunch|dinner|breakfast|brunch|meals?|"
    r"drinks?|beverages?|coffee)\b",
)

# Case-insensitive copies of the evidence patterns, for span
# extraction over the original text: a span quotes the source
# exactly, so matching must not lowercase it first.
_FREE_SPAN_RE = re.compile(FREE_RE.pattern, re.IGNORECASE)
_EXPLICIT_OFFER_SPAN_RE = re.compile(EXPLICIT_OFFER_RE.pattern, re.IGNORECASE)
_PRICED_SALE_SPAN_RE = re.compile(PRICED_SALE_RE.pattern, re.IGNORECASE)
_BRING_YOUR_OWN_SPAN_RE = re.compile(BRING_YOUR_OWN_RE.pattern, re.IGNORECASE)
_NEGATED_OFFER_SPAN_RE = re.compile(NEGATED_OFFER_RE.pattern, re.IGNORECASE)
_RESTRICTED_SPAN_RE = re.compile(RESTRICTED_ELIGIBILITY_RE.pattern, re.IGNORECASE)
_RSVP_SPAN_RE = re.compile(RSVP_PREREQUISITE_RE.pattern, re.IGNORECASE)
_LIMITED_SPAN_RE = re.compile(LIMITED_QUANTITY_RE.pattern, re.IGNORECASE)

# Hedged or idiomatic phrasing that mentions food without stating an
# offer. These spans flag ambiguity for review; they never count as
# an offer on their own.
_UNCERTAIN_SPAN_RE = re.compile(
    r"\bfood for thought\b|\bmaybe\b|\bpossibly\b|\bmight\b|\bcould be\b"
    r"|\bnot sure\b|\bTBD\b|\bto be determined\b|\bto be confirmed\b"
    r"|\bstill confirming\b|\btentative\b|\bwe hope\b",
    re.IGNORECASE,
)

_NEGATION_WORD_RE = re.compile(
    r"\b(no|not|never|none|without|no longer|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|can't)\b",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARIES = ".;!?,\n"


_NO_LONGER_OFFER_RE = re.compile(
    r"\bno longer\s+(offering|serving|providing|giving|having)\s+$",
    re.IGNORECASE,
)


def _negation_start(text: str, start: int, window: int = 16) -> int | None:
    """Start of a negation word scoping over the match at `start`.

    Looks back at most `window` characters, stopping at a clause
    boundary, so "no" in one clause never negates an offer in the
    next ("No cover charge, free pizza" stays an offer). Returns None
    when no negation word scopes over the match.
    """
    # "We are no longer offering free pizza": the negation sits just
    # past the short window, but the offering verb ties it directly
    # to the match, so it scopes over the offer.
    wide_begin = max(0, start - 40)
    wide = text[wide_begin:start]
    cut = max(wide.rfind(c) for c in _CLAUSE_BOUNDARIES)
    if cut >= 0:
        wide_begin += cut + 1
        wide = wide[cut + 1:]
    no_longer = _NO_LONGER_OFFER_RE.search(wide)
    if no_longer is not None:
        return wide_begin + no_longer.start()
    begin = max(0, start - window)
    segment = text[begin:start]
    cut = max(segment.rfind(c) for c in _CLAUSE_BOUNDARIES)
    if cut >= 0:
        begin += cut + 1
        segment = segment[cut + 1:]
    found = list(_NEGATION_WORD_RE.finditer(segment))
    if not found:
        return None
    return begin + found[-1].start()


def _question_end(text: str, end: int) -> int | None:
    """End offset just past a "?" questioning the match, or None.

    Only a question mark in the same clause counts: the next
    non-space character after the match must be "?".
    """
    tail = text[end:end + 3]
    stripped = tail.lstrip(" ")
    if stripped.startswith("?"):
        return end + (len(tail) - len(stripped)) + 1
    return None


_POST_NEGATION_RE = re.compile(
    r"\s*(will not|won't|is not|isn't|are not|aren't|was not|were not|"
    r"will no longer|no longer|not)\b(?!\s+(just|only)\b)"
    r"[^.;,]{0,15}?\b(served|provided|included|available|offered)\b",
    re.IGNORECASE,
)


def _post_negation_end(text: str, end: int) -> int | None:
    """End offset just past a negation stated after the match, or None.

    "Free pizza will not be served" negates the offer after naming
    it. Only a negation that follows the match immediately, inside
    the same clause, counts: "Free pizza, not wings, will be served"
    and "Free pizza not just for members" stay offers.
    """
    match = _POST_NEGATION_RE.match(text, end)
    return match.end() if match is not None else None


def _offer_match_kinds(text: str) -> tuple[bool, bool, bool]:
    """Classify offer-pattern matches as genuine, negated, or questioned.

    A match scoped by a negation word ("no free pizza", "free pizza
    will not be served", "no longer offering free pizza") is negated
    evidence, not an offer. A match phrased as a question ("Free
    food?") states nothing, so it counts as neither.
    """
    genuine = negated = questioned = False
    for regex in (FREE_RE, EXPLICIT_OFFER_RE):
        for m in regex.finditer(text):
            if (_negation_start(text, m.start()) is not None
                    or _post_negation_end(text, m.end()) is not None):
                negated = True
            elif _question_end(text, m.end()) is not None:
                questioned = True
            else:
                genuine = True
    return genuine, negated, questioned

# Evidence-only likelihoods. An explicit offer is strong evidence but
# never 1.0: the text alone cannot guarantee food is complimentary or
# still available when a student arrives.
_LIKELIHOOD_EXPLICIT = 0.9
_LIKELIHOOD_NEGATED = 0.05
_LIKELIHOOD_MENTION_ONLY = 0.2
_LIKELIHOOD_NO_EVIDENCE = 0.1
_LIKELIHOOD_ABSTAIN = 0.5
# With insufficient evidence, no classifier confidence may push the
# combined likelihood across the digest's 0.5 ranking threshold.
_INSUFFICIENT_CAP = 0.45
_EVIDENCE_WEIGHT = 0.65

# The ranking recipe, frozen as data so its hash is immutable: changing
# any value here changes the hash, and the hash recorded in a snapshot
# always names the exact threshold and weights that ranked that snapshot.
RANKING_CONFIG = {
    "recipe": "heuristic ranking score = offer likelihood x food quality weight",
    "min_prob": RANK_MIN_PROB,
    "evidence_weight": _EVIDENCE_WEIGHT,
    "insufficient_cap": _INSUFFICIENT_CAP,
    "likelihoods": {"explicit": _LIKELIHOOD_EXPLICIT, "negated": _LIKELIHOOD_NEGATED,
                    "mention_only": _LIKELIHOOD_MENTION_ONLY,
                    "no_evidence": _LIKELIHOOD_NO_EVIDENCE,
                    "abstain": _LIKELIHOOD_ABSTAIN},
    "cuisine_weights": CUISINE_WEIGHTS,
    "meal_words": MEAL_WORDS,
    "snack_words": SNACK_WORDS,
    # The derived offer phrasings are part of the recipe: changing
    # the vocabulary changes which listings read as explicit offers,
    # so the hash recorded in a snapshot must change with it.
    "free_food_patterns": FREE_FOOD_PATTERNS,
    # The dietary and allergen vocabulary scored alongside the ranking
    # is part of the recipe too: changing what counts as a stated
    # vegan option or a likely allergen changes the published record,
    # so the snapshot hash must change with it.
    "dietary_evidence": {"version": DIETARY_VERSION,
                         "config_sha256": dietary_config_hash()},
}


@dataclass(frozen=True)
class EvidenceAssessment:
    """What the event text itself says, kept apart from the classifier."""

    categories: tuple[str, ...]
    caveats: tuple[str, ...]
    eligibility: str  # "general" | "restricted" | "unspecified"
    status: str  # "scored" | "uncertain" | "insufficient_evidence"
    offer_likelihood: float


def analyze_evidence(text: str) -> EvidenceAssessment:
    """Classify the offer evidence in an event title/description.

    Positive and negative evidence together is a conflict: the result
    abstains with status "uncertain" instead of picking a side.
    Eligibility is a neutral flag, not a score: a restricted offer is
    still an offer, and a general one still needs the evidence above.
    """
    t = text.lower()
    found: list[str] = []
    genuine_offer, negated_offer, _ = _offer_match_kinds(t)
    if genuine_offer:
        found.append(EXPLICIT_COMPLIMENTARY)
    if negated_offer:
        found.append(NEGATED_OFFER)
    if PRICED_SALE_RE.search(t):
        found.append(PRICED_SALE)
    if BRING_YOUR_OWN_RE.search(t):
        found.append(BRING_YOUR_OWN)
    if NEGATED_OFFER_RE.search(t):
        found.append(NEGATED_OFFER)
    if RESTRICTED_ELIGIBILITY_RE.search(t):
        found.append(RESTRICTED_ELIGIBILITY)
    if RSVP_PREREQUISITE_RE.search(t):
        found.append(RSVP_PREREQUISITE)
    if LIMITED_QUANTITY_RE.search(t):
        found.append(LIMITED_QUANTITY)
    food_mentioned = bool(FOOD_RE.search(t) or GENERIC_FOOD_RE.search(t))
    if food_mentioned and EXPLICIT_COMPLIMENTARY not in found:
        found.append(INDIRECT_MENTION)

    caveats = tuple(c for c in found if c in CAVEAT_CATEGORIES)
    positive = EXPLICIT_COMPLIMENTARY in found
    negative = any(c in found for c in HARD_NEGATIVE_CATEGORIES)

    if RESTRICTED_ELIGIBILITY in found:
        eligibility = "restricted"
    elif positive:
        eligibility = "general"
    else:
        eligibility = "unspecified"

    if positive and negative:
        status, likelihood = "uncertain", _LIKELIHOOD_ABSTAIN
    elif positive:
        status, likelihood = "scored", _LIKELIHOOD_EXPLICIT
    elif negative:
        status, likelihood = "scored", _LIKELIHOOD_NEGATED
    else:
        found.append(INSUFFICIENT_EVIDENCE)
        status = "insufficient_evidence"
        likelihood = (_LIKELIHOOD_MENTION_ONLY if INDIRECT_MENTION in found
                      else _LIKELIHOOD_NO_EVIDENCE)

    order = (EXPLICIT_COMPLIMENTARY, INDIRECT_MENTION, PRICED_SALE,
             BRING_YOUR_OWN, NEGATED_OFFER, RESTRICTED_ELIGIBILITY,
             RSVP_PREREQUISITE, LIMITED_QUANTITY, INSUFFICIENT_EVIDENCE)
    categories = tuple(sorted(set(found), key=order.index))
    return EvidenceAssessment(categories=categories, caveats=caveats,
                              eligibility=eligibility, status=status,
                              offer_likelihood=likelihood)


def combine_offer_likelihood(ml_probability: float,
                             assessment: EvidenceAssessment) -> float:
    """Combine the classifier signal with the text evidence.

    The classifier is one candidate signal, weighted below the
    deterministic evidence and never treated as proof: explicit
    evidence carries the result when the two disagree, a conflict
    abstains at the neutral midpoint, and a bare mention stays under
    the ranking threshold however confident the classifier is.
    """
    ml = min(max(float(ml_probability), 0.0), 1.0)
    if assessment.status == "uncertain":
        return _LIKELIHOOD_ABSTAIN
    combined = _EVIDENCE_WEIGHT * assessment.offer_likelihood + (1 - _EVIDENCE_WEIGHT) * ml
    if assessment.status == "insufficient_evidence":
        combined = min(combined, _INSUFFICIENT_CAP)
    return round(min(max(combined, 0.01), 0.99), 6)


# ---------------------------------------------------------------------------
# Conservative evidence-span extraction.
#
# A category says what the text claims; a span shows where it claims
# it. Each span quotes its source field exactly at recorded character
# offsets, so a reader can check the quote against the event instead
# of trusting the label. Offsets are character offsets into the
# Python string, which round-trip through UTF-8 unchanged as text.
# A span is matched evidence, never a model explanation: it says only
# that these words appear here. Hedged phrasing ("maybe", "food for
# thought") is surfaced as an uncertainty span for review; it does not
# change the offer verdict on its own.
# ---------------------------------------------------------------------------

SPAN_LABELS = ("offer", "negation", "payment", "restriction", "uncertainty")


@dataclass(frozen=True)
class EvidenceSpan:
    """One literal quote from an event title or description."""

    label: str  # "offer" | "negation" | "payment" | "restriction" | "uncertainty"
    category: str  # the evidence category this quote supports
    text: str  # exact source substring, never paraphrased
    start: int  # character offset into the source field, inclusive
    end: int  # character offset into the source field, exclusive
    field: str  # "title" | "description" | "text"

    def to_dict(self) -> dict:
        return {"label": self.label, "category": self.category,
                "text": self.text, "start": self.start, "end": self.end,
                "field": self.field}

    @classmethod
    def from_dict(cls, value: dict) -> "EvidenceSpan":
        return cls(label=value["label"], category=value["category"],
                   text=value["text"], start=int(value["start"]),
                   end=int(value["end"]), field=value["field"])


def _spans_for_field(text: str, field: str) -> tuple[EvidenceSpan, ...]:
    """All evidence spans in one source field, deduplicated."""
    candidates: list[EvidenceSpan] = []
    for regex in (_FREE_SPAN_RE, _EXPLICIT_OFFER_SPAN_RE):
        for m in regex.finditer(text):
            neg = _negation_start(text, m.start())
            if neg is not None:
                candidates.append(EvidenceSpan(
                    "negation", NEGATED_OFFER, text[neg:m.end()],
                    neg, m.end(), field))
                continue
            post_neg = _post_negation_end(text, m.end())
            if post_neg is not None:
                candidates.append(EvidenceSpan(
                    "negation", NEGATED_OFFER, text[m.start():post_neg],
                    m.start(), post_neg, field))
                continue
            qend = _question_end(text, m.end())
            if qend is not None:
                candidates.append(EvidenceSpan(
                    "uncertainty", INSUFFICIENT_EVIDENCE,
                    text[m.start():qend], m.start(), qend, field))
                continue
            candidates.append(EvidenceSpan(
                "offer", EXPLICIT_COMPLIMENTARY, m.group(0),
                m.start(), m.end(), field))
    for regex, label, category in (
            (_PRICED_SALE_SPAN_RE, "payment", PRICED_SALE),
            (_BRING_YOUR_OWN_SPAN_RE, "negation", BRING_YOUR_OWN),
            (_NEGATED_OFFER_SPAN_RE, "negation", NEGATED_OFFER),
            (_RESTRICTED_SPAN_RE, "restriction", RESTRICTED_ELIGIBILITY),
            (_RSVP_SPAN_RE, "restriction", RSVP_PREREQUISITE),
            (_LIMITED_SPAN_RE, "restriction", LIMITED_QUANTITY),
            (_UNCERTAIN_SPAN_RE, "uncertainty", INSUFFICIENT_EVIDENCE)):
        for m in regex.finditer(text):
            candidates.append(EvidenceSpan(label, category, m.group(0),
                                           m.start(), m.end(), field))
    return _dedupe_spans(candidates)


def _dedupe_spans(candidates: list[EvidenceSpan]) -> tuple[EvidenceSpan, ...]:
    """Collapse repeated and overlapping matches to one span each.

    Matches are ordered by start, longest first at the same start;
    a match that overlaps one already kept is dropped. Two separate
    occurrences of the same words are two spans: they point at
    different source text. Only the same span twice, or two patterns
    matching the same words, collapse to one.
    """
    ordered = sorted(candidates,
                     key=lambda s: (s.start, -(s.end - s.start),
                                    s.label, s.category))
    kept: list[EvidenceSpan] = []
    for span in ordered:
        if any(span.start < other.end and other.start < span.end
               for other in kept):
            continue
        kept.append(span)
    return tuple(sorted(kept, key=lambda s: (s.start, s.end)))


def extract_evidence_spans(title: str, description: str) -> tuple[EvidenceSpan, ...]:
    """Literal evidence spans in an event title and description.

    Returns spans in field order (title first), each quoting its
    source field exactly at recorded character offsets. An empty
    source yields no spans, and no span is ever invented: every span
    text is a literal slice of the title or description given.
    """
    spans = list(_spans_for_field(title or "", "title"))
    spans.extend(_spans_for_field(description or "", "description"))
    return tuple(spans)
