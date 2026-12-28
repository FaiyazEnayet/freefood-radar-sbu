"""Daily digest: score events, rank by heuristic ranking score, render markdown."""

from __future__ import annotations

import os
from datetime import date, datetime

from . import dietary, features
from .features import RANK_MIN_PROB
from .models import Event

HERE = os.path.dirname(os.path.abspath(__file__))


def score_events(events: list[Event], model) -> list[Event]:
    """Attach offer likelihood, evidence, keywords, and heuristic ranking score.

    The ranking probability is the likelihood of a complimentary offer:
    the classifier probability combined with the deterministic evidence
    in the event text (features.combine_offer_likelihood). Access and
    quality caveats ride along as separate neutral flags; they never
    raise or lower the score.
    """
    from .classifier import predict_proba

    texts = [e.text() for e in events]
    probas = predict_proba(model, texts) if texts else []
    for ev, p in zip(events, probas):
        assessment = features.analyze_evidence(ev.text())
        likelihood = features.combine_offer_likelihood(float(p), assessment)
        ev.food_probability = likelihood
        ev.offer_likelihood = likelihood
        ev.evidence_categories = list(assessment.categories)
        ev.access_caveats = list(assessment.caveats)
        ev.eligibility = assessment.eligibility
        ev.evidence_status = assessment.status
        ev.evidence_spans = [s.to_dict() for s in features.extract_evidence_spans(
            ev.title, ev.description)]
        ev.dietary_evidence = dietary.analyze_dietary(ev.title, ev.description)
        ev_value, quality, kw = features.heuristic_ranking_score(likelihood, ev.text())
        ev.score = float(ev_value)
        ev.food_keywords = kw + features.free_food_keywords(ev.text())
        ev.food_keywords = sorted(set(ev.food_keywords))
    return events


def rank(events: list[Event], min_prob: float = RANK_MIN_PROB) -> list[Event]:
    """Keep likely free-food events, ranked by heuristic ranking score.

    Events whose evidence conflicts (status "uncertain") abstain: they
    are held out of the ranking for review instead of being guessed at.
    """
    kept = [e for e in events
            if e.food_probability >= min_prob and e.evidence_status != "uncertain"]
    return sorted(kept, key=lambda e: e.score, reverse=True)


def render_digest(events: list[Event], day: date | None = None) -> str:
    day = day or date.today()
    lines = [
        f"# Free Food Radar - {day.strftime('%A, %B %d, %Y')}",
        "",
        f"{len(events)} likely free-food events, ranked by heuristic ranking score "
        "(offer likelihood x food quality weight).",
        "",
    ]
    for i, e in enumerate(events, 1):
        when = e.starts_at.strftime("%I:%M %p") if e.starts_at else "time TBA"
        where = e.location or "location TBA"
        kw = ", ".join(e.food_keywords[:5]) if e.food_keywords else "free food"
        dietary_lines = dietary.dietary_summary(e.dietary_evidence or {})
        dietary_note = ""
        if dietary_lines:
            dietary_note = ("\nDietary evidence from the listing: "
                            + "; ".join(dietary_lines)
                            + ". Anything not listed is not stated.")
        caveats = ""
        if e.access_caveats:
            caveats = f" · caveats: {', '.join(e.access_caveats)}"
        if e.eligibility == "restricted":
            caveats += " · restricted eligibility"
        lines += [
            f"## {i}. {e.title}",
            f"**{e.club}** · {where} · {when} · "
            f"offer likelihood {e.food_probability:.0%} · ranking score {e.score:.2f}"
            f"{caveats}{dietary_note}",
            "",
            f"{e.description[:280]}",
            "",
            f"_Signals: {kw}_",
            "",
        ]
    lines.append("_Scores are unverified model estimates (heuristic ranking "
                 "scores from classifier signal combined with text evidence), "
                 "not confirmed listings; see the dashboard for precision/recall._")
    return "\n".join(lines)


def build_digest(events: list[Event], model, day: date | None = None,
                 min_prob: float = RANK_MIN_PROB) -> tuple[str, list[Event]]:
    scored = score_events(events, model)
    ranked = rank(scored, min_prob=min_prob)
    return render_digest(ranked, day=day), ranked
