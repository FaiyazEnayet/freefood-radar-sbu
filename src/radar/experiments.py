"""Reproducible comparative research harness for ranking signals.

This module is independent of production refresh: it imports no live
snapshot code, writes nothing unless a caller passes an output
directory, and activates nothing by default. It exists so the
classifier, the explicit evidence rules, and the transparent
P x quality ranking can be compared under one frozen protocol instead
of one seed-7 split.

Protocol, fixed before any run reads results:

- The dataset is frozen into a manifest of per-example hashes; the
  dataset version is a hash of the canonical rows and names every
  artifact, so runs compare by dataset version.
- Near-duplicate and templated descriptions are grouped by token-set
  similarity, and a whole group lands in exactly one of train,
  validation, or test. When every example carries a timestamp, a
  temporal split keeps groups together and orders splits by time.
- Comparators fit on the train split only. Validation is reported but
  never used for tuning, the test split is scored once, and there is
  no grid search over held-out evidence: the config is fixed up front
  and hashed into the artifact.
- The predeclared primary metric is precision@K on the test split,
  with a stated false-recommendation cost per false positive in the
  top K. Every metric names its numerator, denominator, sampling
  scope, threshold, and a 95% interval when one is estimable.
- Constructed-text metrics stay labelled as constructed-text metrics.
  Live precision, recall, and calibration stay null / not_measured
  until confirmed live outcomes are supplied; only then are they
  estimated, on those confirmed outcomes alone.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

from . import features

BASELINE_NAMES = (
    "explicit_evidence_rules",
    "tfidf_logistic_uncalibrated",
    "tfidf_logistic_calibrated",
    "p_times_quality",
)
ABLATION_SIGNALS = ("cuisine", "meal", "scarcity", "negation", "eligibility")
SPLIT_NAMES = ("train", "validation", "test")
PRIMARY_METRIC = "precision_at_k"


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: int
    timestamp: str | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """Fixed experiment protocol; hashed into every artifact."""

    seed: int = 7
    top_k: int = 10
    threshold: float = 0.5
    false_recommendation_cost: float = 1.0
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    near_duplicate_threshold: float = 0.6
    split_strategy: str = "grouped"  # "grouped" | "temporal"
    ablations: tuple[str, ...] = ABLATION_SIGNALS
    primary_metric: str = PRIMARY_METRIC

    def __post_init__(self):
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.false_recommendation_cost < 0:
            raise ValueError("false_recommendation_cost cannot be negative")
        fractions = (self.train_fraction, self.validation_fraction)
        if any(not 0.0 < f < 1.0 for f in fractions) or sum(fractions) >= 1.0:
            raise ValueError("split fractions must leave a test split")
        if not 0.0 < self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")
        if self.split_strategy not in ("grouped", "temporal"):
            raise ValueError("split_strategy must be grouped or temporal")
        unknown = set(self.ablations) - set(ABLATION_SIGNALS)
        if unknown:
            raise ValueError(f"unknown ablation signals: {sorted(unknown)}")
        if self.primary_metric != PRIMARY_METRIC:
            raise ValueError("the predeclared primary metric is precision_at_k")

    @property
    def test_fraction(self) -> float:
        return 1.0 - self.train_fraction - self.validation_fraction

    def to_dict(self) -> dict:
        data = asdict(self)
        data["ablations"] = list(self.ablations)
        data["test_fraction"] = self.test_fraction
        return data

    def config_hash(self) -> str:
        return _hash(self.to_dict())


def _hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"),
                   default=str).encode("utf8")).hexdigest()


def load_examples(path) -> list[Example]:
    """Read a labeled CSV with text,label and optional timestamp/id."""
    examples = []
    with open(path, newline="", encoding="utf8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            text = (row.get("text") or "").strip()
            if not text or row.get("label") in (None, ""):
                continue
            examples.append(Example(
                id=(row.get("id") or f"ex-{index:04d}").strip(),
                text=text,
                label=int(row["label"]),
                timestamp=(row.get("timestamp") or "").strip() or None,
            ))
    if len({ex.id for ex in examples}) != len(examples):
        raise ValueError("example ids must be unique")
    return examples


def dataset_manifest(examples, source: str = "in_memory") -> dict:
    """Frozen manifest: canonical rows, hashes, and dataset version."""
    rows = [{
        "id": ex.id,
        "label": ex.label,
        "timestamp": ex.timestamp,
        "text_sha256": hashlib.sha256(ex.text.encode("utf8")).hexdigest(),
    } for ex in sorted(examples, key=lambda e: e.id)]
    label_counts: dict[str, int] = {}
    for ex in examples:
        label_counts[str(ex.label)] = label_counts.get(str(ex.label), 0) + 1
    return {
        "source": source,
        "scope": "constructed_text",
        "n_examples": len(examples),
        "label_counts": dict(sorted(label_counts.items())),
        "examples": rows,
        "dataset_version": _hash(rows),
        "temporal_split": ("feasible" if examples and all(
            ex.timestamp for ex in examples)
            else "not_feasible_no_timestamps"),
    }


def _tokens(text: str) -> set[str]:
    # Digits collapse so templated room numbers and counts cannot split
    # a template into separate groups.
    return set(re.findall(r"[a-z]+|#", re.sub(r"\d+", "#", text.lower())))


def near_duplicate_groups(examples, threshold: float = 0.6) -> dict[str, str]:
    """Group exact, templated, and near-duplicate descriptions.

    Two examples join one group when their token sets reach the
    Jaccard threshold; grouping is transitive, so a chain of small
    template edits still lands in a single group.
    """
    parent = {ex.id: ex.id for ex in examples}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    token_sets = {ex.id: _tokens(ex.text) for ex in examples}
    ordered = sorted(examples, key=lambda e: e.id)
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            a, b = token_sets[left.id], token_sets[right.id]
            union = a | b
            if union and len(a & b) / len(union) >= threshold:
                parent[find(left.id)] = find(right.id)
    members: dict[str, list[str]] = {}
    for ex in ordered:
        members.setdefault(find(ex.id), []).append(ex.id)
    groups = {}
    for ids in members.values():
        group_id = "group-" + _hash(sorted(ids))[:12]
        for example_id in ids:
            groups[example_id] = group_id
    return groups


def grouped_split(examples, config: ExperimentConfig) -> dict[str, list[str]]:
    """Deterministic grouped train/validation/test split.

    Grouped strategy assigns whole near-duplicate groups, stratified
    by each group's majority label, in seed-hash order. Temporal
    strategy orders whole groups by their earliest timestamp and cuts
    at the configured fractions. Either way a group never crosses a
    split boundary, and the same manifest and config always produce
    the same split IDs.
    """
    if len(examples) < 12 or len({ex.label for ex in examples}) < 2:
        raise ValueError("need at least 12 examples covering both labels")
    groups = near_duplicate_groups(examples, config.near_duplicate_threshold)
    by_group: dict[str, list[Example]] = {}
    for ex in examples:
        by_group.setdefault(groups[ex.id], []).append(ex)
    if len(by_group) < 3:
        raise ValueError("near-duplicate grouping leaves fewer than 3 groups")
    targets = {"train": config.train_fraction,
               "validation": config.validation_fraction,
               "test": config.test_fraction}
    assignment: dict[str, str] = {}
    if config.split_strategy == "temporal":
        if not all(ex.timestamp for ex in examples):
            raise ValueError("temporal split needs a timestamp per example")
        ordered_groups = sorted(
            by_group.items(),
            key=lambda item: (min(ex.timestamp for ex in item[1]),
                              item[0]))
        total = len(examples)
        placed = 0
        for group_id, members in ordered_groups:
            fraction_done = placed / total
            if fraction_done < targets["train"]:
                split = "train"
            elif fraction_done < targets["train"] + targets["validation"]:
                split = "validation"
            else:
                split = "test"
            assignment[group_id] = split
            placed += len(members)
    else:
        # Stratify by majority label so each split keeps both classes.
        strata: dict[int, list[tuple[str, list[Example]]]] = {}
        for group_id, members in by_group.items():
            majority = 1 if sum(ex.label for ex in members) * 2 >= len(members) else 0
            strata.setdefault(majority, []).append((group_id, members))
        for majority in sorted(strata):
            group_list = sorted(
                strata[majority],
                key=lambda item: _hash([config.seed, item[0]]))
            stratum_total = sum(len(members) for _, members in group_list)
            counts = {name: 0 for name in SPLIT_NAMES}
            for group_id, members in group_list:
                split = min(
                    SPLIT_NAMES,
                    key=lambda name: (
                        (counts[name] + len(members))
                        / max(targets[name] * stratum_total, 1e-9),
                        SPLIT_NAMES.index(name)))
                assignment[group_id] = split
                counts[split] += len(members)
    split_ids = {name: sorted(ex.id for ex in examples
                              if assignment[groups[ex.id]] == name)
                 for name in SPLIT_NAMES}
    if any(not ids for ids in split_ids.values()):
        raise ValueError("grouped split produced an empty split")
    return split_ids


def _environment(config: ExperimentConfig) -> dict:
    packages = {}
    for name in ("scikit-learn", "numpy", "scipy", "joblib"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "seed": config.seed,
    }


def _wilson(successes: int, denominator: int) -> list[float] | None:
    if denominator <= 0:
        return None
    z = 1.959963984540054
    p = successes / denominator
    centre = (p + z * z / (2 * denominator)) / (1 + z * z / denominator)
    half = (z * math.sqrt(p * (1 - p) / denominator
                          + z * z / (4 * denominator ** 2))
            / (1 + z * z / denominator))
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _metric(value, numerator, denominator, scope, threshold, ci95, method):
    return {
        "value": (None if value is None else
                  value if isinstance(value, int)
                  else round(float(value), 6)),
        "numerator": numerator,
        "denominator": denominator,
        "scope": scope,
        "threshold": threshold,
        "ci95": ci95,
        "ci_method": method if ci95 is not None else "not_estimable",
    }


def _score_metrics(labels, scores, config, scope):
    """Threshold and top-K metrics, each naming its denominator."""
    ranked = sorted(range(len(labels)),
                    key=lambda i: (-scores[i], i))
    top = ranked[:min(config.top_k, len(labels))]
    useful = sum(labels[i] for i in top)
    false_top = len(top) - useful
    predicted = [1 if score >= config.threshold else 0 for score in scores]
    tp = sum(1 for y, p in zip(labels, predicted) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predicted) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, predicted) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(labels, predicted) if y == 0 and p == 0)
    positives = tp + fn
    losses = [(score - y) ** 2 for y, score in zip(labels, scores)]
    brier = sum(losses) / len(losses) if losses else None
    brier_ci = None
    if len(losses) > 1:
        mean = brier
        variance = sum((loss - mean) ** 2 for loss in losses) / (len(losses) - 1)
        half = 1.959963984540054 * math.sqrt(variance / len(losses))
        brier_ci = [round(max(0.0, mean - half), 6),
                    round(min(1.0, mean + half), 6)]
    return {
        "precision_at_k": _metric(
            useful / len(top) if top else None, useful, len(top), scope,
            None, _wilson(useful, len(top)),
            "wilson_on_top_k_count"),
        "useful_top_k_events": _metric(
            useful, useful, len(top), scope, None,
            _wilson(useful, len(top)), "wilson_on_top_k_count"),
        "false_recommendation_cost": {
            "value": round(false_top * config.false_recommendation_cost, 6),
            "numerator": false_top,
            "denominator": len(top),
            "scope": scope,
            "threshold": None,
            "cost_per_false_positive": config.false_recommendation_cost,
            "cost_adjusted_utility": round(
                useful - false_top * config.false_recommendation_cost, 6),
            "ci95": None,
            "ci_method": "not_estimable",
        },
        "precision": _metric(
            tp / (tp + fp) if tp + fp else None, tp, tp + fp, scope,
            config.threshold, _wilson(tp, tp + fp), "wilson"),
        "recall": _metric(
            tp / positives if positives else None, tp, positives, scope,
            config.threshold, _wilson(tp, positives), "wilson"),
        "accuracy": _metric(
            (tp + tn) / len(labels) if labels else None, tp + tn,
            len(labels), scope, config.threshold,
            _wilson(tp + tn, len(labels)), "wilson"),
        "brier": _metric(
            brier, round(sum(losses), 6), len(losses), scope, None,
            brier_ci, "normal_approx_on_per_example_losses"),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def _quality_without(text: str, disabled: set[str]) -> float:
    """features.quality_score with named signal families removed."""
    t = text.lower()
    score = 0.45
    if "cuisine" not in disabled:
        for match in features.FOOD_RE.finditer(t):
            keyword = features.canonical_variant(
                features.CUISINE_VARIANTS, match.group(0))
            score = max(score, 0.35 + 0.65 * features.CUISINE_WEIGHTS[keyword])
    if "meal" not in disabled:
        # Mirror quality_score: each distinct signal counts once, in
        # singular or plural form alike.
        score += sum(features.MEAL_WORDS[word] for word in {
            features.canonical_variant(features.MEAL_VARIANTS, m.group(0))
            for m in features.MEAL_RE.finditer(t)})
        score += sum(features.SNACK_WORDS[word] for word in {
            features.canonical_variant(features.SNACK_VARIANTS, m.group(0))
            for m in features.SNACK_RE.finditer(t)})
    return min(max(score, 0.05), 1.5)


def _evidence_likelihood_without(text: str, disabled: set[str]) -> float:
    """Evidence likelihood with named signals removed.

    Scarcity and eligibility are neutral flags in the production
    recipe: they never enter the score, so removing them changes the
    score by exactly zero. The ablation reports that plainly instead
    of inventing an effect.
    """
    assessment = features.analyze_evidence(text)
    categories = set(assessment.categories)
    if "negation" in disabled:
        categories.discard(features.NEGATED_OFFER)
    if "scarcity" in disabled:
        categories.discard(features.LIMITED_QUANTITY)
    if "eligibility" in disabled:
        categories.discard(features.RESTRICTED_ELIGIBILITY)
    if categories == set(assessment.categories):
        return assessment.offer_likelihood
    positive = features.EXPLICIT_COMPLIMENTARY in categories
    negative = any(c in categories for c in features.HARD_NEGATIVE_CATEGORIES)
    if positive and negative:
        return 0.5
    if positive:
        return 0.9
    if negative:
        return 0.05
    return 0.2 if features.INDIRECT_MENTION in categories else 0.1


def _transparent_score(text: str, probability: float,
                       disabled: set[str]) -> float:
    """P x quality with ablation flags, mirroring the digest recipe."""
    assessment = features.analyze_evidence(text)
    if disabled & {"negation", "scarcity", "eligibility"}:
        likelihood = _evidence_likelihood_without(text, disabled)
        combined = 0.65 * likelihood + 0.35 * min(max(probability, 0.0), 1.0)
        if assessment.status == "insufficient_evidence":
            combined = min(combined, 0.45)
        combined = round(min(max(combined, 0.01), 0.99), 6)
    else:
        combined = features.combine_offer_likelihood(probability, assessment)
    return combined * _quality_without(text, disabled)


def _tfidf_logistic(seed: int):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_df=0.9, sublinear_tf=True,
                                  stop_words="english")),
        ("lr", LogisticRegression(max_iter=2000, C=2.0,
                                  class_weight="balanced",
                                  random_state=seed)),
    ])


def run_experiment(examples, config: ExperimentConfig | None = None,
                   source: str = "in_memory",
                   confirmed_outcomes=None) -> dict:
    """Run the frozen comparator protocol and return the artifact dict.

    Nothing is written and no live snapshot is read. Pass
    confirmed_outcomes (rows with text, label, confirmed=True) only
    when verified live outcomes exist; without them the live fields
    remain null / not_measured.
    """
    config = config or ExperimentConfig()
    examples = list(examples)
    manifest = dataset_manifest(examples, source=source)
    splits = grouped_split(examples, config)
    groups = near_duplicate_groups(examples, config.near_duplicate_threshold)
    by_id = {ex.id: ex for ex in examples}
    train = [by_id[i] for i in splits["train"]]

    from sklearn.calibration import CalibratedClassifierCV

    uncalibrated = _tfidf_logistic(config.seed)
    uncalibrated.fit([ex.text for ex in train], [ex.label for ex in train])
    # Calibration fits inside the train split (3-fold Platt scaling),
    # so validation and test stay out of sample for every comparator.
    calibrated = CalibratedClassifierCV(
        _tfidf_logistic(config.seed), method="sigmoid", cv=3)
    calibrated.fit([ex.text for ex in train], [ex.label for ex in train])

    def scorers(rows):
        texts = [ex.text for ex in rows]
        p_uncalibrated = [float(p) for p in
                          uncalibrated.predict_proba(texts)[:, 1]]
        p_calibrated = [float(p) for p in
                        calibrated.predict_proba(texts)[:, 1]]
        scores = {
            "explicit_evidence_rules": [
                features.analyze_evidence(text).offer_likelihood
                for text in texts],
            "tfidf_logistic_uncalibrated": p_uncalibrated,
            "tfidf_logistic_calibrated": p_calibrated,
            "p_times_quality": [
                _transparent_score(text, p, set())
                for text, p in zip(texts, p_calibrated)],
        }
        for signal in config.ablations:
            scores[f"p_times_quality_without_{signal}"] = [
                _transparent_score(text, p, {signal})
                for text, p in zip(texts, p_calibrated)]
        return scores

    models: dict[str, dict] = {}
    predictions = []
    for split_name in ("validation", "test"):
        rows = [by_id[i] for i in splits[split_name]]
        labels = [ex.label for ex in rows]
        for model_name, scores in scorers(rows).items():
            entry = models.setdefault(model_name, {"metrics": {}})
            entry["metrics"][split_name] = _score_metrics(
                labels, scores, config,
                f"constructed_text_{split_name}_split")
            ranked = sorted(range(len(rows)),
                            key=lambda i: (-scores[i], rows[i].id))
            rank_of = {rows[i].id: rank + 1 for rank, i in enumerate(ranked)}
            for ex, score in zip(rows, scores):
                predictions.append({
                    "example_id": ex.id,
                    "group_id": groups[ex.id],
                    "split": split_name,
                    "model": model_name,
                    "label": ex.label,
                    "score": round(float(score), 6),
                    "predicted_label": int(score >= config.threshold),
                    "rank": rank_of[ex.id],
                })
    predictions.sort(key=lambda row: (row["split"], row["model"],
                                      row["example_id"]))

    full_test = models["p_times_quality"]["metrics"]["test"]
    test_scores = {}
    for row in predictions:
        if row["split"] == "test":
            test_scores.setdefault(row["model"], {})[row["example_id"]] = row["score"]
    ablations = {}
    for signal in config.ablations:
        variant = models[f"p_times_quality_without_{signal}"]["metrics"]["test"]
        ablations[signal] = {
            "signal": signal,
            "scope": "constructed_text_test_split",
            "precision_at_k_delta_vs_full": round(
                variant["precision_at_k"]["value"]
                - full_test["precision_at_k"]["value"], 6),
            "false_recommendation_cost_delta_vs_full": round(
                variant["false_recommendation_cost"]["value"]
                - full_test["false_recommendation_cost"]["value"], 6),
            "mean_absolute_score_change_vs_full": round(
                sum(abs(test_scores[f"p_times_quality_without_{signal}"][i]
                        - test_scores["p_times_quality"][i])
                    for i in test_scores["p_times_quality"])
                / len(test_scores["p_times_quality"]), 6),
            "note": ("neutral flag in the production recipe; removing it "
                     "changes the score by zero by construction"
                     if signal in ("scarcity", "eligibility") else
                     "signal removed from the transparent score; all "
                     "other signals unchanged"),
        }

    def decision_key(name):
        metrics = models[name]["metrics"]["test"]
        return (-metrics["precision_at_k"]["value"],
                metrics["false_recommendation_cost"]["value"], name)

    selected = min(BASELINE_NAMES, key=decision_key)
    return {
        "kind": "freefood_radar_comparative_experiment",
        "scope": "constructed_text",
        "manifest": manifest,
        "config": config.to_dict(),
        "config_hash": config.config_hash(),
        "environment": _environment(config),
        "splits": splits,
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "groups": {ex.id: groups[ex.id]
                   for ex in sorted(examples, key=lambda e: e.id)},
        "models": models,
        "ablations": ablations,
        "predictions": predictions,
        "comparator_decision": {
            "primary_metric": config.primary_metric,
            "declared_before_run": True,
            "scope": "constructed_text_test_split",
            "top_k": config.top_k,
            "false_recommendation_cost_per_false_positive":
                config.false_recommendation_cost,
            "selected": selected,
            "tied_on_primary_metric_and_cost": [
                name for name in BASELINE_NAMES
                if decision_key(name)[:2] == decision_key(selected)[:2]],
            "ranking": sorted(BASELINE_NAMES, key=decision_key),
            "note": ("selection among always-on baselines on constructed "
                     "text only; not a live deployment claim"),
        },
        "live_outcomes": _live_outcomes(
            confirmed_outcomes, calibrated, config),
        "protocol": {
            "fit_scope": "train split only",
            "validation_use": "reported, never used for tuning",
            "test_use": "scored once under the fixed config",
            "grid_search": "none",
            "production_refresh": "not touched; runner is independent",
        },
    }


def _live_outcomes(confirmed_outcomes, calibrated, config) -> dict:
    """Live estimates only from confirmed outcomes; otherwise null."""
    rows = [row for row in (confirmed_outcomes or [])
            if row.get("confirmed") is True]
    if not rows:
        return {
            "status": "not_measured",
            "precision": None,
            "recall": None,
            "calibration": None,
            "reason": ("no confirmed live outcomes supplied; live "
                       "estimates wait for verified outcome labels"),
        }
    texts = [row["text"] for row in rows]
    labels = [int(row["label"]) for row in rows]
    scores = [float(p) for p in calibrated.predict_proba(texts)[:, 1]]
    metrics = _score_metrics(labels, scores, config,
                             "confirmed_live_outcomes")
    return {
        "status": "measured_on_confirmed_outcomes",
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "calibration": metrics["brier"],
        "n_confirmed": len(rows),
    }


def write_artifact(result: dict, out_dir) -> Path:
    """Write one artifact named by dataset version and config hash."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = (f"experiment-{result['manifest']['dataset_version'][:12]}"
            f"-{result['config_hash'][:12]}.json")
    path = out / name
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                    encoding="utf8")
    return path


def compare_runs(left: dict, right: dict) -> dict:
    """Compare two artifacts only when the dataset version matches."""
    left_version = left["manifest"]["dataset_version"]
    right_version = right["manifest"]["dataset_version"]
    if left_version != right_version:
        return {
            "comparable": False,
            "reason": ("dataset_version differs "
                       f"({left_version[:12]} vs {right_version[:12]}); "
                       "scores across dataset versions are not comparable"),
        }
    deltas = {}
    for name in BASELINE_NAMES:
        deltas[name] = round(
            right["models"][name]["metrics"]["test"]["precision_at_k"]["value"]
            - left["models"][name]["metrics"]["test"]["precision_at_k"]["value"],
            6)
    return {
        "comparable": True,
        "dataset_version": left_version,
        "primary_metric": PRIMARY_METRIC,
        "precision_at_k_delta_right_minus_left": deltas,
        "config_hashes": [left["config_hash"], right["config_hash"]],
    }
