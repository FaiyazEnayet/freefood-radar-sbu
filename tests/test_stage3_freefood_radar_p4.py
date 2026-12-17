"""P4: reproducible comparative research harness and ranking ablations.

The harness compares evidence rules, TF-IDF logistic variants, and the
transparent P x quality ranking on constructed text under a frozen,
grouped protocol. Constructed-text metrics are never live outcomes:
live fields stay null until confirmed outcomes are supplied.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.experiments import (
    ABLATION_SIGNALS,
    BASELINE_NAMES,
    ExperimentConfig,
    Example,
    compare_runs,
    dataset_manifest,
    grouped_split,
    load_examples,
    near_duplicate_groups,
    run_experiment,
    write_artifact,
)

ROOT = Path(__file__).resolve().parents[1]


def fixture_examples(n_per_class=30):
    import random
    rng = random.Random(20261217)
    foods = ["pizza", "tacos", "sushi", "bagels", "ramen", "dumplings"]
    filler = ("garden river marble sunset harbor velvet copper meadow "
              "lantern willow granite saffron cobalt juniper magnet "
              "orchard pebble quartz raven saddle timber umbrella violet "
              "walnut zephyr amber birch cedar delta ember fjord glacier "
              "hazel indigo jasmine kelp lagoon mosaic nectar onyx "
              "prairie quiver rowan sorrel tundra urchin valley wicker "
              "yonder zinc alder basil canyon dune elm flint grove "
              "heron iris jasper kestrel linden mallow nutmeg opal "
              "pepper quince russet sedge thistle umber vervain wren").split()
    examples = []
    for i in range(n_per_class):
        words = " ".join(rng.sample(filler, 9))
        examples.append(Example(
            id=f"pos-{i}",
            text=f"Free {foods[i % 6]} for everyone, {words}, come hungry",
            label=1))
        words = " ".join(rng.sample(filler, 9))
        examples.append(Example(
            id=f"neg-{i}",
            text=f"Budget meeting about dues, {words}, no food served",
            label=0))
    return examples


def test_stage3_freefood_radar_4_manifest_is_frozen_and_hashed():
    examples = fixture_examples(10)
    first = dataset_manifest(examples, source="fixture.csv")
    second = dataset_manifest(list(reversed(examples)), source="fixture.csv")
    assert first["dataset_version"] == second["dataset_version"]
    assert first["n_examples"] == 20
    assert first["label_counts"] == {"0": 10, "1": 10}
    assert first["scope"] == "constructed_text"
    assert all(len(row["text_sha256"]) == 64 for row in first["examples"])
    changed = [Example(ex.id, ex.text + " extra", ex.label)
               if ex.id == "pos-0" else ex for ex in examples]
    assert dataset_manifest(changed)["dataset_version"] != first["dataset_version"]


def test_stage3_freefood_radar_4_templated_descriptions_cannot_cross_split():
    templates = [
        Example(f"tpl-{i}",
                f"Free pizza at the coding club meeting in SAC room {300 + i} "
                f"on {'Monday' if i % 2 else 'Tuesday'} evening for students",
                1)
        for i in range(8)
    ]
    examples = templates + fixture_examples(25)
    groups = near_duplicate_groups(examples)
    assert len({groups[ex.id] for ex in templates}) == 1
    split = grouped_split(examples, ExperimentConfig(seed=7))
    homes = {name for name, ids in split.items()
             if any(ex.id in ids for ex in templates)}
    assert len(homes) == 1
    all_ids = [i for ids in split.values() for i in ids]
    assert sorted(all_ids) == sorted(ex.id for ex in examples)
    assert all(split[name] for name in ("train", "validation", "test"))


def test_stage3_freefood_radar_4_identical_config_is_deterministic():
    examples = fixture_examples(30)
    config = ExperimentConfig(seed=7, top_k=10)
    first = run_experiment(examples, config)
    second = run_experiment(examples, config)
    assert first["splits"] == second["splits"]
    assert first["predictions"] == second["predictions"]
    assert first["config_hash"] == second["config_hash"]
    assert first["environment"]["packages"]["scikit-learn"]
    assert first["environment"]["seed"] == 7


def test_stage3_freefood_radar_4_baselines_ablations_and_metric_fields():
    result = run_experiment(fixture_examples(30), ExperimentConfig(seed=7))
    assert set(BASELINE_NAMES) <= set(result["models"])
    for signal in ABLATION_SIGNALS:
        assert f"p_times_quality_without_{signal}" in result["models"]
        ablation = result["ablations"][signal]
        assert ablation["signal"] == signal
        assert "precision_at_k_delta_vs_full" in ablation
    for model in result["models"].values():
        for split_name in ("validation", "test"):
            metrics = model["metrics"][split_name]
            for field in ("precision", "recall", "accuracy", "precision_at_k"):
                metric = metrics[field]
                assert metric["denominator"] >= 0
                if metric["denominator"] == 0:
                    assert metric["value"] is None
                assert metric["scope"] == f"constructed_text_{split_name}_split"
                assert "threshold" in metric
                assert metric["ci95"] is None or len(metric["ci95"]) == 2
            assert metrics["useful_top_k_events"]["denominator"] == 10
            assert metrics["false_recommendation_cost"]["cost_per_false_positive"] == 1.0
    # Per-example out-of-sample predictions cover validation and test only.
    predicted_splits = {row["split"] for row in result["predictions"]}
    assert predicted_splits == {"validation", "test"}
    assert {row["model"] for row in result["predictions"]} == set(result["models"])


def test_stage3_freefood_radar_4_decision_uses_predeclared_primary_metric():
    result = run_experiment(fixture_examples(30), ExperimentConfig(seed=7))
    decision = result["comparator_decision"]
    assert decision["primary_metric"] == "precision_at_k"
    assert decision["declared_before_run"] is True
    assert decision["false_recommendation_cost_per_false_positive"] == 1.0
    best = max(
        BASELINE_NAMES,
        key=lambda name: result["models"][name]["metrics"]["test"]
        ["precision_at_k"]["value"])
    assert result["models"][decision["selected"]]["metrics"]["test"][
        "precision_at_k"]["value"] == result["models"][best]["metrics"][
        "test"]["precision_at_k"]["value"]


def test_stage3_freefood_radar_4_live_fields_stay_null_without_outcomes():
    result = run_experiment(fixture_examples(30), ExperimentConfig(seed=7))
    live = result["live_outcomes"]
    assert live["status"] == "not_measured"
    assert live["precision"] is None
    assert live["recall"] is None
    assert live["calibration"] is None
    # Unconfirmed rows do not unlock live estimates either.
    unconfirmed = run_experiment(
        fixture_examples(30), ExperimentConfig(seed=7),
        confirmed_outcomes=[{"text": "Free pizza for all", "label": 1,
                             "confirmed": False}])
    assert unconfirmed["live_outcomes"]["status"] == "not_measured"
    assert unconfirmed["live_outcomes"]["precision"] is None


def test_stage3_freefood_radar_4_confirmed_outcomes_unlock_live_fields():
    outcomes = (
        [{"text": f"Free pizza for everyone at event {i}", "label": 1,
          "confirmed": True} for i in range(6)]
        + [{"text": f"Budget meeting {i}, no food served", "label": 0,
            "confirmed": True} for i in range(6)])
    result = run_experiment(fixture_examples(30), ExperimentConfig(seed=7),
                            confirmed_outcomes=outcomes)
    live = result["live_outcomes"]
    assert live["status"] == "measured_on_confirmed_outcomes"
    assert live["precision"]["denominator"] > 0
    assert live["precision"]["scope"] == "confirmed_live_outcomes"
    assert live["calibration"]["denominator"] == 12


def test_stage3_freefood_radar_4_artifact_compares_by_dataset_version(tmp_path):
    snapshot = ROOT / "data" / "sbengaged-events.json"
    before = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    result = run_experiment(fixture_examples(30), ExperimentConfig(seed=7))
    path = write_artifact(result, tmp_path)
    assert result["manifest"]["dataset_version"][:12] in path.name
    loaded = json.loads(path.read_text())
    assert loaded["manifest"]["dataset_version"] == \
        result["manifest"]["dataset_version"]
    same = compare_runs(result, loaded)
    assert same["comparable"] is True
    other = run_experiment(fixture_examples(31), ExperimentConfig(seed=7))
    different = compare_runs(result, other)
    assert different["comparable"] is False
    assert "dataset_version" in different["reason"]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == before


def test_stage3_freefood_radar_4_real_constructed_dataset_runs():
    examples = load_examples(ROOT / "data" / "labeled.csv")
    assert len(examples) == 160
    result = run_experiment(examples, ExperimentConfig(seed=7),
                            source="data/labeled.csv")
    counts = {name: len(ids) for name, ids in result["splits"].items()}
    assert sum(counts.values()) == 160
    assert result["manifest"]["temporal_split"] == \
        "not_feasible_no_timestamps"
    assert result["live_outcomes"]["status"] == "not_measured"
    for name in BASELINE_NAMES:
        value = result["models"][name]["metrics"]["test"][
            "precision_at_k"]["value"]
        assert 0.0 <= value <= 1.0


def test_stage3_freefood_radar_4_temporal_split_keeps_groups_together():
    def unique_word(n):
        letters = ""
        while True:
            letters = chr(97 + n % 26) + letters
            n //= 26
            if n == 0:
                return "tok" + letters
    examples = []
    for i in range(40):
        filler = " ".join(unique_word(i * 9 + j) for j in range(9))
        text = (f"Free pizza for everyone {filler}" if i % 2
                else f"Budget meeting no food served {filler}")
        examples.append(Example(
            id=f"t-{i}", text=text, label=i % 2,
            timestamp=f"2026-09-{1 + i // 2:02d}T12:00:00"))
    config = ExperimentConfig(seed=7, split_strategy="temporal")
    split = grouped_split(examples, config)
    by_id = {ex.id: ex for ex in examples}
    train_times = [by_id[i].timestamp for i in split["train"]]
    test_times = [by_id[i].timestamp for i in split["test"]]
    assert max(train_times) <= min(test_times)
    groups = near_duplicate_groups(examples)
    homes = {}
    for name, ids in split.items():
        for i in ids:
            assert homes.setdefault(groups[i], name) == name


def test_stage3_freefood_radar_4_invalid_config_is_refused():
    with pytest.raises(ValueError):
        ExperimentConfig(top_k=0)
    with pytest.raises(ValueError):
        ExperimentConfig(ablations=("weather",))
    with pytest.raises(ValueError):
        run_experiment(fixture_examples(2), ExperimentConfig(seed=7))


def test_stage3_freefood_radar_4_csv_loader_reads_timestamps(tmp_path):
    path = tmp_path / "labeled.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label", "timestamp"])
        writer.writerow(["Free pizza for all", 1, "2026-09-01T12:00:00"])
        writer.writerow(["Budget meeting, no food", 0, "2026-09-02T12:00:00"])
    examples = load_examples(path)
    assert [ex.label for ex in examples] == [1, 0]
    assert examples[0].timestamp == "2026-09-01T12:00:00"
    assert examples[0].id != examples[1].id
