"""Run the comparative research harness on constructed labeled text.

Explicit invocation only; independent of production refresh and never
touches the live snapshot. Example:

    PYTHONPATH=src python scripts/run_experiments.py \
        --data data/labeled.csv --out experiments-out

The config is fixed before the run (no grid search on held-out data).
Constructed-text metrics are labelled as such, and live precision,
recall, and calibration stay not_measured until confirmed live
outcomes are supplied to the library API.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from radar.experiments import (
    ABLATION_SIGNALS,
    BASELINE_NAMES,
    ExperimentConfig,
    load_examples,
    run_experiment,
    write_artifact,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/labeled.csv")
    parser.add_argument("--out", default=None,
                        help="directory for the versioned artifact JSON")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--false-recommendation-cost", type=float,
                        default=1.0)
    parser.add_argument("--split-strategy", choices=("grouped", "temporal"),
                        default="grouped")
    parser.add_argument("--disable", action="append", default=[],
                        choices=ABLATION_SIGNALS,
                        help="ablation signal to add (repeatable); "
                             "default is every signal")
    args = parser.parse_args(argv)

    config = ExperimentConfig(
        seed=args.seed,
        top_k=args.top_k,
        threshold=args.threshold,
        false_recommendation_cost=args.false_recommendation_cost,
        split_strategy=args.split_strategy,
        ablations=tuple(args.disable) or ABLATION_SIGNALS,
    )
    examples = load_examples(args.data)
    result = run_experiment(examples, config, source=args.data)
    counts = result["split_counts"]
    print(f"constructed-text experiment on {args.data}: "
          f"{result['manifest']['n_examples']} examples, "
          f"dataset version {result['manifest']['dataset_version'][:12]}, "
          f"splits train {counts['train']} / validation "
          f"{counts['validation']} / test {counts['test']}")
    print(f"predeclared primary metric: precision@{config.top_k} on the "
          f"constructed-text test split, false-recommendation cost "
          f"{config.false_recommendation_cost} per false positive")
    for name in BASELINE_NAMES:
        metrics = result["models"][name]["metrics"]["test"]
        print(f"  {name}: precision@{config.top_k} "
              f"{metrics['precision_at_k']['value']:.3f} "
              f"({metrics['precision_at_k']['numerator']}/"
              f"{metrics['precision_at_k']['denominator']}), "
              f"useful top-{config.top_k} "
              f"{metrics['useful_top_k_events']['value']}, "
              f"false-recommendation cost "
              f"{metrics['false_recommendation_cost']['value']:.1f}, "
              f"precision {metrics['precision']['value']}, "
              f"recall {metrics['recall']['value']}")
    for signal, ablation in result["ablations"].items():
        print(f"  without {signal}: precision@{config.top_k} delta "
              f"{ablation['precision_at_k_delta_vs_full']:+.3f} vs full "
              f"P x quality")
    print(f"selected by the predeclared rule: "
          f"{result['comparator_decision']['selected']} "
          f"(constructed text only, not a live deployment claim)")
    print(f"live outcomes: {result['live_outcomes']['status']}")
    if args.out:
        path = write_artifact(result, args.out)
        print(f"artifact -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
