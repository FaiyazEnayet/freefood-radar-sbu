# Comparative research harness

`src/radar/experiments.py` compares the ranking signals under one
frozen protocol, independent of production refresh. It reads no live
snapshot, writes nothing unless an output directory is passed, and
activates nothing by default:

```
PYTHONPATH=src python scripts/run_experiments.py \
    --data data/labeled.csv --out experiments-out
```

## Protocol

- The dataset is frozen into a manifest of per-example SHA-256 hashes.
  The dataset version is a hash of the canonical rows and names every
  artifact (`experiment-<dataset version>-<config hash>.json`), so
  runs compare by dataset version and scores across versions are
  refused as not comparable.
- Near-duplicate and templated descriptions are grouped by token-set
  similarity (digits collapse, so room numbers cannot split a
  template), and a whole group lands in exactly one of train,
  validation, or test. When every example carries a timestamp, a
  temporal split orders whole groups by time instead. The labeled
  constructed set has no timestamps, so its manifest records the
  temporal split as not feasible and the grouped split is used.
- Comparators fit on the train split only. Validation is reported but
  never used for tuning, the test split is scored once, and there is
  no grid search over held-out evidence: the config (seed, split
  fractions, top K, threshold, false-recommendation cost, ablation
  flags) is fixed before the run and hashed into the artifact, along
  with package versions and per-example out-of-sample predictions.
- The predeclared primary metric is precision@K on the test split,
  with a stated false-recommendation cost per false positive in the
  top K. Ties break by lower cost, then name, and the tie set is
  recorded. Every metric names its numerator, denominator, sampling
  scope, threshold, and a 95% interval when one is estimable.
- Constructed-text metrics stay labelled as constructed-text metrics.
  Live precision, recall, and calibration stay null / not_measured
  until confirmed live outcomes are supplied to the library API; only
  then are they estimated, on those confirmed outcomes alone.

## Comparators and ablations

Always-on baselines: pure explicit evidence rules, unigram/bigram
TF-IDF logistic regression (uncalibrated), the same logistic model
with Platt calibration fitted inside the train split, and the
transparent P x quality ranking from the digest recipe. Ablation
flags remove one signal at a time from the transparent score:
cuisine, meal, scarcity, negation, and eligibility. Scarcity and
eligibility are neutral flags in the production recipe, so removing
them changes the score by exactly zero; the harness reports that
plainly.

## Measured run on the constructed labeled set

Dataset version `3dc6d2a5123c`, 160 constructed examples (80 positive,
80 negative), grouped split train 96 / validation 32 / test 32 with
16 positives in each held-out split, seed 7, K = 10, threshold 0.5,
false-recommendation cost 1.0. All 160 examples form singleton
near-duplicate groups at the 0.6 token-overlap threshold, so no
template sharing was detected in this set. These are constructed-text
numbers, not live outcomes.

Test split (32 examples):

| Comparator | precision@10 | Useful top-10 | False-rec. cost | Precision | Recall | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Explicit evidence rules | 1.000 (10/10) | 10 | 0.0 | 1.000 (1/1) | 0.063 (1/16) | 0.342 |
| TF-IDF logistic, uncalibrated | 1.000 (10/10) | 10 | 0.0 | 0.789 (15/19) | 0.938 (15/16) | 0.117 |
| TF-IDF logistic, calibrated | 1.000 (10/10) | 10 | 0.0 | 0.938 (15/16) | 0.938 (15/16) | 0.078 |
| P x quality | 0.900 (9/10) | 9 | 1.0 | 1.000 (1/1) | 0.063 (1/16) | 0.267 |

Validation split (32 examples) agrees on the headline pattern:
precision@10 is 1.000 for every comparator, calibrated logistic
precision 0.929 (13/14) with Brier 0.098 against uncalibrated
precision 0.824 (14/17) with Brier 0.134, and the evidence rules keep
perfect precision at low recall (0.250, 4/16).

Reading the run in plain terms:

- Three comparators tie on the predeclared primary metric and cost,
  so the recorded selection (explicit evidence rules, by the name
  tie-break) is a tie, not a win. The tie set is in the artifact.
- Calibration earns its keep on constructed text: the calibrated
  model matches the uncalibrated recall while raising precision and
  lowering Brier on both held-out splits.
- The explicit rules are a high-precision, low-recall signal by
  design: their narrow patterns fire on few constructed positives.
- P x quality places one false recommendation in the test top 10
  where the plain calibrated probability places none, so the quality
  weighting is not helping top-K precision on this constructed set.
- No ablation moves test precision@10. Mean absolute score change
  against the full transparent score is 0.049 without cuisine, 0.013
  without meal, 0.001 without negation, and exactly 0 without
  scarcity or eligibility, matching their neutral-flag design.

Live precision, recall, and calibration remain not_measured. They
become estimable only when confirmed live outcomes are supplied, and
the harness will then report them on those outcomes alone, separate
from every constructed-text number above.
