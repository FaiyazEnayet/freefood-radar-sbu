# Changelog

## Unreleased

## [v1.1.0] - 2026-12-30

### Added
- Cross-source event deduplication and clustering module (#53).
- Dietary and allergen evidence layer with explicit uncertainty (#51).
- Organized docs under `docs/`, updated workflow author, and added digest preview to README (#55).

### Fixed
- Dietary allergen parsing edge cases with regression tests (#52).
- Recognized free offers of known foods as explicit offers while excluding ambiguous singulars (#49).
- Filtered out offers negated by listing wording (#47).
- Improved rebase error handling in `sbengaged.yml`.

### Added
- Dietary and allergen evidence layer with explicit uncertainty
  (`src/radar/dietary.py`, `src/radar/digest.py`, `src/radar/live.py`,
  `src/radar/models.py`, `src/radar/schema.py`,
  `src/radar/watchlist.py`, `tests/test_dietary_evidence.py`):
  - Every scored event now carries `dietary_evidence`: eight dietary
    patterns (vegan, vegetarian, plant-based, halal, kosher,
    gluten-free, dairy-free, nut-free) and the nine major allergens,
    each stated, contradicted, or named in an explicit unknown list.
    Unknown never means suitable. Scope is preserved, so "vegan
    options" never becomes a claim about all food, plant-based never
    satisfies vegan, and nut-free wording never names a specific
    allergen. Typical-recipe allergen inference (pizza and wheat) is
    labelled as inference and yields to explicit text, and every
    entry quotes the listing at recorded character offsets, which the
    snapshot schema verifies against the source text. The schema
    rejects any status outside the enumerated set, including any
    wording that calls a listing safe.
  - `evaluate_dietary` matches a requirement only on an explicit
    statement, returns unknown for unstated evidence, and conflicts
    on stated or likely allergen presence. The watchlist accepts
    dietary requirements and holds unknown evidence out unless the
    caller opts in; the digest prints stated dietary evidence with
    the not-stated remainder named. The dietary vocabulary hash joins
    the ranking recipe hash, so a snapshot names the exact vocabulary
    that produced its dietary record.
- Audit fixes found alongside the dietary layer:
  - The snapshot schema capped the ranking score at 1, but the score
    is offer likelihood times a quality weight of up to 1.5, so a
    catered pizza buffet at about 1.41 was rejected outright and the
    refresh stayed on the stale snapshot. The schema now bounds the
    score at 1.5 while probabilities stay within 0 and 1.
  - Local times inside the spring-forward gap are invalid records
    instead of being silently shifted an hour, fall-back overlap
    times carry an `ambiguous_local_time` flag, a negative SEQUENCE
    is unorderable instead of coerced, a floating LAST-MODIFIED earns
    no ordering credit instead of being read as UTC, and conflicting
    revisions with identical ordering keys resolve without depending
    on feed order (an explicit cancellation wins, other conflicts
    break on content hash) with a `revision_tie_conflicts`
    diagnostic.
  - New tests: 50 cases (44 dietary, 6 parser audit regressions).
    Full suite: 438 tests passing. The committed fixture digest is
    regenerated with the new dietary evidence lines.
- P5: status-driven, revision-consistent publication and historical
  refresh evidence (`src/radar/live.py`, `src/radar/schema.py`,
  `portfolio_ui/renderer.py`, `scripts/refresh_sbengaged.py`,
  `scripts/validate_publication.py`, `SBENGAGED-INTEGRATION.md`,
  `tests/test_stage3_freefood_radar_5.py`):
  - Every refresh attempt carries a `refresh_attempt_id` chained to
    the attempt before it, and every accepted snapshot carries an
    `accepted_snapshot_id` derived from its source hash, coverage
    window, and model recipe. The status pairs both IDs with the
    snapshot file checksum, and the rendered dashboard embeds a
    publication manifest naming the same IDs and the checksums of
    both JSON files. Snapshot and success status publish as one
    revision: both are built and validated before either file is
    replaced, and a status-write failure rolls the snapshot back, so
    a mismatched success revision is never published.
  - Counts are three distinct fields for downstream display, with no
    dashboard design change: `selected_at_last_success`,
    `selected_in_last_attempt` (null when the attempt never observed
    a count), and `active_right_now_derived_from_snapshot` computed
    at render time. Header fields source from the status revision
    being rendered, and the renderer refuses a status naming a
    different accepted snapshot than the one on disk.
  - Each attempt appends one bounded, metadata-only entry to the
    `refresh_history` carried in the status file (newest 180 kept,
    deterministic truncation, legacy records migrate without
    backfilled observations): timestamp, outcome, observed counts,
    source hash, state, rejection reasons, and accepted snapshot ID.
    `summarize_refresh_history` reports rolling-window count changes
    by weekday and guard false alarms from recorded history only and
    proposes no adaptive threshold until at least 30 attempts are
    recorded; the committed history starts accumulating with the
    next refresh, so no threshold change is proposed here.
  - The publication validator, already run before generated
    artifacts are committed and in CI, now checks the revision links
    and checksums across status, snapshot, and dashboard and rejects
    divergent generations, including half-migrated ones. The
    committed pre-revision artifacts stay valid until the next
    refresh regenerates them.
  - Failure injection covers fetch, parse, scorer, snapshot write,
    status write, and renderer: the snapshot stays byte-identical on
    suspect and failure, cancelled listings are not reanimated, and
    a renderer failure leaves the previous dashboard generation for
    the validator gate to reject. New tests: 24 cases. Full suite:
    295 tests passing.
- P4: reproducible comparative research harness and cost-aware
  ranking ablations (`src/radar/experiments.py`,
  `scripts/run_experiments.py`, `docs/EXPERIMENTS.md`,
  `tests/test_stage3_freefood_radar_p4.py`):
  - New experiment runner independent of production refresh: it reads
    no live snapshot, writes only to an explicitly passed output
    directory, and activates nothing by default. The dataset is
    frozen into a manifest of per-example hashes, and the dataset
    version names every artifact, so runs compare by dataset version
    and scores across versions are refused as not comparable.
  - Grouped train/validation/test separation with near-duplicate and
    templated-description detection, so a repeated template cannot
    cross a split boundary; a temporal split orders whole groups by
    time when timestamps exist. Package versions, seeds, and the full
    fixed config are logged with per-example out-of-sample
    predictions. There is no grid search on held-out evidence:
    comparators fit on train only, validation is reported but never
    used for tuning, and the test split is scored once.
  - Always-on baselines (pure explicit evidence rules, unigram/bigram
    TF-IDF logistic uncalibrated, calibrated TF-IDF logistic, and
    transparent P x quality) plus ablation flags for cuisine, meal,
    scarcity, negation, and eligibility signals. The comparator
    decision uses the predeclared primary metric, precision@10 on
    the constructed-text test split, with a false-recommendation
    cost of 1.0 per false positive; every metric names its
    numerator, denominator, sampling scope, threshold, and a 95%
    interval when estimable.
  - Measured on the 160 constructed labeled examples (dataset
    version 3dc6d2a5123c, grouped split 96/32/32, seed 7): evidence
    rules, uncalibrated logistic, and calibrated logistic tie at
    precision@10 1.000 (10/10) with zero false-recommendation cost,
    while P x quality scores 0.900 (9/10) with cost 1.0. Calibration
    raises test precision to 0.938 (15/16) from 0.789 (15/19) at the
    same recall and lowers Brier from 0.117 to 0.078. No ablation
    moves test precision@10; removing scarcity or eligibility
    changes scores by exactly zero, matching their neutral-flag
    design. These are constructed-text metrics, labelled as such;
    live precision, recall, and calibration remain null /
    not_measured until confirmed live outcomes are supplied.
  - New tests (12 cases) pin determinism under identical manifest
    and config, template grouping across split boundaries, metric
    field completeness, the predeclared decision rule, live fields
    staying null without confirmed outcomes, artifact comparison by
    dataset version without touching the live snapshot, and the
    temporal split. Full suite: 271 tests passing.
- P7: event-identity and change-impact analysis from the same public
  feed (`src/radar/deltas.py`, `src/radar/live.py`,
  `src/radar/scrapers/sbengaged.py`, `tests/test_deltas.py`):
  - New `compute_event_delta` compares two accepted snapshots and
    classifies every event identity into one deterministic
    transition: added, removed, cancelled, out of window, or updated
    with time-rescheduled, venue-disclosed, venue-withheld,
    venue-changed, title-updated, description-updated, and
    score-changed categories. Identity is the canonical UID and its
    stable hashed id, so edits keep the same id; a content
    fingerprint over the public fields distinguishes an edit from no
    change, and scores are compared separately so a refit alone
    never rewrites a fingerprint.
  - Explicit cancellation is distinguished from plain disappearance:
    the parser records the canonical ids the source cancelled (and
    those it placed outside the selection window), and event rows
    now carry the winning revision SEQUENCE. A disappeared identity
    is cancelled only on that explicit record, with no inferred
    event, reason, or location.
  - `refresh` records the delta in snapshot diagnostics only for an
    accepted snapshot, measured from the last good snapshot. A
    suspect or failed fetch produces no delta, a cancelled event is
    not reanimated by a later failure, and no comparison is made
    against an unaccepted suspect snapshot. Duplicate UID records
    collapse to a single deterministic transition per identity,
    regardless of arrival order.
  - Measured on real committed snapshots (Dec 6, 2026, 264 events,
    to Dec 8, 2026, 186 events): 10 added, 88 removed, 1 updated
    (time rescheduled with a description update), 175 unchanged, 0
    score-changed. Those historical snapshots predate the
    cancelled and out-of-window id records, so their 88
    disappearances cannot be split by reason retrospectively; from
    this change on, each accepted refresh records that split.
  - New tests (`tests/test_deltas.py`, 10 cases) pin the acceptance
    criteria: stable ids across edits, every change category,
    cancellation only on an explicit source record, one
    deterministic transition for duplicate UID sequence conflicts in
    either order, refusal to compare against an unaccepted suspect,
    a cancelled event staying gone after a failed fetch, the suspect
    shrink delta measured from the last good snapshot, and a zero
    self-delta on the committed real snapshot. Full suite: 259 tests
    passing.

- P6: conservative evidence-span extraction
  (`src/radar/features.py`, `src/radar/digest.py`, `src/radar/live.py`,
  `src/radar/models.py`, `tests/test_evidence_spans.py`):
  - New span extraction quotes the exact source text behind each
    evidence call: every span records its label (offer, negation,
    payment, restriction, uncertainty), the evidence category it
    supports, and its character offsets into the title or
    description, so the quoted text round-trips into the original
    UTF-8 source instead of being paraphrased.
  - Negation scope is now honored: "no free pizza" is a negated
    offer, not an offer, and an offer phrased as a question
    ("Free food?") states nothing. "Free to attend, food sold"
    never produces a complimentary-offer span.
  - Repeated or overlapping keyword matches collapse to one span
    each, while separate occurrences stay separate; empty source
    text yields no affirmative evidence.
  - Scored events carry their spans in the digest and in snapshot
    rows, so the evidence shown for an event is the text the event
    actually contains.
  - New tests (`tests/test_evidence_spans.py`, 28 cases) pin the
    acceptance criteria: 20 explicit text fixtures covering paid,
    negated, limited, ambiguous, and affirmative food statements,
    with 0 negated or paid statements ranked as confirmed
    free-food events even against a maximally confident classifier.
- P8: robust training/data versioning with artifact signatures
  (`requirements.lock`, `src/radar/live.py`,
  `src/radar/classifier.py`, `src/radar/features.py`,
  `src/radar/digest.py`, `src/radar/schema.py`, `pyproject.toml`,
  `requirements.txt`, `.github/workflows/sbengaged.yml`,
  `.github/workflows/ci.yml`, `tests/test_model_provenance.py`):
  - New `requirements.lock` pins the exact tested dependency
    versions, and the scheduled refresh and CI install from it, so a
    production refit runs against a reproducible environment instead
    of broad lower-bounded dependencies.
  - Every snapshot now carries a machine-readable provenance
    manifest: the training-data hash, the feature-recipe hash, the
    dependency versions, the threshold and ranking version, the
    fitted-model artifact hash, one provenance ID naming the whole
    set, and the historical evaluation record from
    `models/metrics.json`.
  - A new verifier replays the recorded probe predictions and
    rechecks every recorded hash against the current environment, so
    a manifest that no longer describes the model behind a snapshot
    is reported instead of trusted.
  - The model cache now also invalidates on ranking or dependency
    changes, and loading a model artifact without its recorded hash
    is refused.
  - New tests (`tests/test_model_provenance.py`, 16 cases) pin the
    acceptance criteria: two fixed-environment fits share
    predictions and artifact hash exactly, changed data, recipe, or
    ranking changes the provenance ID, mismatched model or schema
    fixtures are rejected, and a training failure never replaces the
    public snapshot.

### Fixed
- A free offer of any known food now reads as an explicit offer
  (`src/radar/features.py`, `src/radar/experiments.py`, `digest.md`,
  `tests/test_free_cuisine_offer_evidence.py`): the quality score
  knew 33 cuisine keywords, but the offer patterns named only a
  handful, so "Free tacos for everyone", "Free sushi night", and
  "Free bagels in the lobby" classified as a bare mention with
  insufficient evidence and stayed under the ranking threshold
  however confident the classifier was. Only 6 of the 33 keywords
  read as an explicit offer in "free <food>" wording. The offer,
  complimentary, and negation patterns now derive from the same
  cuisine vocabulary as the quality score, matched as whole words
  in singular and plural form, so "free taco", "lunch will be
  provided", "complimentary tacos", and "no tacos" all read
  correctly, while "subs" inside "substance", "wings" inside
  "drawings", and "soda" inside "sodality" no longer score as food.
  The ambiguous singulars chip, wing, and sub are excluded from the
  offer patterns, so a free chip design workshop, a free wing of
  the museum, and a free sub for the teacher are not offers, while
  free chips, wings, and subs still are.
  Measured on the repository data: explicit evidence on labeled
  positives rises from 19 of 80 to 41 of 80 with none appearing on
  the 80 negatives, and on the seed events from 10 of 48 to 24 of
  48; the regenerated fixture digest now ranks 24 seed events
  instead of 10. The derived offer patterns join the ranking
  config, so the ranking hash recorded in a snapshot names the new
  recipe.
- Negated offers stated after the food words no longer rank as
  offers (`src/radar/features.py`,
  `tests/test_negated_offer_wording.py`): the evidence layer caught
  "no free pizza" and "food will not be provided", but the same
  negation after a specific food noun slipped through, so "Free
  pizza will not be served", "Free boba will not be provided",
  "Free coffee is not available", "Free donuts won't be served",
  and "We are no longer offering free pizza" all scored as explicit
  complimentary offers at 0.9 and ranked in the digest. Post-position
  and "no longer offering" negations now classify as negated
  evidence (likelihood 0.05, under the ranking threshold however
  confident the classifier is), evidence spans quote the negation
  instead of labeling it an offer, and genuine offers including
  "not just" phrasing and a negated cover charge in a separate
  clause still score as offers.
- Quality score counts each meal/snack signal once
  (`src/radar/features.py`, `src/radar/experiments.py`,
  `tests/test_quality_score_repeats.py`, `digest.md`): cuisine
  keywords already counted once and the returned keyword list was
  already deduplicated, but meal words added and snack words
  subtracted on every repeat, so a title and description both
  saying "dinner" scored as two dinners. Each distinct meal or
  snack keyword now counts once, distinct signals still stack, and
  the experiments ablation mirror follows the same rule so it stays
  comparable to the production score. The committed fixture digest
  is regenerated under the corrected ranking.
- Watchlist alerts match whole words, not substrings
  (`src/radar/watchlist.py`, `tests/test_watchlist_matching.py`): a
  favorite used to match anywhere inside a longer word, so "tea"
  alerted on team meetings, "rice" on price talks, and the default
  favorite "wings" on swings. Matching is now token based, so whole
  words and phrases match across punctuation and hyphens, a singular
  favorite finds its plural and the other way round, and duplicate
  favorites in any case never produce duplicate alerts. Favorites
  files also skip comment lines with leading spaces and deduplicate
  entries on load.
- Refresh deadlock after a not-modified response
  (`src/radar/live.py`, `tests/test_stage3_freefood_radar_11.py`): a
  304 advances the status record's last-good time without rewriting
  the snapshot, and a later failed or suspect refresh seeded its
  last-good time from the snapshot alone, moving it backwards. The
  monotonic check rejected that health record, so the pending
  suspect observation was never persisted and could never be
  confirmed; every refresh after the 2026-12-08 not-modified
  response failed the same way once the selected count dropped with
  the semester break. The refresh now carries forward the latest
  last-good time from either record. The fail-closed publication
  gate, last-good retention, and identical-observation confirmation
  are unchanged.
- P15: public claims now carry evidence provenance
  (`README.md`, `SBENGAGED-INTEGRATION.md`, `docs/EVIDENCE.md`,
  `pyproject.toml`, `src/radar/classifier.py`,
  `src/radar/digest.py`, `src/radar/features.py`, `APPLY.md`,
  `digest.md`):
  - New `docs/EVIDENCE.md` classifies every public
    classifier/evaluation claim as observed, constructed, inferred
    or unverified, with 0 metrics missing a provenance class, and
    records the error taxonomy, the validation record, and how the
    snapshot, status, dashboard, and demo artifacts relate.
  - The unproven "0.8 means food four times out of five" claim is
    removed from the classifier docstring, which now distinguishes
    the calibrated algorithm (sigmoid scaling fitted on the
    labeled-text training split) from observed feed calibration,
    which is unmeasured.
  - The ranking score is now named a heuristic ranking score
    everywhere it is shown (`features.heuristic_ranking_score`,
    with the earlier name kept as a compatibility alias), since its
    utility has not been empirically verified.
  - `pyproject.toml` no longer describes production multi-source
    scraping: the production source is the single public SB Engaged
    ICS feed.
  - Seeded demo scripts (`scripts/make_seed.py`,
    `scripts/build_digest.py`, `scripts/make_demo_gif.py`,
    `scripts/make_dashboard.py` demo path) are marked offline only,
    and the committed `digest.md` is regenerated from the fixed
    fixture `data/seed_events.json` (10 ranked events from the same
    fixture the previous 28-event digest was built from).
  - New tests (`test_stage3_freefood_radar_15`, 9 cases) pin the
    removed frequency claim, the heuristic ranking score label and
    known-answer value, the evidence-record coverage, the
    offline-only demo marking, and the digest regeneration from its
    fixed fixture.

### Added
- P13: production failure-injection and CI integration suite
  (`tests/test_publication_integration.py`,
  `scripts/validate_publication.py`, `src/radar/live.py`,
  `scripts/refresh_sbengaged.py`, `.github/workflows/sbengaged.yml`,
  `.github/workflows/ci.yml`):
  - New `scripts/validate_publication.py`, a standalone command that
    checks the snapshot contract, the status contract, the
    snapshot/status lineage cross-check, and that the rendered
    dashboard evidence names the same snapshot as the JSON files
    (same fetch time, same event IDs, same file hashes, no seeded
    records). A snapshot with missing source proof is rejected, and
    a missing snapshot is accepted only with a failed status.
  - The refresh workflow now calls the validator in the validation
    step and again before git add, and commits only when validation
    succeeded; CI runs the validator on the committed artifacts.
  - A refresh that finds a malformed prior snapshot or status file
    now fails with a typed message naming the record, and a renderer
    failure now ends the run with exit 1 and a typed message instead
    of an uncaught error, leaving the stale dashboard untouched for
    the validator to reject.
  - New tests (`test_stage3_freefood_radar_13`, 14 cases) run the
    full pipeline in temporary directories with no network: missing
    feed with zero prior snapshot and with a retained snapshot,
    empty feed suspect then confirmed on repeat, malformed ICS,
    malformed status and snapshot JSON, model failure, corrupt model
    provenance, renderer failure mid-publish, the commit-step
    decision, and validator rejection of intentionally missing
    source proof. Every failure case shows 0 seeded data in public
    output and the expected typed health state. Full suite: 197
    tests passing.

- P14: the refresh pipeline is now profiled and the model fit is cached
  (`src/radar/live.py`, `scripts/benchmark_pipeline.py`,
  `portfolio_ui/renderer.py`):
  - `scripts/benchmark_pipeline.py` profiles each stage on a controlled
    local copy of the real published snapshot (964 events, schema
    version 2) and reports wall time, peak memory and artifact bytes
    from the measured run only; the network fetch stage is opt-in and
    otherwise reported as not measured. Measured on the benchmark run:
    live fetch 4.67 s (8,942,381 bytes), snapshot load 0.02 s,
    classifier training 0.08 s, scoring 0.47 s, serialization 0.05 s,
    rendering 0.32 s (6,357,199 bytes); process peak RSS 279.7 MB. No
    speedup is claimed.
  - The fitted model is cached under `.cache/freefood-radar/model`,
    keyed on the recipe hash, the labeled file hash, and the sklearn and
    Python versions, with a manifest and artifact hash plus a probe
    verification before reuse. A data or version change is a cache miss
    and a corrupt artifact or manifest is never used; the refresh refits
    and repairs the cache. Cached and fresh scores are identical to
    1e-12.
  - Production HTML no longer carries the dormant demo payload: the
    seeded demonstration file leaves the sources list and provenance
    hashes and the demo-only descriptive fields leave the design payload
    (6,357,625 to 6,357,199 bytes). Demo mode is unchanged.
  - New tests (`test_stage3_freefood_radar_14`, 11 cases) pin identical
    cached scores, cache misses on data and config change, no cache use
    after corruption, the benchmark report shape, the demo-free
    production payload, and a refresh that reuses the cache. Full suite:
    174 tests passing.
  - `joblib` is now a declared dependency (`requirements.txt`,
    `pyproject.toml`); it was already imported directly.

- P11: refresh output and dashboard consumers now share a version 2
  contract for snapshots, status, diagnostics, model provenance, lineage,
  and event records (`src/radar/schema.py`, `src/radar/live.py`,
  `portfolio_ui/renderer.py`). It checks finite scores and nullability,
  canonical unique event IDs, timestamp ordering, source and status
  allowlists, count consistency, and the rule that a classifier cannot
  mark food as verified. Invalid versioned data stops before publication
  with a visible error. Complete version 1 snapshots and status records
  remain readable during the transition. A shared synthetic JSON fixture
  demonstrates the consumer format without representing live events.
  New tests (`test_stage3_freefood_radar_11`, 20 cases) cover round-trips
  for FR1 count-change states and rejected malformed records. The baseline
  at `02cac68`: 143 tests passing; after P11: 163 tests passing.

- FR7: an operations runbook now closes `SBENGAGED-INTEGRATION.md`. It
  covers the six things a maintainer needs without reading the workflow
  source: the daily 11:17 UTC refresh schedule, how to read a failed run
  (the scheduled refresh of Thu Oct 29, 2026 is recorded there as failed
  and not yet investigated), where the last good snapshots live and when a
  suspect result may replace one, how source schema changes are handled,
  the feed's data rights (public ingestion, withheld locations stay
  withheld, plus the wording-based detector's known limitation), and the
  model retraining decision rule (reviewed recipe changes only, never on
  the held-out labels). New tests (`test_stage3_freefood_radar_7`, 9
  cases) pin the runbook's coverage of all six topics, prove a fixture
  refresh completes with networking blocked, that importing the
  integration performs no fetch, and that the published JSON artifacts
  carry no authentication-shaped data. Full suite: 143 tests passing.

### Changed
- P3: event scoring now separates the questions the old single signal
  conflated (`src/radar/features.py`, `src/radar/digest.py`,
  `src/radar/models.py`, `src/radar/live.py`):
  - A structured evidence layer reads each title/description into
    categories: explicit complimentary offer, indirect mention, priced
    sale, bring-your-own, negated offer, restricted eligibility, RSVP
    prerequisite, limited quantity, and insufficient evidence.
    Deterministic high-precision patterns decide the explicit
    categories; the trained classifier remains one candidate signal,
    combined under the evidence and never treated as proof on its own.
  - The ranking probability is now the likelihood of a complimentary
    offer. Access and quality caveats travel as separate neutral flags
    on the event and in snapshot rows, and eligibility is reported as
    general or restricted instead of being baked into the score.
  - "While supplies last", "limited" and "RSVP" no longer add quality
    points in `quality_score`; they are caveats, not extra value.
  - When positive and negative evidence conflict, the event is marked
    uncertain and held out of the ranked digest for review instead of
    being guessed at. A bare food mention stays below the ranking
    threshold however confident the classifier is.
  - Scores are described everywhere as unverified model estimates.
    The historical labeled-data metrics stay untouched for comparison;
    a label-based ranking comparison is still deferred until vouched
    held-out labels exist, and no improvement is claimed.
  - New fixture tests (`test_stage3_freefood_radar_3`, 14 cases) pin
    the eight adversarial phrases, the conflict abstention, the
    differing eligibility flags, and the no-extra-value caveats.
    Full suite: 134 tests passing.

### Fixed
- FR2: calendar revision precedence is now documented against its
  standards source and recurrence instances carry an explicit identity
  (`src/radar/scrapers/sbengaged.py`, `SBENGAGED-INTEGRATION.md`):
  - The precedence follows iTIP message sequencing (RFC 5546 section
    2.1.5): within one identity the highest SEQUENCE obsoletes every
    lower revision (RFC 5545 section 3.8.7.4), so a cancellation with a
    higher SEQUENCE wins even when its LAST-MODIFIED is older than the
    active record's, and the reverse conflict does not. LAST-MODIFIED
    remains the secondary key; the integration contract records why
    DTSTAMP is not used as the tie-break for this publisher.
  - Deduplication identity is the UID plus RECURRENCE-ID for a
    recurrence instance, so an override instance is never merged with
    its master record. Recurrence expansion is still unsupported (the
    publisher feed is already expanded), and the failure a
    recurrence-set property triggers now names the offending instance.
  - New regression tests (`test_stage3_freefood_radar_2`, 5 cases in
    `tests/test_sbengaged.py`) pin the conflicting-revision cancellations
    in both feed orders, the winning revision's content, the named
    recurrence failure, and the failed-refresh behavior that keeps the
    last good snapshot. Full suite: 120 tests passing.

### Fixed
- P12: the SB Engaged fetch boundary now fails closed on the whole HTTP
  chain (`src/radar/scrapers/sbengaged.py`):
  - A slow or failed origin robots read (timeout, connection error) raises
    a feed error instead of surfacing a raw transport error, and the
    robots read itself must stay on approved HTTPS hosts.
  - Every redirect hop must stay on an approved HTTPS host without
    embedded credentials; a redirect loop is a contract failure and is no
    longer retried as a transient error.
  - The robots policy of the host a redirect lands on is enforced: a
    same-host landing path is rechecked against the origin policy, and the
    CampusGroups static host's own robots file is parsed and enforced when
    it publishes one (an unavailable check fails the fetch; no published
    file means no restrictions to enforce).
  - Cookies set by any response during a fetch are dropped before the
    fetch returns; only public metadata is recorded.
  - New mock-only regression tests in `tests/test_sbengaged_http.py`
    (`test_stage3_freefood_radar_12`, 30 cases) cover redirect statuses,
    cross-host and credentialed redirect URLs, HTTPS downgrade, content
    type rejection, oversized streams, robots failures, redirect loops
    and cookie retention. Full suite: 115 tests passing.

### Fixed
- FR4: refreshes are now conditional, versioned and inspectable
  (`src/radar/scrapers/sbengaged.py`, `src/radar/live.py`):
  - `fetch_calendar` sends back the last good snapshot's ETag and
    Last-Modified as If-None-Match and If-Modified-Since. A 304 response
    returns no body and the refresh keeps the snapshot file byte for byte
    while moving health forward (last attempt and last successful fetch,
    state fresh, not_modified recorded).
  - Transient fetch failures (429 and 5xx, or a transport error) are
    retried up to 3 attempts with exponential backoff; other failures
    raise immediately. Retries refetch the whole feed, so UIDs are still
    deduplicated by the parser and no partial result is kept.
  - The model recipe is frozen as `MODEL_CONFIG` in `src/radar/live.py`
    with an immutable SHA-256 config hash. Every snapshot and status file
    now carries one lineage record (schema version, source URL, source
    SHA-256, source ETag and Last-Modified, model hash), and the status
    file carries a state of fresh, stale or failed plus the model hash,
    so a status view can mark stale and failure states and the model
    hash without reading the snapshot. Atomic last-good behavior is
    unchanged: a failed or suspect refresh never replaces the last good
    snapshot.
  - New regression test `test_stage3_freefood_radar_4` (11 cases) pins
    the acceptance fixtures, including the 304 byte-identity case, the
    bounded-retry case and the stale and failed state cases. Full suite:
    85 tests passing.
  - Note: no dashboard HTML or generator output was changed in this
    item; the status and snapshot fields above are the data a status
    view reads, and any dashboard marking that needs new HTML is a
    dashboard-batch follow-up.

## [v1.0.0] - 2026-10-30

### Docs
- Centered the README header: uniform dark badge labels and three action buttons in the dashboard palette (Open Dashboard, Explore Method, Run Locally).

### Fixed
- P2: standards-aware ICS validation and a zero-selection proof for the SB
  Engaged calendar feed (`src/radar/scrapers/sbengaged.py`,
  `src/radar/live.py`, documented in `SBENGAGED-INTEGRATION.md`):
  - A date DTEND is treated as an exclusive end and must be strictly later
    than the DTSTART date; a date event with no DTEND or DURATION lasts one
    day. A valid DURATION sets the end as elapsed time (added in UTC, so a
    daylight saving transition does not stretch or shrink it); an invalid
    DURATION, or DTEND together with DURATION, is an invalid record. A timed
    event with neither gets no invented duration and carries
    `duration_unknown: true`.
  - RRULE, RECURRENCE-ID, RDATE and EXDATE now all fail the refresh
    visibly instead of silently dropping or inventing occurrences.
  - UID precedence is frozen: SEQUENCE first, LAST-MODIFIED second, first
    occurrence wins an exact tie. A changed UID is a distinct listing and
    cannot resurrect a cancelled listing under the old UID.
  - Parse diagnostics count every newest UID in exactly one stage
    (selected, cancelled, out of window, invalid), and a zero selected
    count is `verified_empty` only when every UID is cancelled or out of
    window with no invalid records; otherwise it is
    `zero_unverified_suspect` (then `zero_unverified_confirmed` on a second
    identical observation), never a verified zero.
  - New regression test `test_stage3_freefood_radar_2` (26 cases) pins the
    acceptance fixtures, including the DST fall-back, floating-time,
    malformed-percentage and FR1-compatible verified-zero cases. Full suite:
    74 tests passing.
- P1: the production dashboard can no longer carry seeded demonstration data.
  `portfolio_ui/renderer.py` now splits production render mode from the
  explicit offline demo mode at the generator/data-contract level:
  - Production (default) requires a valid `public_source_snapshot` payload
    (classification, schema version and per-event source validated at the
    publication boundary) or renders a marked no-snapshot status-only state
    with zero event listings. It never reads `data/seed_events.json`, never
    packages seeded event records, and replaces seeded demonstration charts
    with explicit redaction markers while keeping the separately labeled
    historical evaluation figures (classifier report, calibration) in place.
  - A snapshot containing seeded records is rejected loudly and never
    rendered (`scripts/refresh_sbengaged.py` publication check).
  - Demo generation is now explicit only: `scripts/make_dashboard.py --demo`
    writes to a non-production path (default `docs/demo-dashboard.html`) and
    refuses the production artifact path; `renderer.py --mode demo` likewise.
    Without `--demo`, `make_dashboard.py` refuses to build when no public
    snapshot exists instead of silently falling back to seeded content.
  - New regression test `test_stage3_freefood_radar_1` (8 cases) pins the
    acceptance fixtures. Full suite: 48 tests passing.
  - Note: the dashboard-side dispatch that routes a no-snapshot production
    render to the marked status-only view (instead of the demo fallback) and
    the workflow publication gate are tracked as follow-ups; no dashboard
    HTML or workflow YAML was changed in this item.
- FR1: a syntactically valid but empty feed, or a severe drop in the
  selected-event count, can no longer silently replace the last good SB
  Engaged snapshot as a successful refresh. `refresh` in `src/radar/live.py`
  now classifies every count change (`initial`, `stable`, `grew`, `shrank`,
  `verified_empty`, `empty_suspect`, `severe_shrink_suspect`, and
  `_confirmed` variants) and records the state plus previous/current counts
  in `data/sbengaged-status.json` and the snapshot diagnostics.
  - A feed whose components are all cancelled, expired or outside the
    window is a verified zero and replaces the snapshot immediately.
  - A feed with zero components, or a drop below half of a snapshot with
    at least 20 selected events, fails the refresh and keeps the last good
    snapshot; it is accepted only when a second, identical observation
    (same selected count, same source hash) confirms it.
  - `parse_calendar` diagnostics now also report `out_of_window`, so a
    verified zero can be told apart from a contract problem.
  - New fixtures (`tests/fixtures/sbengaged_*.ics`) and 8 refresh-level
    tests in `tests/test_feed_guards.py` cover both failure modes.
    Full suite: 40 tests passing.
