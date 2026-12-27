# Independent-test readiness: publication WP1

**Status: preparation started; the independent experiment is not complete.**

This is the first work package in the [publication experiment plan](PUBLICATION_EXPERIMENT_PLAN.md). Its deliverable is the existing, genuinely new **3,840-attempt / 240-condition** classification comparison—not another score on the old public test or development pilot.

This PR checks public prerequisites and records present-machine availability. It does not open the private final plan, seed, inputs or outcomes; run physics or model inference; train or calibrate a model; or authorize final collection. See the [current readiness record](../records/publication_step1_readiness_v1.json) for observed checks and remaining gates. Historical acceptance is not a fresh runtime check.

## 1. Keep the accepted experiment unchanged

The authoritative contracts are the [independent-test protocol](INDEPENDENT_TEST_PROTOCOL.md), [public policy](../protocols/independent_test_v1/policy.json), [public final commitment](../protocols/independent_test_v1/final_commitment.json), and [full-model freeze](FULL_MODEL_FREEZE.md).

- Five existing object families; 240 new condition groups, eight configurations per group, two paired error draws: 3,840 planned attempts.
- The same eleven pre-grasp inputs, 2,560 TRAIN examples, frozen preprocessing and grouped-CV selections. No TRAIN-plus-validation refit.
- Ten accepted fitted routes, plus the TRAIN-prevalence scoring reference. Preserve the historical L2, squared-loss LASSO plus L2, original RF, physical proxy, two direct L1 routes, fixed/selected XGBoost and fixed/selected TabICLv2 identities.
- The CV-selected TabICLv2 remains the primary TabICL route; the fixed route is diagnostic. Neither is reselected using validation or final outcomes.
- Log loss is primary; Brier, ROC-AUC, balanced accuracy, failure recall and labelled confusion matrices are secondary. The classification threshold remains 0.5, with ties classified as success.
- Use the existing 2,000 paired, family-stratified bootstrap resamples of whole condition groups. Intervals are descriptive under this constrained design, not an automatic superiority or equivalence test.

This same-domain classification study does not establish unseen-geometry generalization, real-robot transfer, or improved configuration-policy execution.

## 2. What can be checked without unsealing the test

The public preparation checks should establish:

1. Frozen data, split/CV manifests, public policy, final commitment and accepted evaluation implementation still match the recorded acceptance identities.
2. Both model inventories, input-location manifests and the accepted ten-model roster agree on artifact identities and roles.
3. The public data loader returns only TRAIN and development-validation partitions, with the expected group counts and three TRAIN folds.
4. Regression coverage still rejects changed policies, omitted trials/routes, substituted artifacts, leaked outcome fields, and incomplete prediction chunks.
5. The recorded model-cache, interpreter and simulator locations are classified as available, unavailable, or not checked. File availability alone is **not** version validation, artifact acceptance, or successful inference.

The sealed final directory is not an input to these checks. Synthetic plans created by unit tests are not the real sealed plan.

From the course checkout:

```sh
uv sync --locked --python 3.12
uv run --locked python data_access.py
PYTHONPATH=tests uv run --locked python -m unittest \
  test_independent_test_design test_development_pilot test_full_model_freeze
```

These are data-access and boundary checks, not a rerun of the 320-trial pilot, an all-model prediction rehearsal, or the independent experiment. Preserve actual command output and any failed attempts; do not replace an unavailable artifact with a newly trained substitute.

The first live check found that the historically recorded core interpreter still existed but lacked `joblib` package metadata. Its [failed preflight](../records/publication_step1_preflight_attempt_01_v1.log) is retained. The old environments and approved registry were not modified. Separate runtimes were restored using the unchanged core and TabICL lockfiles and `requirements-xgboost-handoff.txt`; no model was retrained or replaced.

The existing freeze entry point supports **source/artifact/runtime preflight without model deserialization or prediction**, including explicit interpreter rebinding. Set `MODEL_CACHE`, `CORE_PYTHON`, `XGBOOST_PYTHON`, and `TABICL_PYTHON` to the approved cache and exact-version runtime paths; choose a new `FREEZE_DIRECTORY` outside Git. The current run's exact locations and commitments are recorded in the readiness JSON.

```sh
uv run --locked python full_model_freeze.py prepare \
  --model-root "$MODEL_CACHE" \
  --core-python "$CORE_PYTHON" \
  --xgboost-python "$XGBOOST_PYTHON" \
  --tabicl-python "$TABICL_PYTHON" \
  --reviewed-by "Runtime-only rebinding of the previously accepted model roster" \
  --output "$FREEZE_DIRECTORY"
```

This is not automatic approval of arbitrary artifacts: the recorded model/source/environment identities must match the already-reviewed inventory. Compare the old and rebound model entries and require that only `python_executable` changed. Retain the new review commitments outside the runtime bundle, preserve the historical review, and obtain custodian acceptance of the actual binding before collection. Temporary runtime paths may expire and must be rechecked at the execution stage.

The check covers model-side package versions and retained bytes, not the simulator environment or collection/export implementation. A failed preflight is a blocking prerequisite, not permission to skip a model or weaken the accepted version constraints.

## 3. Collection is a separate implementation and custody gate

The repository's existing entry points have deliberately limited responsibilities:

| Entry point | Supported responsibility | Not permission to do |
| --- | --- | --- |
| `run_development_pilot.py` | Execute only the byte-pinned public 320-trial pilot | Pass a private final plan or relabel pilot trials as final |
| `audit_development_pilot.py` / `verify_pilot_export.py` | Audit and cross-check pilot evidence | Treat a pilot-only audit/export as acceptance of a new final batch |
| `full_model_freeze.py prepare` | Review exact artifacts, submissions, sources and runtime bindings | Train replacements, automatically approve arbitrary model files, or collect final data |
| `final_evaluation.py predict` / `score` | Predict on an approved exported batch, retain a lock, then join committed labels and score | Settle scenes, run the collector, audit physical evidence, or choose parameters from outcomes |

Before collection, provide a reviewed **final-purpose collector, physical audit and batch exporter**. Reuse the unchanged physical runner and dense observer where appropriate, but do not remove the pilot-only guards or change frozen source identities merely to bypass them. The final path must:

- Require the externally retained final-purpose model-review commitment before any sealed-plan access or physics execution.
- Verify the custodian's concrete plan against its already-published commitment without printing private seeds, planned conditions or outcomes into public logs.
- Preserve the exact controller, assets, runtime, success predicates, full attempt budget and paired execution-error design.
- Preserve every ordinary failure as label 0 and every invalid/numerical/software attempt as an explicit nonlabel. No selective retries, replacements or class-balance stopping.
- Record dense physical evidence and independently audit the acceptance predicates. Reconcile every planned attempt; an incomplete or unusable batch blocks the confirmatory comparison.
- Export settled pre-grasp features with the exact final row/group identities, separately from labels. The export manifest must satisfy the existing final-evaluation contract.
- Keep raw evidence, labels and custody material outside Git. Use new output directories; retain failed runs rather than overwriting them.

A public hash-consistency check cannot certify those physical or custody responsibilities.

## 4. Finish WP1 in this order

1. **Resolve the research boundary.** Keep the current frozen ten-model study unchanged. Any new calibrator, feature set or learning-curve model belongs to a separately reviewed study; it cannot inherit an untouched-test claim after seeing these outcomes.
2. **Restore and bind exact resources.** Locate the accepted model bundles and source snapshots, restore locked environments, and verify their recorded identities. Recover exact approved artifacts rather than retraining or accepting approximate versions. Follow [FULL_MODEL_FREEZE.md](FULL_MODEL_FREEZE.md) for runtime rebinding and retention of review commitments.
3. **Review the final collector/audit/export path.** Exercise its boundary cases on isolated fixtures and public development evidence, not on the real sealed conditions. Declare any material protocol change before collection; it is not an undocumented continuation of v1.
4. **Custodian collection and integrity audit.** Only after all gates pass, verify and execute the committed private design. Keep all attempts and separate unusable cases; do not score a convenient subset.
5. **Prediction lock before label access.** Use the accepted final-purpose registry on the complete label-free export, retain the prediction commitment independently, and only then release/join labels for scoring. Explicitly pass `--reference logistic` to `final_evaluation.py predict`, matching the frozen amendment; the CLI's default constant reference is not the declared Logistic contrast.
6. **Publish a complete evidence package.** Report every frozen route, metrics and paired intervals, all-attempt accounting, exact software/model identities, protocol deviations and limitations. Release the committed plan and reproducibility material at the protocol's declared release point, not before prediction/outcome locking.

**WP1 completion criterion:** the genuine complete new batch has passed physical/data audits, all frozen predictions were locked before label joining, and the shared final evaluator produced a reproducible comparison. A planning PR, passing unit tests, historical model acceptance, or a new readiness record does not meet that criterion.
