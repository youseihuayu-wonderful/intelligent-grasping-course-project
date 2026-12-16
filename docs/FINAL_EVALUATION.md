# Reviewed models, locked predictions, and independent evaluation

## Scope and current evidence

`final_evaluation.py` supplies the evaluation chain after a custodian has exported a collected batch: reviewed model loading, label-free input checks, inference, an externally retained prediction commitment, exact label joining, and scoring. It does not train models, run MuJoCo, collect the final batch, inspect a concrete sealed plan/seed, or select settings from final outcomes.

The original single-model rehearsal uses the unchanged **public 320-trial / 20-condition development pilot** and the existing trusted Logistic reference. It is not a new blind final test or evidence that the classmates' unfinished methods work. The public data contain 140 successes and 180 failures. The committed `results/final_evaluation_development_v1/` and `records/final_evaluation_{prepare,predict,score}.json` preserve that run; its 71-test record is in `records/final_evaluation_tests.log`.

No final simulation trials or project-model training were performed. Tests also exercise deterministic isolated fixtures, not new project training. The public final commitment remains unchanged and the actual final inputs/seed remain outside this checkout.

The [additional LR + original RF rehearsal](LR_RF_DEVELOPMENT.md) reuses these same entry points with two reviewed artifacts and a separately retained local prediction commitment. Its inputs, predictions, scores and verification record are separate; it remains public development evidence, not final testing.

## Entry points

1. `prepare-development`: exports only the byte-pinned public pilot into separate `batch/inputs.csv` and `labels/labels.csv`. It is deliberately not a general labelled-final-data loader.
2. `predict`: accepts a label-free batch and an explicitly approved, externally hash-pinned model registry. All review/environment/source/artifact checks precede any joblib deserialization. Every reviewed model must succeed. This stage cannot receive a label path and does not reopen the labelled pilot source.
3. `score`: first authenticates the externally retained prediction-lock hash, implementation/runtime identity, and every snapshot; only then reads the separately committed label file and joins by full identity. Missing, extra, duplicate, mismatched or nonbinary labels block the complete comparison.

The existing `evaluate_models.py`, `baseline.validation_metrics`, and `evaluation_uncertainty.grouped_bootstrap` remain validation-only. They still reject test/pilot rows. A shared `evaluation_statistics.py` supplies identical metric mathematics to both entrypoints; no row is renamed validation to bypass a guard.

## Safe public rehearsal

Use the project's locked Python 3.12 environment. Prediction loading currently requires **POSIX no-follow directory-descriptor support** (tested on macOS); unsupported platforms fail closed. Generic statistics and existing validation tooling do not acquire that restriction. Loader-dependent tests explicitly skip when this OS capability is unavailable.

The supplied registry `protocols/final_evaluation/reference_development_review.json` approves only the known assistant-created reference for **development**, not for a final model freeze:

- Model bytes: `487a03486b52b84613015c4d2ae9aa805b808557286821485f34db1582e7300d`.
- Approved registry bytes: `7fc250c93245e80e4c148843c9ea2aacd63c71d719e61b6f5dc8ce856a03268d`.
- Registry purpose: `development`; it cannot authorize final-purpose inference.

Use a new output directory for every rehearsal. Bash example, using only `uv` and Python for JSON extraction:

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PREPARE_JSON=$(uv run --locked python final_evaluation.py prepare-development \
  --output results/final_evaluation_rehearsal_local/export)
printf '%s\n' "$PREPARE_JSON"
PREDICTION_JSON=$(uv run --locked python final_evaluation.py predict \
  --batch results/final_evaluation_rehearsal_local/export/batch \
  --review protocols/final_evaluation/reference_development_review.json \
  --review-sha256 7fc250c93245e80e4c148843c9ea2aacd63c71d719e61b6f5dc8ce856a03268d \
  --output results/final_evaluation_rehearsal_local/predictions)
printf '%s\n' "$PREDICTION_JSON"
LOCK_SHA=$(printf '%s' "$PREDICTION_JSON" | uv run --locked python -c \
  'import json,sys; print(json.load(sys.stdin)["lock_sha256"])')
LABELS_SHA=$(printf '%s' "$PREPARE_JSON" | uv run --locked python -c \
  'import json,sys; print(json.load(sys.stdin)["labels_sha256"])')
uv run --locked python final_evaluation.py score \
  --predictions results/final_evaluation_rehearsal_local/predictions \
  --lock-sha256 "$LOCK_SHA" \
  --labels results/final_evaluation_rehearsal_local/export/labels/labels.csv \
  --labels-sha256 "$LABELS_SHA" \
  --output results/final_evaluation_rehearsal_local/scored
```

These commands reuse a specifically reviewed reference. **Do not calculate an approval hash from an arbitrary teammate-supplied registry and treat the matching hash as a review.** A custodian must first inspect its source, dependencies, producer history and exact artifact, approve those identities, and distribute the registry commitment independently.

## Review registry and trusted code

The registry declares `schema_version`, `purpose`, `reviewed_by`, and a nonempty `models` list. Each model specifies:

- Unique `model_id` and `output_kind` (`probability` or `deterministic`).
- Portable relative `.joblib` artifact path beneath the explicit `--model-root`, plus exact SHA-256.
- Nonempty inventory of reviewed relative Python source paths and hashes.
- Exact runtime versions: Python major/minor, NumPy, SciPy, scikit-learn, joblib, and additional distributions such as XGBoost when required.

Only after every entry passes preflight are pinned artifact bytes deserialized. Probability models must expose binary classes and `predict_proba`; the positive column is located by class label 1. Deterministic models may expose `predict` but must emit only 0/1. Estimators receive fresh dictionaries containing only the approved features, never IDs, labels or diagnostics. No fitting or fabricated fallback occurs.

Joblib is executable trusted code, not a safe format for unknown files. The registry is the custodian's authorization boundary, not a sandbox. Source/dependency inventory completeness and import locations remain review responsibilities; hashes cannot establish harmlessness or actual training history.

## Batch export contract

Input columns must be exactly:

```text
row_index,trial_id,group_id,split,target,scale,mass_kg,sliding_friction,x_m,y_m,yaw_rad,opening_m,closing_force_n,close_trigger_m,descent_speed_m_s
```

Labels are separate and use:

```text
row_index,trial_id,group_id,split,success
```

The batch directory contains `inputs.csv` and `manifest.json`. The manifest has exactly these fields:

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer 1 |
| `purpose` | `development` or `independent_final` |
| `protocol_id` | The published `course_independent_test_v1` |
| `policy_sha256` | Exact published policy identity |
| `input_file` | `inputs.csv` |
| `inputs_sha256` | Exact label-free CSV bytes |
| `source_dataset_sha256` | Custodian's source-collection identity; final must differ from public v1/pilot |
| `collection_plan_sha256` | Published pilot/final commitment, according to purpose |

The future final exporter is a **custodian responsibility after model freeze and collection**, not an excuse to open the sealed plan now. This runner reads only the public policy/commitment and supplied collected export, never the private plan.

Checks enforce canonical complete row indices, unique trial/group identities, true purpose-specific namespaces and split (`pilot/train`, `final/test`), finite features, permitted physical/control values, full family strata, 16 paired trials per group, eight distinct commands with identical command settings across paired draws, and the final complete physical grid/control-pool coverage. Settled observable poses are not forced to be identical to nominal grouping poses. Nominal pose exclusions, actual physics validity, latent seeds and label predicates still require the existing collection/audit process; the scorer does not certify them.

Development is pinned to the exact complete public 320-row export, not a convenient subset. Final exports require 3,840 rows, 240 groups and 48 groups per existing family. Changing a pilot flag cannot promote pilot rows into final evidence.

## Prediction locking and label release

`predict` saves copies of the input, batch and review manifests, per-model prediction CSVs, and `prediction_lock.json`. The lock binds those bytes, all model IDs/artifact identities/output kinds, the training-only constant prior, the comparison reference, evaluator source hashes and metric runtime versions. Its exact SHA is printed before scoring. Files are made read-only to prevent accidental edits; file permissions alone are not a security guarantee.

The custodian must retain the expected review, prediction-lock and approved-label hashes **outside the mutable prediction bundle**. In an actual blind study, retain/publish the nonrevealing prediction commitment before releasing labels. Replacing a manifest together with its files cannot satisfy the previously retained lock hash. Changing code or the metric environment between locking and scoring also fails; version any intentional change and generate a fresh development run instead of rewriting history.

Scoring never deserializes model artifacts. It verifies every model snapshot before label access, requires every authoritative label exactly once and aligned on all identity fields, and refuses nonlabels or partial batches. There is no silent model/row drop, threshold adjustment, selective retry, overwrite, or class-balance stopping rule.

## Outputs and interpretation

The scored directory contains `report.json`, `summary.md`, `uncertainty.json`, `calibration.json`, and every misclassification in `errors.csv`. The constant reference is estimated from frozen TRAIN labels only. Log loss is primary; Brier, ROC-AUC, balanced accuracy, failure recall and labelled confusion matrices remain available. Uncertainty uses the existing 2,000 paired whole-condition draws within target family, seed 5644. It is descriptive, not proof of superiority or guaranteed population coverage.

Deterministic rules use explicitly declared 0/1 encoding. They are not included in probability-model rankings or calibration plots; any probability losses shown for them describe that deterministic encoding, not estimated probability reliability.

The shipped final policy still requires the four primary IDs `logistic`, `lasso_logistic`, `random_forest`, and `xgboost` before final inference. A new L1 experiment or a rule does not silently replace those methods: review a protocol amendment before a changed final study. A final-purpose review, complete approved model set, actual collected final export and retained commitments are required. **No real final-purpose run or collection has occurred in this delivery.**
