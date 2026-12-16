# Full-model freeze acceptance

This integration accepts **fitted artifacts**, not a new training run. It must precede collection of the independent final batch. The published collection policy and final-plan commitment remain unchanged. No private plan, seed, input or label file is needed by this workflow.

## Frozen roster

| ID | Role |
|---|---|
| `logistic` | Historical three-C L2 reference; not a twelve-candidate rerun |
| `lasso_logistic` | Squared-loss LASSO selection followed by L2 logistic |
| `random_forest` | Original published candidate 8; not the Windows candidate 4 reproduction |
| `rule_proxy` | TRAIN-fitted logistic on a physical proxy, not a physics oracle |
| `l1_logistic_main` | Matt's original-feature L1 route, C = 0.1 |
| `l1_logistic_interactions` | Matt's 45 numeric interactions plus main effects, C = 0.3 |
| `xgboost_baseline` | Fixed diagnostic baseline |
| `xgboost` | TRAIN-CV-selected candidate 1 |
| `tabicl_v2_fixed` | Fixed eight-ensemble diagnostic |
| `tabicl_v2_tuned` | TRAIN-CV-selected candidate 9: 32 ensembles, temperature 0.9 |

The scorer adds the frozen TRAIN-prevalence reference. This gives ten fitted routes and eleven scoring routes. Fixed diagnostic variants do not replace CV-selected variants because of validation results. All comparisons remain descriptive, not multiplicity-adjusted superiority tests.

Direct L1 logistic does **not** replace squared-loss LASSO plus L2. Historical search budgets and externally pretrained TabICL are disclosed rather than described as equal-compute methods.

## Evidence and provenance

- `handoffs/model_artifact_inventory_v1.json`: eight native artifact/source/environment inventories.
- `handoffs/tabicl_v2_artifact_inventory_v1.json`: two immutable source-bound TabICL bundles.
- `handoffs/full_model_input_locations_v1.json`: explicit repository/cache locations, rebound to the actual machine before scoring.
- `provenance/handoff_repair_v1/`: original records and maintainer-repair/replay evidence.
- `handoffs/tabicl_v2_v1/`: original reports, predictions and execution records from PR8 revision `8b4b106`.
- `handoffs/reference_v1/source/baseline.py`: exact historical LR training entry; current shared scoring code is not retroactively attributed to that run.

Matt/Ben accepted objects come from documented maintainer repairs. Their original submissions remain historical evidence. Missing original Matt logs/full-precision CV coefficients and Ben's original environment are not reconstructed. Content-addressed repair-source snapshots identify the actual repaired sources; a later integration commit is not a training-time commit.

TabICL retains its original 2,560-row TRAIN context, checkpoint, package revision, preprocessing and fitted settings. It does not fine-tune foundation-model weights. Uncommitted work in other worktrees is excluded.

## Runtime contract

- Eleven pre-grasp raw inputs; IDs, outcomes and diagnostics never reach estimators.
- Same frozen TRAIN/CV/640-row development-validation identities.
- Class-1 probabilities; decision `p >= 0.5`, including ties.
- Separate exact-version Python environments for core, XGBoost and TabICL.
- All source/artifact/runtime preflights pass before any artifact is deserialized.
- No-follow retained descriptors, child rehashing and private verified snapshots prevent pathname replacement or in-place changes from substituting unreviewed bytes.
- Reviewed-source imports come from the pinned snapshot, not the launcher's imported modules.
- TabICL uses consecutive query chunks of at most 128, with a fresh restoration of the **same complete frozen model/context** for each chunk. The final partial chunk is retained. The existing 600-second child cap applies per chunk, not to the whole future 3,840-row batch. Any failed chunk blocks all-model locking; no samples or models are dropped.
- CPU thread environment variables are fixed to one; auto-download is disabled. This is trusted-code execution, **not an OS security sandbox or an enforced RSS cap**.

Large bundles remain outside Git. TabICL's original bundle URLs and checksums are recorded in its Step 5 delivery evidence. Other accepted artifacts must be materialized from the maintainer's hash-bound cache; this command does not publish binaries or invent download links.

## Acceptance commands

Run from this integration checkout. `MODEL_CACHE` is the directory containing the reviewed `<model_id>/model.joblib` or `model.zip` and `sources/` hierarchy. Existing source/requirements and TabICL's locked project define the environments. The optional interpreter arguments rebind machine paths without resolving away virtual-environment launcher symlinks; versions must still match exactly.

```sh
python full_model_freeze.py prepare \
  --model-root "$MODEL_CACHE" \
  --core-python "$CORE_PYTHON" \
  --xgboost-python "$XGBOOST_PYTHON" \
  --tabicl-python "$TABICL_PYTHON" \
  --reviewed-by "Maintainer source/artifact review requested by Shihua Yu" \
  --output "$FREEZE_DIRECTORY"
```

This is an authorization act after source review, not an automatic trust decision for arbitrary submissions. Retain the printed development and final review SHA-256 values independently of the mutable review directory.

Use the generated `*.validation-submissions/` manifests with `evaluate_models.py`, reference `logistic`, for the common 640-row comparison. It reuses predictions, fits no model, and computes the existing 2,000 paired family-stratified whole-group bootstrap draws.

```sh
python full_model_freeze.py rehearse \
  --freeze "$FREEZE_DIRECTORY" \
  --review-sha256 "$EXTERNALLY_RETAINED_DEVELOPMENT_REVIEW_SHA256" \
  --model-root "$MODEL_CACHE" \
  --output "$NEW_PUBLIC_REHEARSAL_DIRECTORY"
```

The rehearsal executes every model on the unchanged complete **320-row public pilot**, locks all ten prediction files, retains the lock outside the prediction bundle, and only then joins the already-public labels for scoring. It is real frozen-model inference, not cached outputs masquerading as inference. Public labels are not blinded final evidence. Earlier failed attempts must be retained, not overwritten.

## Independent-final gate

Acceptance means readiness for the custodian-controlled next stage, **not completion of the final experiment**. Use the separately pinned `independent_final_review.json` and the existing `final_evaluation.py predict` / `score` commands. The final export must satisfy the unchanged 3,840-attempt / 240-condition protocol. Retain every attempt, including explicit unusable nonlabels; do not replace unfavorable trials.

Predictions, review, code, runtime, trial identities and source commitments are checked before final labels are joined. No retraining, calibration, threshold tuning, selective retries, or model substitution follows final outcomes. Any changed statistical model requires a new pre-outcome review, not a relabeled old result.

This gate covers same-domain probability prediction. It does not demonstrate faster physical execution, globally optimal control, unseen geometry, or real-robot transfer. Final results belong in the shared report only after the genuine independent test is completed.
