# RF reproduction audit — development evidence only

This is an independent acceptance check of published RF artifacts, not a new classifier, training run, physical experiment or final test. It does not accept the separate physical-proxy assignment. Original candidate 8 remains the main RF reference; Francesco's x86 candidate 4 is supplementary reproduction evidence.

## Reproduce the audit

From this checkout, install the existing environment with `uv sync --locked`, then run:

```sh
uv run --locked python audit_rf_reproduction.py \
  --cache-dir ../rf-audit-evidence \
  --output results/rf_reproduction_audit_local
```

The first run downloads the exact files pinned in [the audit protocol](../protocols/rf_reproduction_audit_v1.json), including the saved models. All downloaded content stays in the external cache; no downloaded Python is imported or executed and no model is deserialized in this mode. SHA-256 and byte counts are checked before the source/CV and prediction checks. Cached mismatches are rejected, not replaced. Raw bytes are preserved, including Windows line endings. No GitHub login, API key, MuJoCo or additional Python dependency is needed.

Once the cache is complete, append `--offline` to forbid network downloads. Every output directory must be new. Do not use a repository checkout, frozen data directory, result directory or an ancestor of the output as the cache.

### Optional saved-model replay (macOS only)

```sh
uv run --locked python audit_rf_reproduction.py \
  --cache-dir ../rf-audit-evidence \
  --output results/rf_reproduction_audit_replay_local \
  --offline --replay
```

`--replay` is an explicit, fail-closed macOS operation, not an unrestricted joblib fallback. It only permits the two previously reviewed model hashes hard-coded in `rf_audit_replay.py`. Each model runs once in a fresh deny-default `sandbox-exec` process with a clean environment and bounded thread settings. Read, write and network-denial canaries are checked **before** joblib is imported or the saved model is loaded. The worker receives only the 11 approved pre-grasp features: no labels, IDs or expected probabilities. The parent compares the resulting class-1 probabilities against the separately verified submission CSV.

On other operating systems, omit `--replay`: source/CV/CSV checks still work, and the conclusion explicitly says replay was **not run**. Requesting replay on an unsupported system fails rather than claiming a successful replay. Canaries demonstrate those tested denials, not a formal sandbox security proof. Only the worker loads models; the parent does not unpickle them. Hashes alone do not make arbitrary pickles safe—this tool is deliberately limited to two pre-reviewed artifacts.

## What is checked

- 38 immutable inputs: commit, repository path, byte count and SHA-256; 14 producer-indexed artifact hashes.
- Frozen v1 data and canonical grouped TRAIN folds, including global-to-TRAIN-local identities and held-out coverage. Only the 640 public VALIDATION rows are scored.
- Francesco's 12 candidates, 36 completed folds, saved means, selected candidate/tie break, CV CSV/JSON/journals, reports, source declarations and one refit plus one reuse.
- Both submission manifests through the existing strict `evaluation_submission.load_submission`, without editing their shared `model_id=random_forest` identities.
- Shared metrics through `baseline.validation_metrics`, hard-decision disagreements and paired whole-condition, target-stratified bootstrap intervals through the existing evaluator (2,000 draws, seed 5644).
- If requested: exact expected sklearn pipeline, classes, 15 encoded features, forest parameters and saved-model prediction agreement.

The comparison labels `original_published_rf` and `franco_x86_reproduction` distinguish two artifacts in this audit. They are not new registered methods. The two objective folders in Francesco's package reuse the same fitted forest and predictions.

## Checked-in evidence

[Published audit directory](../results/rf_reproduction_audit_6c7d376/):

| File | Meaning |
| --- | --- |
| `audit_conclusion.json` | Scope, actual acceptance status, metrics, limitations and outstanding handoff items |
| `comparison.csv` | Same-validation metric comparison; accuracy is additional to the shared metrics |
| `disagreements.csv` | The ten differing hard decisions, approved inputs, authoritative outcomes and both predictions |
| `source_cv_review.json` | Canonical-fold, grid, selection, source and journal consistency checks |
| `input_integrity.json` | Verified input hashes, producer artifact index and frozen repository data hashes |
| `paired_uncertainty.json` | Recomputable paired intervals and resampling protocol |
| `replay_record.json` | Optional replay outputs, model/source/profile hashes, isolation checks and CSV-agreement statistics |
| `replay/*.diagnostics.json` | Explicitly normalized replay warnings/logs with hashes of the original diagnostic bytes |
| `evidence_manifest.json` | Hashes of every published result file except the manifest itself |

There are no copied model binaries, replacement datasets, report drafts or private final-test artifacts in this delivery. Immutable download links and model hashes remain in the protocol. Machine-specific scratch/profile paths are generated at runtime, not hard-coded or published; diagnostics are explicitly marked as normalized.

## Interpretation and limits

These results concern the **same development-validation set**. They are not fresh grasp trials or independent generalization evidence. A paired interval containing zero establishes neither superiority nor equivalence. The audit does not establish a platform-only cause of differences, an independently reproduced Linux training run, or identical complete original/Windows source environments. Saved-model inference agreement does not prove the complete historical training process.

The producer's structured journals are present, but complete original stdout/stderr was not supplied; it should be provided or explicitly declared unavailable. `n_jobs=1` is a recorded estimator/search setting, not evidence that the entire producer process used one native thread. Native pool capacities are not measured utilization. Do not retune on this validation set to force agreement with the original model.

The separate physical-proxy implementation, rule-versus-original-RF comparison and disagreement interpretation are outside this audit. The frozen final evaluation remains untouched.

## Focused checks

```sh
uv run --locked python -m unittest \
  tests.test_audit_rf_reproduction tests.test_rf_audit_cv tests.test_rf_audit_replay
```

Tests exercise corrupted evidence, fold identity errors, selection consistency, cache/output preservation and replay safety boundaries. They perform no training, network downloads or unpickling. The pinned audit command above is the real-data integration check.
