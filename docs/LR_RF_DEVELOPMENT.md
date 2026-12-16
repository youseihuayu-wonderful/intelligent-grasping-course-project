# LR + original RF — public development rehearsal

This connects two real saved pipelines to the existing reviewed-model → label-free input → prediction lock → label join → common scoring chain. It does **not** train a new model, run MuJoCo, evaluate the sealed final test or replace a teammate's experiment.

## Exact models and review

| ID | Saved pipeline | Role |
| --- | --- | --- |
| `logistic_reference` | Existing three-C LR reference; selected C=0.1; DictVectorizer → StandardScaler → LogisticRegression | Historical reference, not the newer twelve-C primary route |
| `random_forest` | Original candidate 8; 300 trees, depth=None, max_features=sqrt, min_samples_leaf=1; DictVectorizer → RandomForestClassifier | Original RF, **not** Franco's candidate-4 reproduction |

[Development-only review registry](../protocols/final_evaluation/lr_rf_development_review.json) · [Separately retained approval fingerprint](../protocols/final_evaluation/lr_rf_development_review.sha256) · [Immutable asset URLs, sizes and hashes](../protocols/final_evaluation/lr_rf_development_assets.json) · [Source-review basis and limitations](../protocols/final_evaluation/lr_rf_source_review.json).

The original RF's complete nine-file source/environment inventory and two training protocols match the recorded source revision `68dd5cb237ee6642b6031bbe04ee28f7d59a43f7`; the artifacts remain pinned at `367c03383fc2edb7ec9222bc7b18c52ee1b8f8cb`. In particular, its original `evaluation_submission.py` is checked directly rather than substituted with the later Windows reproduction helper. The LR source is resolved by matching its reported `code_sha256` at `22e31eed35a1640b03a0c0008633a81ef874165a`; its report did not independently record a source revision or lock hashes.

These are specifically known, previously replayed artifacts. Review establishes a narrow basis for development-only trusted inference, not arbitrary pickle safety or proof of historical training execution. No caller-supplied registry or final-purpose flag is accepted by this rehearsal wrapper.

## Run

Use the existing locked Python 3.12 environment on a system supporting the existing POSIX no-follow directory-descriptor loader (tested on macOS). Asset materialization also requires those operations; there is no unrestricted Windows fallback. CSV training/shared data tools retain their existing platform support.

From this checkout:

```sh
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --locked python run_lr_rf_development.py \
  --model-cache ../lr-rf-model-cache \
  --output results/lr_rf_development_local \
  --commitment records/lr_rf_development_local_commitment.json
```

Choose a **new output and commitment filename** every time. The external cache must be dedicated and outside all checkouts, and its parent directory must already exist. Correct cached bytes are reused; corrupt or unrelated cache files are rejected unchanged. First use downloads only the pinned assets from immutable public URLs; downloaded producer Python is never executed. Once complete, append `--offline` to forbid network use.

Preparation verifies file integrity but does not authorize inference. The committed custodian review/pin and the wrapper's two-known-artifact restriction are separate gates. Do not create an approval hash from an arbitrary unreviewed registry.

## What the run does

1. Reuses `prepare_development` to export the entire byte-pinned **public 320-row / 20-condition pilot**, with inputs and labels separated. No subset or renamed final batch is accepted.
2. Calls the existing `predict` stage with both reviewed pipelines, the same label-free inputs, and `logistic_reference` as the declared comparison reference. Inputs passed to estimators contain only the 11 approved features. Neither model receives labels, IDs or diagnostics.
3. Retains the exact prediction-lock/review/label hashes in the explicit commitment file **outside** the prediction/result and model directories, before invoking score.
4. Calls the existing `score` stage, which authenticates all locked predictions before reading/joining labels by complete identity. No model or sample may silently drop out. The TRAIN-only constant prior is included automatically.
5. Saves metrics, calibration, all classification errors and 2,000 paired family-stratified whole-condition bootstrap draws, plus the source/asset identities and actual stage sequence.

The pilot labels were already public. The external record demonstrates **local custody order**, not a publicly timestamped commitment before label availability or a new blind experiment.

## Evidence

[Executed run directory](../results/lr_rf_development_v1/) · [Comparison CSV](../results/lr_rf_development_v1/comparison.csv) · [Scored summary](../results/lr_rf_development_v1/scored/summary.md) · [External commitment](../records/lr_rf_development_v1_commitment.json).

- `run_record.json`: actual stages, model/row counts, scores, approved review and entry-source identities; no absolute cache path.
- `export/`: public-pilot inputs and separate labels, with batch provenance.
- `predictions/`: immutable input/review snapshots, both model prediction CSVs and their lock.
- `scored/`: common report, calibration, all errors, descriptive paired uncertainty and saved resampling draws.
- `evidence_manifest.json`: hashes of every result file except itself, plus the external commitment identity.

The two models are compared on the same public pilot, **not** the 640 validation rows used by the RF reproduction audit. Different source search budgets (LR three C values versus RF twelve candidates) mean this is not an equal-budget superiority study. Classification performance here is not a new physical grasp-success rate, improved grasp speed, or independent-final result.

Four-primary-model final freeze, teammate delivery/acceptance and real final collection remain separate gates. The existing [full evaluation contract](FINAL_EVALUATION.md) remains authoritative; no final guard is weakened by this development-only entry point.
