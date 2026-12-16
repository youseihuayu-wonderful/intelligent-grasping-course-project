# L1 Logistic: original features vs. 45 interactions

**Original study owner:** @mmika004. The original brief below is retained for context.

## Current corrected handoff

Use `MM_interactions_compare.py --output <fresh-directory>`. This maintained
entrypoint refits the two already-audited selections on TRAIN (baseline `C=0.1`,
interactions `C=0.3`); it does not rerun CV or reselect from rounded archives.
`MM_lift.NumericInteractions` keeps the numeric lift inside the serialized
interaction pipeline. Both `baseline_pipeline.joblib` and
`interactions_pipeline.joblib` accept approved-feature dictionaries and contain
their fitted encoding and scaling; the interaction artifact is not a second
baseline artifact.

The per-route validation CSVs retain exactly
`row_index,trial_id,group_id,split,success,p_success,predicted_success`, with original
identities, unrounded probabilities and threshold `p_success >= 0.5`. Coefficients
and new reports retain full precision. Archived six-decimal CV values cannot
establish coefficient retention below their rounding precision.

Set up a separate CPython 3.12.12 method environment from the repository root:

```sh
uv venv --python 3.12.12 .venv-l1-handoff
uv pip sync --python .venv-l1-handoff/bin/python MM_requirements.txt
```

Do not modify root `uv.lock` or merge these pins with
`requirements-xgboost-handoff.txt`; their reviewed `narwhals` versions differ.
The corrected entrypoint does not plot and needs no Matplotlib. Historical
plotting scripts require Matplotlib 3.11.2 in a separate plotting environment.

Only for an explicitly authorized new selected-model refit, choosing unused
output/log names:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
set -C
.venv-l1-handoff/bin/python -u MM_interactions_compare.py --output results/l1_handoff_new > l1_handoff_new.log 2>&1
```

This is training, not an integration check. Data paths are repository-relative;
the fresh output must remain inside the repository and outside protected inputs,
provenance and existing result trees. Keep console logs outside that fresh output.

`results/l1_logistic_feature_interactions/` remains original PR5 producer evidence,
including its rounded predictions and mis-saved historical interaction pipeline.
The immutable source/CV archive is now at
`provenance/handoff_repair_v1/matt/provenance/matt_pr5_e8cc93f/`.
Existing repaired records under `provenance/handoff_repair_v1/matt/` also stay
unchanged. Never regenerate these trees to make historical evidence appear fixed.
Optional single-fold diagnostic source now computes AUC from probabilities and
failure recall for label 0, and its plot uses coefficient columns rather than
trailing metrics; existing diagnostic CSVs/plots remain historical.


## Task

Test whether interactions improve grasp-success prediction. Compare:

- **Baseline:** L1-regularized Logistic Regression using the original 11 approved inputs.
- **Interaction model:** the same model plus all 45 unordered pairwise products of the 10 numeric inputs (`baseline.FEATURES`, excluding `target`).

Keep the original main effects and one-hot `target`. Form products before scaling; exclude squares, higher-order terms, categorical products and duplicate columns. This is L1 Logistic, not the earlier LASSO-selector-plus-L2 pipeline.

## Expected outcome

- A baseline/interaction/difference table: log loss as primary, plus Brier score, ROC-AUC, balanced accuracy, failure recall, confusion matrices and paired whole-group uncertainty.
- Retained terms and coefficients across the folds and final refit, including which raw inputs they require.
- Reproducible setup/command, source/environment/data identities, both saved pipelines, 640-row validation predictions, submission manifests, CV records and logs.

The conclusion should explain whether interactions helped and whether retained terms were stable. No improvement is a valid result; zero coefficients do not establish physical irrelevance.

## Rules

- Before fitting, record the 45-pair list, a fixed L1-compatible solver, convergence settings, coefficient-reporting tolerance and environment in a reviewed plan.
- Use frozen `data/v1` and its three grouped TRAIN folds. Fit encoding and scaling inside each training fold only.
- **Model settings:** Set `C` on `LogisticRegression` for each candidate. Keep the same L1-compatible solver, convergence settings and `random_state=5644` across routes (e.g. `solver="saga", l1_ratio=1.0`).
- **C search:** Reuse only the [12-value Logistic C grid](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/protocols/model_training_v1.json), not its L2 fixed settings. Search outside the classifier using the same frozen folds; choose each route's C independently by mean CV log loss, breaking exact ties by lowest candidate index.
- **Execution:** Run on CPU with one search job (`GridSearchCV(n_jobs=1)` or a sequential loop). `LogisticRegression.n_jobs` has no effect in sklearn 1.9.1.
- Refit each selected model once on TRAIN, then score the same 640 validation rows. Keep original identities and the shared prediction schema; predict success at `p_success >= 0.5`.
- Do not tune on validation, use either test set or append the pilot. Preserve frozen data and earlier results. All-zero L1 coefficients are a valid intercept-only model; do not force feature retention.

Other shared requirements remain unchanged: [training and delivery](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/MODEL_TRAINING_AND_DELIVERY.md), [evaluation](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/UNIFIED_EVALUATION.md), and [team/attribution rules](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/TEAM_PROTOCOL.md).

