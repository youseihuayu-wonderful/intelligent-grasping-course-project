# L1 Logistic Regression: main effects versus all 45 numeric pairwise interactions

## Status and ownership

This Draft PR establishes an assignment and experiment specification only. No new implementation, fitting, feature selection, or results are claimed. The assigned teammate will maintain this branch and supply actual evidence; the project lead reviews before merging.

## Goal

Test whether a systematic expansion of all numeric pairwise interactions improves grasp-success prediction with L1-regularized Logistic Regression.

This project-lead-approved scope replaces this PR's earlier small, hypothesis-driven interaction set. It remains a new paired experiment, not the existing squared-loss LASSO selector followed by L2 Logistic Regression. The older planned 45-interaction LASSO-selector experiment is a different learner pipeline; preserve its protocol and historical results. Record this revised experiment version before fitting.

## Tasks

- Run a baseline using the original 11 approved pre-grasp features and L1 Logistic Regression.
- Add all 45 unique pairwise products of the 10 numeric features, using the fixed expansion below. Do not handpick a smaller set or retain only products that look promising on validation data. Exhaustive second-order coverage is the experimental rationale, not a claim that every product represents a physical law.
- Run the same L1 model family with the original features plus all 45 interactions. Keep the original main effects available in both routes. Do not compare this model only against the old L2 reference and attribute every difference to interactions.
- Use the same frozen grouped TRAIN folds, encoding/scaling procedure, solver settings, seed, and regularization grid in both routes. Fit each pipeline only on the current fold's training portion.
- Construct numeric products from unscaled approved inputs, then fit fold-local encoding and standardization. Do not create products from labels, diagnostics, IDs, seeds, or unavailable measurements.
- Independently select each route's best `C` by mean held-out-fold log loss; using the same search does not require the selected `C` to be identical.
- Refit each selected pipeline on TRAIN only, then produce predictions on the same 640 validation examples. Report retained main effects and interactions for each fold and the final refit.

## Fixed feature expansion

The numeric inputs, in the frozen manifest's order, are:

```text
scale, mass_kg, sliding_friction, x_m, y_m, yaw_rad,
opening_m, closing_force_n, close_trigger_m, descent_speed_m_s
```

Generate exactly one product for every unordered pair of distinct numeric inputs: `x_i * x_j` with `i < j`. There are `10 * 9 / 2 = 45` products. A deterministic enumeration is:

```python
from itertools import combinations
from baseline import FEATURES

numeric_names = [name for name in FEATURES if name != "target"]
interaction_pairs = list(combinations(numeric_names, 2))
```

Save the complete pair/name list with the experiment records before training. Keep each original numeric feature once, and retain the original categorical `target` with fold-local one-hot encoding. Do not add squares, higher-order products, categorical/one-hot interactions, or an extra constant feature.

If using `PolynomialFeatures`, apply `degree=2, interaction_only=True, include_bias=False` to numeric inputs only; its output already includes the numeric main effects, so do not duplicate them. Construct products from unscaled numeric inputs and fit standardization inside each training fold.

With the current five-family encoding, the baseline has 15 encoded main-effect columns and the expanded model has 60 columns. Report the actual fitted column names/counts per fold. Main effects remain candidates; L1 may still shrink their coefficients to zero, and no hierarchy constraint is imposed.

## Shared data and regularization budget

Use frozen `data/v1`: 2,560 training rows/160 condition groups, 640 validation rows/40 groups, and the original three TRAIN folds in `cv_manifest.json`. Preserve all row and group identities. Use seed 5644, CPU, and one search job.

Each route uses the same 12 `C` values already declared for the Logistic grid:

```text
0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0
```

This is two routes, each with at most 36 fold fits and one selected TRAIN refit. Use a fixed solver that supports L1; the old L2 route's `lbfgs` settings cannot simply be copied. Freeze and record the solver, convergence settings, interaction list, coefficient-reporting tolerance, route IDs, and exact dependency versions in the reviewed plan. Break exact mean-log-loss ties by the lowest candidate index.

`C` is inverse regularization strength: smaller values mean stronger shrinkage. Report the CV-selected settings, not a claim of a globally optimal model.

All-zero L1 feature coefficients are a valid intercept-only outcome, not a reason to replace a candidate or force features into the model. Do not incorrectly apply the old LASSO-selector zero-column failure rule to this different estimator.

## Ready for review when

- [ ] The revised scope, complete 45-pair list/generation rule, full search, preprocessing, and fixed estimator settings were recorded before running.
- [ ] A teammate can reproduce both routes with the documented setup and actually executed command.
- [ ] A results table shows the main-effects-only L1 baseline, the main-effects-plus-45-interactions L1 model, and interaction-minus-baseline differences on the same validation examples.
- [ ] Report log loss as primary, plus Brier score, ROC-AUC, balanced accuracy, failure recall, and labelled confusion matrices. Reuse the shared evaluator and paired whole-group uncertainty rather than treating rows as independent conditions.
- [ ] The PR lists retained interactions, coefficient values, and retention by fold and final refit. Distinguish encoded term counts from required raw-input counts: an interaction still requires both of its source inputs.
- [ ] Actual source/environment identities, all candidate/fold records, both fitted pipelines, 640-row predictions, submission manifests, reports, and raw logs are supplied in new run directories.
- [ ] Both trusted pipelines reproduce their own reported probabilities under the reviewed environment.
- [ ] The discussion states whether interactions helped and identifies limitations. No improvement is a valid result; zero coefficients do not prove physical irrelevance, and fold retention is not causal evidence.
- [ ] Reuse, individual contributions, and AI assistance are disclosed according to course rules.

Prediction columns, in order:

```text
row_index,trial_id,group_id,split,success,p_success,predicted_success
```

Use original global CSV row indices and finite class-1 probabilities. Predict success for `p_success >= 0.5`, including ties. Store unrounded values.

## Boundaries

Do not alter the frozen dataset/folds or overwrite existing LR/LASSO results. Do not use old L2 predictions as the new L1 baseline. Do not select interactions using fixed-validation outcomes or add candidates until an improvement appears. No class reweighting, resampling, fitted probability calibration, historical-test tuning, pilot append, or private-final access is part of this task.

Any change after inspecting validation results is separately versioned development work, not the originally specified comparison. This task does not run the robot or demonstrate faster grasping.

## Shared references

- [Frozen dataset and approved inputs](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/DATASET.md)
- [Existing method naming and delivery rules](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/MODEL_TRAINING_AND_DELIVERY.md)
- [Shared evaluation contract](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/UNIFIED_EVALUATION.md)
- [Existing sparse-feature evidence and limits](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/SPARSE_FEATURE_EXPERIMENT.md)
- [Team protocol and attribution](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/TEAM_PROTOCOL.md)
