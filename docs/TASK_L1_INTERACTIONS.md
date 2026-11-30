# L1 Logistic Regression: original features versus physical interactions

## Status and ownership

This Draft PR establishes an assignment and experiment specification only. No new implementation, fitting, feature selection, or results are claimed. The assigned teammate will maintain this branch and supply actual evidence; the project lead reviews before merging.

## Goal

Test whether feature interactions improve grasp-success prediction with L1-regularized Logistic Regression.

This is a new paired experiment. It is not the existing squared-loss LASSO selector followed by L2 Logistic Regression, and it does not silently replace the older planned 45-interaction experiment. Preserve those protocols and results. Commit and review the task-specific experiment plan before fitting.

## Tasks

- Run a baseline using the original 11 approved pre-grasp features and L1 Logistic Regression.
- Choose a small set of numeric interactions with a physical rationale, such as descent speed times friction. List every product and explain the hypothesis before inspecting new validation results. A physically plausible interaction is a hypothesis, not a known law or guaranteed improvement.
- Run the same L1 model family with the original features plus the frozen interactions. Do not compare this model only against the old L2 reference and attribute every difference to interactions.
- Use the same frozen grouped TRAIN folds, encoding/scaling procedure, solver settings, seed, and regularization grid in both routes. Fit each pipeline only on the current fold's training portion.
- Construct numeric products from unscaled approved inputs, then fit fold-local encoding and standardization. Do not create products from labels, diagnostics, IDs, seeds, or unavailable measurements.
- Independently select each route's best `C` by mean held-out-fold log loss; using the same search does not require the selected `C` to be identical.
- Refit each selected pipeline on TRAIN only, then produce predictions on the same 640 validation examples. Report retained main effects and interactions for each fold and the final refit.

## Shared data and regularization budget

Use frozen `data/v1`: 2,560 training rows/160 condition groups, 640 validation rows/40 groups, and the original three TRAIN folds in `cv_manifest.json`. Preserve all row and group identities. Use seed 5644, CPU, and one search job.

Each route uses the same 12 `C` values already declared for the Logistic grid:

```text
0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0
```

This is two routes, each with at most 36 fold fits and one selected TRAIN refit. Use a fixed solver that supports L1; the old L2 route's `lbfgs` settings cannot simply be copied. Freeze and record the solver, convergence settings, interaction list, coefficient-reporting tolerance, route IDs, and exact dependency versions in the reviewed plan. Break exact mean-log-loss ties by the lowest candidate index.

All-zero L1 feature coefficients are a valid intercept-only outcome, not a reason to replace a candidate or force features into the model. Do not incorrectly apply the old LASSO-selector zero-column failure rule to this different estimator.

## Ready for review when

- [ ] The interaction list, rationale, full search, preprocessing, and fixed estimator settings were recorded before running.
- [ ] A teammate can reproduce both routes with the documented setup and actually executed command.
- [ ] A results table shows the baseline, interaction model, and interaction-minus-baseline difference on the same validation examples.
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
