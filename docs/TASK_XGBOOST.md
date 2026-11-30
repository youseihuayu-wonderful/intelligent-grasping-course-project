# XGBoost: reproducible training and validation

## Status and ownership

This Draft PR establishes an assignment and experiment specification only. It does not contain a new training implementation, fitted model, executed experiment, or performance claim. The assigned teammate will add the implementation and real evidence on this branch; the project lead reviews before merging.

## Goal

Produce a reproducible XGBoost result that can be included in the shared grasp-success classifier comparison.

## Tasks

- Use the frozen `data/v1` dataset: 2,560 training examples in 160 condition groups and 640 validation examples in 40 groups. Preserve the existing row identities, split assignments, and three grouped TRAIN folds in `data/v1/cv_manifest.json`.
- Pin an exact XGBoost version and provide a reproducible method-specific environment compatible with the shared core. The current root lock does not include XGBoost; do not silently replace it or use an undocumented installation.
- Train a baseline configuration, then evaluate the declared 12-candidate grid. Include the baseline in this budget, not as an extra candidate.
- Fit `DictVectorizer(sparse=False)` on the allowed input dictionaries inside each training fold. Tree models do not require the linear routes' scaler. Use only the 11 approved pre-grasp inputs in manifest order.
- Select settings by the unweighted mean log loss across the three held-out TRAIN folds. Exact ties select the lowest declared candidate index. Refit the complete selected pipeline on TRAIN only, then predict every fixed validation example.
- Record all configurations, fold scores/statuses, actual attempts, failures, selected settings, environment, source/data/plan identities, and measured run time.

## Declared search and baseline

Follow the `xgboost` route in `protocols/model_training_v1.json`:

| Parameter | Values |
| --- | --- |
| `learning_rate` | `0.03`, `0.1` |
| `max_depth` | `3`, `5`, `8` |
| `min_child_weight` | `1`, `5` |

The baseline is the first candidate: learning rate 0.03, depth 3, and minimum child weight 1. Evaluate its validation performance as a reference, but do not use that score to change the search.

Keep the plan's fixed settings, including `objective="binary:logistic"`, `eval_metric="logloss"`, `tree_method="hist"`, CPU, 300 estimators, `random_state=5644`, and one estimator/search job. This first experiment does not add early stopping, class reweighting, dataset resampling, fitted probability calibration, extra candidates, or best-looking-seed selection.

## Ready for review when

- [ ] A teammate can reproduce the run with the documented setup and actually executed command.
- [ ] Source and environment were committed/reviewed before fitting; the report identifies the training-time revision and source/helper/lock/data/CV/plan hashes.
- [ ] All 12 candidates and three fold results per candidate are recorded, including failures and warnings. Numerical or convergence failures are preserved rather than suppressed.
- [ ] A table reports the baseline and selected configuration's fixed-validation results: log loss, Brier score, ROC-AUC, balanced accuracy, failure recall, and labelled confusion matrix. Show the selected CV score separately from validation scores.
- [ ] The real complete fitted pipeline, run report, CV results, raw training log, method note, and validation predictions are included in a new run directory.
- [ ] The submission manifest and all 640 predictions pass the shared packaging/evaluation checks. The model can be replayed in its reviewed trusted environment to reproduce those probabilities.
- [ ] Reused code, individual contributions, and AI assistance are disclosed according to course requirements.

Prediction columns, in order:

```text
row_index,trial_id,group_id,split,success,p_success,predicted_success
```

Use original global CSV row indices. `p_success` is class-1 probability; predict success for `p_success >= 0.5`, including ties. Do not round stored probabilities.

## Boundaries

Do not modify frozen data, groups, folds, protocols, reference results, or another teammate's files. Do not append the 320-trial development pilot, tune on the public historical test, or access/run the sealed independent final plan. This task is CSV-only and does not require MuJoCo or robot operation.

A reproducible finding of no improvement is valid. Better validation performance is development evidence, not proof of better robot execution or final-test generalization.

## Shared references

- [Training and delivery specification](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/MODEL_TRAINING_AND_DELIVERY.md)
- [Frozen dataset and input definitions](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/DATASET.md)
- [Shared evaluation contract](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/UNIFIED_EVALUATION.md)
- [Machine-readable search plan](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/protocols/model_training_v1.json)
- [Team protocol and attribution](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/TEAM_PROTOCOL.md)
