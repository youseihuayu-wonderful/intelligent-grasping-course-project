# XGBoost: training and validation

Ben, the goal is to get an XGBoost result we can reproduce and compare fairly with the other classifiers. You only need the CSV data, not MuJoCo.

## What to do

- Set up a pinned XGBoost environment compatible with our shared core dependencies; leave the root lock unchanged.
- Start with the agreed baseline (`learning_rate=0.03`, `max_depth=3`, `min_child_weight=1`) and compare the [existing 12 configurations](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/protocols/model_training_v1.json). The baseline is included, not an extra search candidate.
- Choose settings by mean grouped TRAIN-CV log loss. Refit the baseline and selected settings on TRAIN, reusing the fit if they match, then evaluate both on the same 640 validation rows.

## What to share

- A short baseline-versus-selected table: log loss, Brier score, ROC-AUC, balanced accuracy, failure recall and confusion matrices. Keep CV and validation scores clearly separate.
- Setup instructions and the command you ran, plus the fitted pipelines, validation predictions, submission manifests, all candidate/fold records, logs and a report identifying source, environment, data and plan versions. Use a new results folder.
- A brief explanation of what tuning changed and whether it helped. There is no required score or requirement to beat another model; no improvement is useful evidence too.

## A few shared rules

- Keep frozen `data/v1`, its 11 approved inputs and three grouped TRAIN folds. Fit `DictVectorizer(sparse=False)` inside each training fold; no scaling is needed.
- Keep the plan's fixed settings: 300 trees, histogram training, CPU, seed 5644 and one search/estimator job. No extra candidates, seed selection, early stopping, reweighting, resampling or fitted calibration.
- Have the source, environment and plan reviewed before fitting. Use CV alone for selection; exact ties go to the lowest candidate index. Do not tune on validation, use either test set, append the pilot or overwrite frozen data and earlier results.
- Use the shared prediction schema and scorer, retaining original row identities and unrounded probabilities; predict success at `p_success >= 0.5`. Preserve and report numerical failures rather than suppressing them.

The remaining [training/delivery](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/MODEL_TRAINING_AND_DELIVERY.md), [evaluation](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/UNIFIED_EVALUATION.md) and [team/attribution rules](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/TEAM_PROTOCOL.md) still apply.

