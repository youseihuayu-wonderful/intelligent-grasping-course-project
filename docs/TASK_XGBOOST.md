# XGBoost: training and validation

Ben, the goal is to get an XGBoost result we can reproduce and compare fairly with the other classifiers. You only need the CSV data, not MuJoCo.

## Current corrected handoff

`run_xgboost.py` is the maintained entrypoint. It accepts `--output` for a fresh
directory and resolves `data/v1` relative to the repository. Its fixed 12-candidate
TRAIN-CV search and two separate TRAIN refits save `xgb_baseline.joblib` and
`xgb_selected.joblib`: both complete pipelines accept approved-feature dictionaries
and include their fitted `DictVectorizer`. Even if selection matches the baseline,
the corrected handoff retains separate fitted artifacts.

Predictions use exactly
`row_index,trial_id,group_id,split,success,p_success,predicted_success`, with original
validation identities and unrounded probabilities. Existing directories, immutable
provenance, frozen inputs and prior result subtrees are refused as output locations.
Reports preserve source, environment, CV records, timings and failures.

Use the separate reviewed CPython 3.12.12 method environment; do not modify the
root `uv.lock` or combine its pins with `MM_requirements.txt` (L1 uses a different
`narwhals` version). Setup from the repository root:

```sh
uv venv --python 3.12.12 .venv-xgboost-handoff
uv pip sync --python .venv-xgboost-handoff/bin/python requirements-xgboost-handoff.txt
```

The script checks every reviewed package version and all five thread limits before
fitting. Only for an explicitly authorized new training run, with unused output
and log names:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
set -C
.venv-xgboost-handoff/bin/python -u run_xgboost.py --output results/xgboost_handoff_new > xgboost_handoff_new.log 2>&1
```

This command retrains; it is not an integration check. Preserve
`results/xgboost_validation_comparison/` as the original PR3 result tree. Original
source identity is retained under
`provenance/handoff_repair_v1/ben/provenance/ben_pr3_8471464/`; existing repaired
records under `provenance/handoff_repair_v1/ben/` are immutable too. They describe
historical producer or maintainer runs, not a new run of today's integrated source.

The following is the original study brief; integration does not authorize another
search, new candidates or validation-informed changes.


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

