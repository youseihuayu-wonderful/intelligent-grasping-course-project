# Intelligent Grasping — Course Project

A lightweight, reproducible machine-learning foundation for predicting whether a simulated Panda grasp will succeed. This repository supplies a frozen CSV, shared evaluation rules and executed Logistic and LASSO-selector-plus-Logistic reference routes, including a nested sparse-feature exploration. Training remains CSV-only; the recorded demonstration below links to the separate live simulation runtime. Assistant-produced reference work is disclosed, not presented as independently authored student submissions.

## Simulation demo

![Experiment 2: five-object drawer storage](media/experiment-02-five-object-storage.webp)

[Full English video (MP4)](media/experiment-02-five-object-storage-en.mp4) · [Recording source and hashes](media/manifest.json) · [Run the live simulator](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/blob/simulation-delivery-v1/docs/SIMULATIONS.md)

The animation loops through the complete recorded Experiment 2 mission. It uses a fixed controller, not the classifier baseline. Playback is 2×, not physical acceleration. GitHub displays a recording, not live MuJoCo.

## Start here

- **[Data quick start — X, y, groups and fixed CV](docs/DATA_ACCESS.md)** — shared loader, fold-local sklearn preprocessing example, and [separate raw train/validation/historical-test CSVs](results/data_access_v1/). Original data, labels and split assignments are unchanged.
- **[Revised proposal and supplementary study plan — share with the team](docs/proposal/README.md)** — English I–VI proposal and explicit experiment additions; readable Markdown, reviewed PDF, editable Word and LaTeX. Planned work is distinguished from completed evidence.
- **[Executed LASSO selection + Logistic Regression](results/lasso_logistic_v1/summary.md)** — real 12-candidate grouped CV, fitted model, all coefficients and validation predictions; [reproduce and interpret](docs/MODEL_TRAINING_AND_DELIVERY.md#9-executed-lasso-route), [shared comparison](results/lasso_validation_comparison_v1/summary.md). All 11 raw predictors remain represented; this is not a claim of useful raw-feature reduction.
- **[Nested fewer-feature Logistic/LASSO comparison](docs/SPARSE_FEATURE_EXPERIMENT.md#executed-results)** — 11-to-5 raw-input refit and conditional OOF uncertainty; feature-quality preservation is not yet established and the final test remains sealed. [LR-only shared validation results](results/sparse_linear_validation_v2/summary.md).
- **[Download all v1 data as one ZIP](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/raw/refs/heads/main/grasp_dataset_v1.zip)** — complete CSV, fixed splits/CV, source metadata and feature/label documentation; no videos or model artifacts.
- **[Download the raw v1 CSV](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/data/v1/dataset.csv)** · [Browse the data](data/v1/dataset.csv) · [Frozen manifest](data/v1/manifest.json)
- [Dataset, feature units, physical labels, and provenance](docs/DATASET.md)
- **[Data-quality audit: actual findings, raw-evidence traceability and limitations](docs/DATA_QUALITY.md)** — exhaustive recorded-evidence checks with reproducible code; frozen labels and splits unchanged.
- **[Independent test preregistration and collection handoff](docs/INDEPENDENT_TEST_PROTOCOL.md)** — frozen design; the final test remains sealed and unexecuted.
- **[Executed development pilot: results, CSV and complete raw evidence](docs/DEVELOPMENT_PILOT.md)** — all 320 attempts audited at every 2 ms physics tick; development-only data, not final-test or classifier performance.
- **[Reviewed models → locked predictions → label scoring](docs/FINAL_EVALUATION.md)** — [LR + original RF rehearsal](docs/LR_RF_DEVELOPMENT.md) on the public 320-trial pilot; trusted model identities, externally retained prediction lock and common scoring. No training, new physics or sealed-final access.
- **[Unified model evaluation: submission format, verified comparison and uncertainty](docs/UNIFIED_EVALUATION.md)** — one validation-only scorer, strict row/provenance checks, paired group intervals and complete error cases; current real reference is Logistic Regression plus the training-prior baseline.
- **[RF reproduction audit](docs/RF_REPRODUCTION_AUDIT.md)** — pinned source/CV/prediction checks, same-validation disagreements and optional restricted saved-model replay; [audit evidence](results/rf_reproduction_audit_6c7d376/audit_conclusion.json). This is independent development-evidence verification, not a new RF training run or acceptance of the physical-proxy experiment.
- **[Start model work: training, tuning and delivery specification](docs/MODEL_TRAINING_AND_DELIVERY.md)** — B/C/D assignments, predeclared 12-candidate searches per route, fold-local leakage controls and A's acceptance checklist; a plan, not new model results.
- [Team roles, leakage prevention, metrics, and attribution rules](docs/TEAM_PROTOCOL.md)
- **[Both original simulations: Experiment 1 and Experiment 2](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/blob/main/docs/SIMULATIONS.md)** — runnable code, assets and authoritative execution evidence remain upstream; this repository mirrors the recorded Experiment 2 demo above.

### Classifier branches

`main` and [`logistic-lasso`](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/logistic-lasso) provide LR+LASSO work. [`random-forest`](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/random-forest) archives the complete RF snapshot at [`367c033`](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/367c03383fc2edb7ec9222bc7b18c52ee1b8f8cb), including original classification/physical-execution evidence and training dependencies. The separate [development rehearsal](docs/LR_RF_DEVELOPMENT.md) uses the reviewed original RF for inference only; it does not restore RF training tools, replace Franco's experiment or rewrite history.

## Install, validate, and run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
git clone https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project.git
cd intelligent-grasping-course-project
uv sync --locked
uv run --locked python baseline.py --validate-only
uv run --locked python baseline.py --output results/logistic_baseline_v1_local
```

The lockfile specifies Python 3.12 and the baseline's NumPy/scikit-learn/SciPy/joblib dependencies. No MuJoCo, simulator assets, pandas, XGBoost, API key, or cloud service is needed. Validation checks the frozen package without fitting, scoring, or creating an output directory. `--data-dir data/v1` can be supplied explicitly; the default resolves to this repository's `data/v1`.

**Every baseline output directory must be new.** Existing directories are refused, not overwritten. Choose another run name when repeating the command; keep the committed reference run separate from local experiments.

### What the reference baseline does

`baseline.py` uses only the 11 approved pre-grasp predictors. A pipeline learns categorical encoding and numeric scaling inside each training fold, then fits Logistic Regression. It searches `C = [0.1, 1.0, 10.0]` by negative log loss on the frozen three grouped training folds, refits the chosen pipeline on training rows only, and evaluates validation rows. A constant predictor using training success prevalence provides a second reference. The command neither scores nor exports predictions for test rows.

Reference artifacts are linked directly rather than transcribed into a second metric table:

| Artifact | Purpose |
| --- | --- |
| [results/logistic_baseline_v1/report.json](results/logistic_baseline_v1/report.json) | Actual CV selection, validation and constant-prior metrics, data hashes, software versions, protocol, and limitations |
| [results/logistic_baseline_v1/validation_predictions.csv](results/logistic_baseline_v1/validation_predictions.csv) | Row-level validation labels and probabilities |
| [results/logistic_baseline_v1/cv_results.csv](results/logistic_baseline_v1/cv_results.csv) | Candidate search results |
| [results/logistic_baseline_v1/model.joblib](results/logistic_baseline_v1/model.joblib) | Fitted preprocessing and classifier; load only trusted model files |

The shared prediction interface is `row_index,trial_id,group_id,split,success,p_success,predicted_success`. `p_success` means probability of class **1**; predict success when `p_success >= 0.5`, including ties. Required metrics include log loss, Brier score, ROC-AUC for success, balanced accuracy, failure-class-0 recall, and a labelled confusion matrix. See the [full metric contract](docs/TEAM_PROTOCOL.md#shared-evaluation-contract).

## Frozen data and its limits

Version **v1** is an unchanged copy of upstream `results/grasp_classifier_five_objects_20261121/dataset.csv` at commit [`7a2c5642113d0d3b9c5b5d5205feda843b2c043a`](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/tree/7a2c5642113d0d3b9c5b5d5205feda843b2c043a). Its SHA-256 is `d218aca702d21fcd0bfe55d60b8022939e732a33c5cb81e42cf07f319716064a`.

There are **3,840 rows, 240 condition groups, and five target families**: bowl, bottle, spoon, glass, and pen, with 768 rows each. Preserve the upstream row order, group identities, train/validation/test assignments, and CV folds. Labels describe individual **grasp-and-hold**, not completed drawer storage.

The root-level `grasp_dataset_v1.zip` is a convenient single-file export; `data/v1/` remains the authoritative frozen package. To regenerate and verify a separate copy, run `uv run --locked python package_data.py --output grasp_dataset_v1_local.zip` with a new output filename.

**The existing test partition has already been published and inspected. It is a historical reference, not an untouched final test.** Do not use it for tuning. This foundation reports training CV and validation only. A genuinely fresh final performance claim would require newly held-out conditions later; collecting them is not part of the current steps 1–3.

## How the simulations relate

The [upstream simulation guide](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/blob/main/docs/SIMULATIONS.md) separates:

1. **Experiment 1:** the first independent five-object grasp-and-hold baseline, with its own source and execution evidence.
2. **Experiment 2:** the recorded continuous five-object drawer-storage archive, [`experiment-02-five-object-storage`](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/tree/experiment-02-five-object-storage), at commit `7a2c5642113d0d3b9c5b5d5205feda843b2c043a`.

Experiment 2 is fixed-controller engineering evidence, not a new classifier-training batch, not execution driven by this baseline, and not evidence of 100% overall classifier success. Older two-object CSVs and their results are separate historical datasets, not Experiment 1 labels or additional v1 rows. Sharing MuJoCo, Panda, and object assets does not establish predictive generalization across different clutter, poses, or controllers. Recordings illustrate execution; labels come from physical evidence, never animation.

## Team workflow

1. Everyone validates the same frozen v1 package and reproduces the reference baseline before changing a method.
2. Agree on one feature list, fold manifest, prediction schema, metrics, and tuning budget. Fit all preprocessing and any feature selection on the current training fold only.
3. Proposed ownership: **A** data/shared evaluation; **B** Logistic Regression and fold-local LASSO selection; **C** Random Forest; **D** XGBoost. Executed Logistic and LASSO routes on this branch are disclosed references; RF evidence is archived separately as described above, and XGBoost has not been trained in this checkout. Members must follow the course's actual source-reuse and AI-assistance rules.
4. Work in branches and review changes with run commands, dependency versions, data hashes, and actual validation artifacts. Never silently change shared data, splits, labels, or metrics.
5. Cite reused upstream code/results and disclose AI assistance and collaboration as required by the course. Existing implementations and outputs are references, not final student submissions.

Read [TEAM_PROTOCOL.md](docs/TEAM_PROTOCOL.md) before comparing models. In particular, the upstream squared-loss **LASSO selector followed by Logistic Regression** is not L1-penalized Logistic Regression, and LASSO regression outputs are not class probabilities.
