# Intelligent Grasping

**Predicting Success and Selecting Approach Speeds of Robotic Arms**  
EECE 5644 · Machine Learning · Fall 2026  
Shihua Yu · Francesco Di Mise · Matthew Mikalsen · Benjamin Heep

Predict the probability that a robotic **grasp-and-hold** will succeed from an object's properties, initial pose and proposed control settings. The labels come from executed MuJoCo / Franka Panda trials; the classifiers train from a frozen CSV, without running a simulator.

## Start here

[Quick start](#install-validate-and-run) · [Data and splits](#frozen-data-and-its-limits) · [Published results](#development-results) · [Proposal and study plan](docs/proposal/README.md) · [Simulation demo](#simulation-demo)

- **[Reviewed models → locked predictions → label scoring](docs/FINAL_EVALUATION.md)** — [LR/RF public-pilot rehearsal](docs/LR_RF_DEVELOPMENT.md) and [all-model freeze acceptance](docs/FULL_MODEL_FREEZE.md). These checks do not use a fresh independent test or demonstrate improved robot execution.
- **[Publication experiment plan](docs/PUBLICATION_EXPERIMENT_PLAN.md)** — six work packages connecting probability quality, configuration decisions, and compute cost; starts with public independent-test prerequisites.

## Install, validate, and run

Prerequisites: **Python 3.12** and [uv](https://docs.astral.sh/uv/getting-started/installation/). The examples use a POSIX shell; Windows users should set the same environment variables in their shell.

```sh
git clone https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project.git
cd intelligent-grasping-course-project
uv sync --locked

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

uv run --locked python baseline.py --validate-only
uv run --locked python data_quickstart.py
uv run --locked python baseline.py --output results/logistic_baseline_local_001
```

### What the reference baseline does

These commands check the frozen package, demonstrate fold-local preprocessing, then train the historical Logistic reference and score the development validation set. They do not score either test dataset. The baseline searches three C values, not the newer twelve-C comparison plan.

No MuJoCo, camera, robot, pandas, XGBoost, API key or cloud service is required for this quick start. **Use a new output directory for every run**; existing outputs are refused rather than overwritten. Installation is locked by [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock).

## What's in this repo

| Path | Contents |
|---|---|
| [data/v1/](data/v1/) | Authoritative frozen CSV, split assignments, grouped CV folds and provenance |
| [grasp_dataset_v1.zip](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/raw/refs/heads/main/grasp_dataset_v1.zip) | Downloadable data package; no videos or fitted models |
| [data_access.py](data_access.py), [data_quickstart.py](data_quickstart.py) | Shared X / y / groups loader and sklearn preprocessing example |
| [baseline.py](baseline.py), [train_lasso.py](train_lasso.py) | Executed Logistic and LASSO-selector-plus-Logistic reference routes |
| [models/rule_proxy/](models/rule_proxy/) | Physics-inspired probability baseline and disagreement analysis |
| [evaluation_submission.py](evaluation_submission.py), [evaluate_models.py](evaluate_models.py) | Hash-bound submissions, common validation scoring and group uncertainty |
| [protocols/](protocols/) | Search settings, feature contract and independent-test design |
| [results/](results/), [records/](records/) | Published predictions, metrics, CV records, audits and run evidence |
| [docs/](docs/) | Data definitions, methods, team rules and experiment interpretation |
| [media/](media/) | Recorded five-object storage demonstration and recording provenance |

The [companion simulation repository](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms) holds the simulator, assets and original execution evidence. This course repository separates data-driven model work from that runtime.

## Frozen data and its limits

Version **v1** contains **3,840 executed trials / 240 condition groups**, equally divided among bowl, bottle, spoon, glass tumbler and pen. Each group contains eight command configurations and two paired execution-error draws; rows are not independent object conditions.

| Partition | Rows | Groups | Use |
|---|---:|---:|---|
| [TRAIN](results/data_access_v1/train.csv) | 2,560 | 160 | Fit models and select settings using the three fixed internal CV folds |
| [Validation](results/data_access_v1/validation.csv) | 640 | 40 | Common development comparison after TRAIN-only selection and refitting |
| [Historical test](results/data_access_v1/historical_test.csv) | 640 | 40 | Already public and inspected; not for current tuning/scoring or a fresh final claim |

The separate CSVs are convenient views, not new splits. [Download the raw master CSV](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/data/v1/dataset.csv) or the [complete ZIP](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/raw/refs/heads/main/grasp_dataset_v1.zip). Preserve the original row order, IDs, labels and [CV manifest](data/v1/cv_manifest.json).

### Inputs and labels

| Group | Approved inputs |
|---|---|
| Object | `target` (family), `scale`, `mass_kg`, `sliding_friction` |
| Settled initial state | `x_m`, `y_m`, `yaw_rad` |
| Proposed commands | `descent_speed_m_s`, `opening_m`, `closing_force_n`, `close_trigger_m` |

There are **11 raw inputs: ten numeric fields and one categorical family**. Encoding the five families gives fifteen main-effect columns. `target` is the object family; **`success` is the binary label**, not an input. Tracking columns, seeds, execution time and post-grasp diagnostics must not enter a classifier.

A positive label requires controller success, bilateral contact, no table support, at least 0.10 m lift and relative-position drift within 0.01 m, continuously for two simulated seconds. It describes grasp-and-hold, not completed drawer storage. Speed and force fields are commands, not measured constant TCP speed or contact force.

Use [the shared loader](docs/DATA_ACCESS.md), rather than passing every CSV column to sklearn. [DATASET.md](docs/DATASET.md) documents units, physical ranges and label details; [the data-quality audit](docs/DATA_QUALITY.md) records evidence checks and their limitations.

### Provenance and new evaluation data

The frozen CSV is copied unchanged from upstream `results/grasp_classifier_five_objects_20261121/dataset.csv` at [commit 7a2c564](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/tree/7a2c5642113d0d3b9c5b5d5205feda843b2c043a). Its SHA-256 is `d218aca702d21fcd0bfe55d60b8022939e732a33c5cb81e42cf07f319716064a`; [manifest.json](data/v1/manifest.json) binds the package.

- **Development pilot:** [320 executed attempts and audited traces](docs/DEVELOPMENT_PILOT.md), kept separate from v1. These are collection-pipeline evidence, not final-test results.
- **Independent final test:** [3,840 planned new trials / 240 groups](docs/INDEPENDENT_TEST_PROTOCOL.md), still unexecuted. Freeze accepted models before collection, lock predictions before joining labels, and never tune on final outcomes.

To regenerate a separate data ZIP without replacing the committed package:

```sh
uv run --locked python package_data.py --output grasp_dataset_v1_local_001.zip
```

## Models and cross-validation

| Route | Method | Published implementation / status |
|---|---|---|
| Full-feature Logistic | Encoded, standardized inputs → L2 Logistic | [Historical three-C reference](results/logistic_baseline_v1/report.json) |
| LASSO + Logistic | Fold-local squared-loss LASSO screening → L2 Logistic | [Executed twelve-combination search](results/lasso_logistic_v1/summary.md) |
| Compact-feature exploration | Nested full / sparse / speed-only / object-only comparisons | [Separate exploratory protocol and results](docs/SPARSE_FEATURE_EXPERIMENT.md#executed-results) |
| Random Forest | Original candidate-8 forest as the designated reference | [Accepted proxy/RF comparison](docs/RULE_VS_RF_RESULTS.md); training archive linked below |
| Physical proxy | Log friction–force–mass ratio → scaled L2 Logistic | [Accepted implementation and results](models/rule_proxy/) |
| L1 Logistic interactions | Main effects versus main effects + 45 numeric pairwise products | [Matt's merged PR #5](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/5); [reviewed integration](docs/FULL_MODEL_FREEZE.md) |
| XGBoost | Boosted-tree baseline and parameter search | [Ben's merged PR #3](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/3); [reviewed integration](docs/FULL_MODEL_FREEZE.md) |
| TabICLv2 | Pretrained tabular transformer; TRAIN-only in-context learning with fixed neural weights | [Shihua's merged PR #8](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/8); [separate environment](environments/tabicl_v2/README.md) |

**Common procedure:** use the same TRAIN rows and three grouped folds; fit encoding, scaling and feature selection only within the fitting fold; minimize mean held-out-fold log loss; then refit on all TRAIN rows and evaluate the same 640 validation rows. Do not regenerate random row-wise splits or refit on TRAIN + validation.

The [machine-readable plan](protocols/model_training_v1.json) and [training/delivery specification](docs/MODEL_TRAINING_AND_DELIVERY.md) define candidate ordering, seeds, thread settings and required evidence. Historical and later searches have different budgets; twelve candidates do not imply equal compute.

**LASSO screening is not L1 Logistic Regression.** The original LASSO route retains fourteen encoded columns while all eleven raw inputs remain represented. A later five-input refit is exploratory and has not established preserved predictive quality; see the [LR-only sparse comparison](results/sparse_linear_validation_v2/summary.md).

### Classifier branches

[`logistic-lasso`](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/logistic-lasso) preserves linear-model work. [`random-forest`](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/random-forest) archives the complete RF snapshot at [367c033](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/367c03383fc2edb7ec9222bc7b18c52ee1b8f8cb), including its original comparison, baseline and physical-execution dependencies. The accepted proxy/RF comparison is also available on `main`; this does not mean the archived forest was newly retrained here. The [development rehearsal](docs/LR_RF_DEVELOPMENT.md) uses that reviewed RF for inference only.

## Run additional experiments

After the quick-start setup, use fresh output names:

```sh
# Original LASSO-selector-plus-Logistic route
uv run --locked python train_lasso.py --output results/lasso_logistic_local_001

# Physics-inspired probability baseline; requires clean, committed tracked sources
uv run --locked python -m models.rule_proxy.train --output results/rule_proxy_local_001
```

XGBoost and TabICLv2 are **not** in the root lockfile. Use the [XGBoost handoff environment](requirements-xgboost-handoff.txt) or [TabICLv2 method environment](environments/tabicl_v2/README.md), respectively; the root quick start trains neither extension. [Reviewed handoff records](docs/FULL_MODEL_FREEZE.md) distinguish source-bound maintainer repairs from original producer outputs. Large frozen model artifacts remain separate and must be hash-checked before loading.

To recompute the published Logistic/LASSO comparison from committed predictions, without loading model binaries:

```sh
uv run --locked python evaluate_models.py \
  --submission submissions/logistic_baseline_v1.json \
  --submission submissions/lasso_logistic_v1.json \
  --reference logistic \
  --output results/validation_comparison_local_001
```

For a newly trained model, first create a hash-bound submission with [evaluation_submission.py](evaluation_submission.py); [UNIFIED_EVALUATION.md](docs/UNIFIED_EVALUATION.md) gives the commands and schema checks.

## Outputs

| Artifact | What to inspect |
|---|---|
| `report.json` | Selected settings, validation metrics, source/data hashes and software versions |
| `model.joblib` | Fitted preprocessing, any selection and classifier; load only trusted serialized files |
| `validation_predictions.csv` | Authoritative trial identities, labels, unrounded probabilities and decisions |
| `cv_results.csv` / `cv_results.json` | Candidate settings and per-fold selection evidence |
| `feature_selection.csv` | LASSO coefficient names and retained-column records, where applicable |
| Evaluator output | Common comparison, calibration bins, family metrics, paired group uncertainty and error cases |

For example, the [Logistic reference directory](results/logistic_baseline_v1/) and [LASSO directory](results/lasso_logistic_v1/) contain their actual files. Keep source, environment and console logs with every new run; output formats and minimum handoff requirements are in the [delivery specification](docs/MODEL_TRAINING_AND_DELIVERY.md#5-required-delivery-and-run-record).

The prediction CSV columns are exactly:

```text
row_index,trial_id,group_id,split,success,p_success,predicted_success
```

Use global row IDs, class-1 probability and `p_success >= 0.5`, including ties. Primary metric: **log loss**. Secondary metrics: Brier score, ROC-AUC, balanced accuracy, failure-class-0 recall and labelled confusion matrices. Uncertainty resamples whole condition groups, not independent rows.

## Development results

Rounded overview of **the same 640 development-validation trials / 40 groups**:

| Model / reference | Log loss ↓ | ROC-AUC ↑ | Authoritative evidence |
|---|---:|---:|---|
| TRAIN-only constant prior | 0.6698 | 0.5000 | [Common comparison](results/rule_vs_rf_v1/comparison.csv) |
| Full L2 Logistic, historical | 0.4940 | 0.8382 | [Run report](results/logistic_baseline_v1/report.json) |
| LASSO selector + L2 Logistic | 0.4942 | 0.8380 | [Run report](results/lasso_logistic_v1/report.json) |
| Original Random Forest | 0.4235 | 0.8923 | [Accepted comparison](results/rule_vs_rf_v1/comparison.csv) |
| Physical proxy + L2 Logistic | 0.5571 | 0.7863 | [Run report](results/rule_proxy_v1/report.json) |
| L1 Logistic main effects | 0.4926 | 0.8403 | [Reviewed common comparison](results/full_model_freeze_acceptance_v1/validation/comparison.csv) |
| L1 Logistic interactions | 0.4283 | 0.8788 | [Reviewed common comparison](results/full_model_freeze_acceptance_v1/validation/comparison.csv) |
| XGBoost baseline | 0.3889 | 0.9009 | [Reviewed common comparison](results/full_model_freeze_acceptance_v1/validation/comparison.csv) |
| XGBoost selected | 0.3870 | 0.9022 | [Reviewed common comparison](results/full_model_freeze_acceptance_v1/validation/comparison.csv) |
| TabICLv2 fixed | 0.3996 | 0.8945 | [Reviewed common comparison](results/full_model_freeze_acceptance_v1/validation/comparison.csv) |
| TabICLv2 CV-selected | 0.4000 | 0.8948 | [Reviewed common comparison](results/full_model_freeze_acceptance_v1/validation/comparison.csv) |

XGBoost has the lowest observed validation log loss; CV-selected TabICLv2 has the highest observed accuracy. The original LASSO route does not remove a raw predictor or demonstrate an improvement over full Logistic. Different search budgets, pretraining resources and repeated validation inspection prevent treating this table as an equal-budget final ranking.

These are **classifier scores, not newly executed robot success rates or speedups**. Final independent-test and matched configuration-policy execution results are not yet available. Integration and replay acceptance do not replace those scientific evaluations.

For deeper analysis: [proxy/RF findings and disagreements](docs/RULE_VS_RF_RESULTS.md), [RF reproduction audit](docs/RF_REPRODUCTION_AUDIT.md), [audit conclusion](results/rf_reproduction_audit_6c7d376/audit_conclusion.json), and [feature-subset exploration](docs/SPARSE_FEATURE_EXPERIMENT.md).

## Simulation demo

![Experiment 2: five-object drawer storage](media/experiment-02-five-object-storage.webp)

[Full English MP4](media/experiment-02-five-object-storage-en.mp4) · [Recording source and hashes](media/manifest.json) · [Live simulator instructions](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/blob/simulation-delivery-v1/docs/SIMULATIONS.md)

This is a recording of fixed-controller five-object drawer storage. Playback is **2×**, not measured physical acceleration; GitHub is not running live MuJoCo. It illustrates the environment, not classifier-selected execution.

### How the simulations relate

The [upstream guide](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/blob/main/docs/SIMULATIONS.md) separates Experiment 1's independent five-object grasp-and-hold baseline from Experiment 2's continuous storage archive. Experiment 2 is preserved at [experiment-02-five-object-storage](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms/tree/experiment-02-five-object-storage).

The storage demo is not an additional classifier-training batch. Older two-object datasets are separate historical experiments, not extra v1 rows. Shared assets do not establish generalization to clutter, new controllers or different tasks.

## Team workflow

| Member | Responsibility | Published contribution |
|---|---|---|
| Shihua Yu | Simulation/data foundation, quality checks, shared evaluation, TabICLv2 comparison, integration and final-test coordination | [TabICLv2 / merged PR #8](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/8); [all-model acceptance](docs/FULL_MODEL_FREEZE.md); fresh independent evaluation remains separate |
| Francesco Di Mise | Physical proxy, RF comparison, reproduction records and disagreement analysis | [Merged PR #4](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/4) |
| Matthew Mikalsen | L1 Logistic main-effect / interaction comparison and coefficient analysis | [Merged PR #5](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/5); reviewed repair provenance preserved |
| Benjamin Heep | XGBoost baseline, tuning and validation | [Merged PR #3](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/3); reviewed repair provenance preserved |

1. Validate the shared package and use the same inputs, group assignments, CV folds and metric definitions.
2. Develop methods in separate branches. Preserve actual source, attempts, dependency versions, predictions and logs; review against the [handoff checklist](docs/MODEL_TRAINING_AND_DELIVERY.md#7-as-acceptance-gate-and-final-test-boundary).
3. Agree on the final model roster and freeze complete artifacts, preprocessing, selected settings and thresholds before final collection. Do not substitute L1 Logistic for the distinct LASSO-selector-plus-L2 route.
4. Lock final predictions before joining labels. Changes made after seeing final outcomes are exploratory follow-up, not another untouched final evaluation.
5. Each member contributes and reviews their method/results interpretation for the report and presentation. The [proposal and supplementary plan](docs/proposal/README.md) distinguish commitments from executed evidence.

## Known limitations and sources

- The study uses simulator-known properties, five rigid geometry families and one controller. It does not test visual recognition, unseen geometry families, glass fracture, deformable objects or real-robot transfer.
- Related commands and paired disturbances share condition groups. Recorded-evidence consistency is not a guarantee of simulator physics accuracy or deployment success.
- Probability quality, classification accuracy and executed task performance are different questions. A compact feature refit is not automatically a stable subset or a measured inference-cost saving.
- The old public test and repeatedly inspected validation data cannot replace the registered fresh final evaluation. [Independent-test protocol](docs/INDEPENDENT_TEST_PROTOCOL.md).
- Source and data provenance remain in [DATASET.md](docs/DATASET.md), [TEAM_PROTOCOL.md](docs/TEAM_PROTOCOL.md) and the [companion simulator](https://github.com/youseihuayu-wonderful/Intelligent-Grasping-Predicting-Success-and-Selecting-Approach-Speeds-of-Robotic-Arms). Reference implementations and some maintenance are assistant-produced, not independently authored student submissions; follow the course's actual reuse, collaboration and AI-disclosure rules.
