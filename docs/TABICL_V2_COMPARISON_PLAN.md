# TabICLv2 comparison plan

**Status: Steps 1–5 are complete; Step 6 has an audited seven-route comparison, but the full team comparison remains incomplete.** See the [comparison findings, uncertainty, diagnostics and costs](../results/tabicl_v2_comparison_v1/analysis.md) and [Step 6 audit](../records/tabicl_v2_step6_v1.json). The two L1 routes in PR #5 and XGBoost handoffs in PR #3 are blocked by missing/invalid model exports and execution evidence; their producer summaries are not accepted comparison scores. The primary tuned route remains CV-selected candidate 9 (`n_estimators=32`, `softmax_temperature=0.9`); the fixed diagnostic remains candidate 1. Steps [3](../records/tabicl_v2_step3_v1.json), [4](../records/tabicl_v2_step4_v1.json), and [5](../records/tabicl_v2_step5_v1.json) retain the smoke, CV, refit and replay evidence. Use the [setup, download and evaluation instructions](../environments/tabicl_v2/README.md) and unchanged [machine-readable protocol](../protocols/tabicl_v2_comparison_v1.json). These are development results, not an overall team winner, final-test improvement or grasping-performance claim.

Compare a pretrained tabular foundation model with the existing classifiers on the same **single-object grasp-and-hold success-probability prediction** task. This is not a new controller, a VLA, a simulation-data expansion, or evidence of better executed grasping.

The extension starts from course `main` at `c79050c471806051a676095b01103573e79154c8`. It adds an independent experiment; it does not replace teammates' work or amend the frozen v1 protocols. The versioned TabICL protocol and isolated environment must be reviewed before fitting. Setup artifacts are not evidence of completed model development.

## 1. Research question and evidence boundaries

**Question:** With the same project training rows and allowed inputs, does TabICLv2 improve probability quality over Logistic Regression, LASSO/L1 routes, Random Forest, the physical proxy and XGBoost? What additional adaptation, prediction and memory costs does it incur?

The bottleneck is a small, grouped dataset with coupled physical conditions and command settings. We need reliable probabilities, not merely high accuracy or another model name. Correlated trials, repeatedly inspected validation results and heterogeneous historical tuning budgets constrain the comparison.

| Evidence class | Established fact or proposed use | What would establish usefulness here? |
| --- | --- | --- |
| Reported evidence | The [TabICLv2 paper abstract](https://arxiv.org/abs/2602.11139) reports synthetic-data pretraining and classification/regression results on TabArena and TALENT. | These are not grasping experiments and supply no project-specific improvement estimate. |
| Reported evidence | The [official implementation](https://github.com/soda-inria/tabicl/tree/5cbfd7911897f727e858bafab0ebc4eca513a97c) exposes a sklearn-style classifier, probability prediction and optional context caching. Its default ICL route does not fine-tune pretrained weights. | Audit and exercise the pinned implementation with our input and delivery contracts. |
| Conditional transfer | Our numerical/categorical table can supply labelled training context to the pretrained model. Its learned prior may capture useful nonlinear relationships. | Same-fold development comparison and, after model freeze, the shared independent test. Better calibration or accuracy is not assumed. |
| Project evidence | Both registered TabICL routes have real predictions, producer offline replay and a shared development comparison with the available reference methods. | Complete the missing L1/XGBoost handoffs and joint model-freeze review; development results do not establish final-test or control performance. |

“Same project data” does **not** mean “same total learning resources”: TabICL brings external synthetic pretraining and its upstream compute. Describe it as a **pretrained foundation-model comparison**, not a from-scratch or equal-total-compute experiment. No fine-tuning, new feature engineering, SHAP study, control optimization or additional classifier family is included in this first extension.

## 2. Immutable task and data contract

Follow [DATA_ACCESS.md](DATA_ACCESS.md), [MODEL_TRAINING_AND_DELIVERY.md](MODEL_TRAINING_AND_DELIVERY.md) and the existing [training protocol](../protocols/model_training_v1.json).

| Data | Size | Permitted use |
| --- | --- | --- |
| TRAIN | 2,560 rows / 160 condition groups | Context, fold-local preprocessing and configuration selection using the three frozen grouped folds |
| VALIDATION | 640 rows / 40 groups | Development comparison after selection and full-TRAIN refit; never context, preprocessing fit or calibration fit |
| Historical test | 640 rows / 40 groups | No fitting, tuning or current scoring; already public, not an independent final test |
| Development pilot | 320 trials | Remains separate; do not append to TRAIN or regenerate folds |
| Independent final test | Planned 3,840 trials / 240 groups | Only after coordinated model freeze; no access or collection in this extension's development stage |

The source dataset SHA-256 remains `d218aca702d21fcd0bfe55d60b8022939e732a33c5cb81e42cf07f319716064a`. Record all loader-validated dataset, split and CV hashes in actual run reports, not only this one hash.

Use the ordered raw allowlist:

```text
target, scale, mass_kg, sliding_friction, x_m, y_m, yaw_rad,
opening_m, closing_force_n, close_trigger_m, descent_speed_m_s
```

`target` is object family, **not** the response. The response is `success`, with positive class 1. Exclude trial/group IDs, split, seeds, execution time, outcomes, diagnostics and trajectories from X. Preserve original row identities separately.

Load through `data_access.load_development_data()`. Its `cv` indices are TRAIN-local; do not reuse global manifest indices as array positions or create a new random split. The loader structurally validates the already-public frozen package; that is not permission to use historical-test outcomes for development.

## 3. Model identity, environment and feasibility gate

### Pinned proposal

- Upstream source: `soda-inria/tabicl` revision `5cbfd7911897f727e858bafab0ebc4eca513a97c`; its [version declaration](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/__about__.py) is `2.2.1`.
- Classification checkpoint: `tabicl-classifier-v2-20260212.ckpt`, from [jingang/TabICL](https://huggingface.co/jingang/TabICL).
- Expected checkpoint SHA-256 from the [pinned Hub LFS metadata](https://huggingface.co/api/models/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19?recursive=false&expand=false): `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`; published size: 110,368,038 bytes. Setup verifies local bytes against this identity before use; a matching hash is not a model-performance result.
- The classifier code license and model-card license are BSD-3-Clause. Preserve applicable notices; the repository's separately licensed forecasting code is outside this experiment.

Use the **method-specific locked environment** in `environments/tabicl_v2`, with the pinned upstream source, Python 3.12, PyTorch 2.9.1, and the existing NumPy/SciPy/sklearn/joblib core and shared transitive versions. Do not modify the course root `pyproject.toml` or `uv.lock` to accommodate TabICL. Locked dependencies and successful imports do not prove predictive correctness; completed real-checkpoint smoke and CV evidence are recorded separately. A conflict requires an explicit protocol/environment revision, not a silent shared-core upgrade.

Download only the selected official checkpoint, verify its bytes against the expected hash and record the resolved Hub revision. Then use an explicit local `model_path` and `allow_auto_download=False`. No cloud prediction API, automatic checkpoint upgrade or network dependency during replay.

### Hardware policy

The main comparison follows the existing CPU, one-job convention: `device="cpu"`, `n_jobs=1`, one search worker, seed 5644 and recorded BLAS/OpenMP/PyTorch thread settings. Pin `use_amp=False`, `use_fa3=False`, `kv_cache=False`, `offload_mode="cpu"` and ensemble `batch_size=8`. Do not leave device selection on auto, especially on Apple Silicon where upstream may choose MPS.

First run a small, predetermined **TRAIN-only** compatibility/resource smoke after implementation is complete. It is not a performance result or model-selection set. Record peak memory and a scaled timing before launching a full search. If the route is infeasible on the declared CPU budget, preserve the failed/aborted run and review a GPU-specific protocol **before** continuing. Do not silently subsample context, change device, reduce candidates, enable disk spill or substitute another model. A GPU run belongs in a separately labelled resource setting; never compare its wall time with historical CPU timings as an algorithmic speedup.

Step 1 covers isolated dependencies and checkpoint verification; Step 2 implements the pipeline and bounded runner. Step 3 passed the registered TRAIN-only smoke; Step 4 repeated that gate and completed all 36 CV jobs. Step 5 completed both full-TRAIN refits and full-validation offline self-replays within the unchanged 600-second / 8-GiB worker limits. This establishes feasibility for these executions, not robot-control latency or a guarantee on other machines. Sampling is not a hard OS memory limit; see the runner instructions for OS peak checks, cleanup, and offline boundaries.

## 4. Two routes, two distinct questions

| Route / proposed model ID | Question | Frozen configuration or search | Grouped CV / final adaptation |
| --- | --- | --- | --- |
| Fixed ICL / `tabicl_v2_fixed` | Does a fixed pretrained configuration work well without task-specific hyperparameter search? | `n_estimators=8`, `softmax_temperature=0.9` | Evaluate the same configuration on all three folds, then fit context/preprocessing on all TRAIN |
| Tuned ICL / `tabicl_v2_tuned` | What happens under the team's nominal 12-candidate search budget? | `n_estimators=[8,16,32]` crossed with `softmax_temperature=[0.7,0.9,1.1,1.3]` | 12 candidates × 3 folds; one selected full-TRAIN adaptation |

The **tuned route is the primary TabICL route for the 12-candidate development comparison**. The fixed route is a prespecified diagnostic, not an alternative winner selected after looking at validation. Both results must be reported if both routes complete.

Common model settings additionally fix `norm_methods=["none","power"]`, `feat_shuffle_method="latin"`, `class_shuffle_method="shift"`, `outlier_threshold=4.0`, `average_logits=True`, `support_many_classes=True` and `inference_config=None`. Record the complete resolved estimator parameters in the run report.

The 12-setting grid is **our preregistered comparison budget**, not an upstream recommendation or a claim of optimality beyond these settings. Step 4 evaluated the complete grid without modifying it. Temperature is an internal prediction hyperparameter selected using TRAIN-CV only; it is not a separately fitted validation calibrator. No fitted calibrator, threshold search, class reweighting, extra seed search, early stopping or adaptive replacement of candidates is permitted.

Sort parameter names lexicographically, retain the listed value order, and let the rightmost parameter vary fastest. Select the smallest unweighted mean of the three held-out-fold log losses; exact ties go to the smallest zero-based candidate index. Preserve every candidate/fold score and status. Numerical failures, nonfinite probabilities or unexpected errors fail the run; do not rank candidates from partial folds or hide failures.

The fixed configuration is already one of the 12 candidates. Reuse its exact fold records when source/checkpoint/environment/settings match; do not repeat the same computation. At most 36 unique fold adaptations and two full-TRAIN adaptations are needed. If tuning selects the fixed configuration, reuse the final artifact/predictions and report that the two experiment roles selected the same model; do not manufacture two independent comparison rows.

An “adaptation” here means fitting preprocessing and providing labelled context, **not updating transformer weights by gradient descent**. Much of uncached ICL computation occurs during `predict_proba`, so timing `fit()` alone would be misleading.

## 5. Fold-local integration and leakage controls

Use the existing `make_preprocessor(scale=False)` inside a complete pipeline, followed by `TabICLClassifier`. This provides fold-local dense `DictVectorizer` encoding, preserves the current raw-feature convention and avoids adding pandas or a second categorical-encoding policy. Do not add an external `StandardScaler`: the pinned model already performs internal preprocessing. Audit that internal fitted statistics use context/training rows only.

The complete-TRAIN encoding is expected to match the existing 15-column representation; record actual encoded feature names/counts per fold rather than forcing a vocabulary learned from validation. The model still declares the **11 raw input features**, not 15 independently observed variables. This evaluates the one-hot-input route; it is not a native-categorical-versus-one-hot ablation.

For each frozen fold:

1. Construct a fresh pipeline with the pinned checkpoint and configuration.
2. Fit the encoder and TabICL preprocessing/context with only that fold's fit rows and labels.
3. Predict the held-out fold using X only. No held-out labels or held-out preprocessing fits may reach the model.
4. Locate the probability column using `classes_ == 1`; do not assume column 1 without checking the fitted class mapping.
5. Score with the shared log-loss convention and preserve the original held-out identities and fold record.

After configuration selection, create fresh full-TRAIN pipeline state. Never refit on TRAIN + validation. Only then emit all 640 validation probabilities. Classify success at `p_success >= 0.5`, including exact ties, and retain unrounded finite probabilities.

No fitted encoder, context, ensemble generator or KV state may cross fold boundaries. The immutable pretrained checkpoint may be shared read-only. Avoid unnecessary checkpoint reloads/copies where the implementation permits safe immutable sharing; correctness of fold state takes precedence.

Use fixed query batching and record it separately from the estimator's `batch_size`, which counts **ensemble members**, not query rows. Before accepting the adapter, check whether singleton, reordered and batched queries preserve the same per-row predictions within a declared numerical tolerance. A difference must be explained and versioned, not hidden by joining rows differently. Inspect any query-dependent normalization before claiming an inductive, training-only fitted preprocessing route.

## 6. Comparator roster and fair reporting

| Comparator | Role and acceptance condition |
| --- | --- |
| TRAIN-prior constant | Always include the shared evaluator's training-label-only probability baseline. |
| Existing full-feature L2 Logistic | Fixed primary reference: the real [logistic submission](../submissions/logistic_baseline_v1.json), whose model ID is `logistic`. Its historical three-candidate search remains explicitly disclosed. |
| LASSO selector + L2 Logistic | Use its real [submission](../submissions/lasso_logistic_v1.json); distinguish this method from L1 Logistic Regression. |
| Matt's L1 raw and L1 interaction models | Include both accepted full-TRAIN pipelines from [PR #5](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/5), with exact revisions and real prediction packages frozen before comparison. The interaction route is a separate feature-engineered method. |
| Random Forest | Use audited, full-TRAIN, same-validation predictions and record its actual source, training budget and environment. Do not substitute a development fold or relabel archived outputs as a new search. |
| Physical proxy | Use the real [rule-proxy submission](../submissions/rule_proxy_v1.json), labelled as a prior-engineered method rather than a plain raw-feature classifier. |
| Ben's XGBoost | Accept the complete pipeline and evidence from [PR #3](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/3); freeze exact revision/environment before inclusion. |
| TabICLv2 | Report fixed and tuned experiment roles, external pretraining, ensemble counts, context size and hardware. |

Submission availability is not equivalent to acceptance of its entire training history. An unaccepted or missing route is explicitly incomplete, never a fabricated score or a silently omitted member of a supposedly complete team comparison. Do not merge teammate PRs as part of implementing this extension.

Twelve configurations match a **candidate count**, not compute, external data exposure, effective capacity or tuning coverage. The historical LR reference is not a budget-matched 12-candidate run. If the team later accepts a fresh 12-candidate LR route, present it as an additional named comparator; do not silently replace the predeclared reference after seeing results. All non-reference pairwise contrasts are secondary/descriptive.

## 7. Shared scoring, interpretation and cost measurement

Reuse [UNIFIED_EVALUATION.md](UNIFIED_EVALUATION.md), `evaluation_submission.py` and `evaluate_models.py`. Do not introduce a second metric implementation or weaken the generic submission validator for TabICL.

- Primary: **log loss**, lower is better.
- Secondary: Brier score, ROC-AUC, balanced accuracy, failure-class-0 recall and labelled confusion matrix.
- Diagnostics: per-family support/metrics, the existing ten fixed reliability bins and all errors, including failures predicted successful. AUC is not calibration, and feature/error associations are not physical causal explanations.
- Uncertainty: existing **2,000** paired, family-stratified whole-condition-group bootstrap draws, seed **5644**; use identical draws for models and candidate-minus-`logistic` contrasts. Undefined metrics remain null with reasons.
- Interpretation: validation results and intervals are descriptive development evidence, not multiplicity-adjusted significance, proof of equivalence or an untouched generalization claim. A negative TabICL-minus-reference log-loss difference favours TabICL, but does not by itself establish a final-test improvement.

Measure resource cost on the same specified machine and thread settings for any direct runtime comparison. Separate:

1. Checkpoint acquisition and model-loading time from downstream computation.
2. Total CV wall time, preprocessing/context-fit time and first prediction time.
3. Warm batch prediction and singleton latency on a predetermined TRAIN-only timing fixture; retain the full validation prediction time from the actual scoring run.
4. Peak process RSS, accelerator memory if applicable, serialized artifact size and retained context size.

Use a short fixed repeat count and report the measured spread; synchronize accelerator work if a separately declared GPU experiment is used. Do not infer robot control-loop feasibility from offline classifier timing. Cached inference is outside the primary uncached route; any later cache comparison must report cache-build time and memory as well as warm-query latency, with its own probability-equivalence check.

The comparison table should expose model/route, external pretraining, actual candidate budget, raw/encoded inputs, CV log loss, validation metrics, paired difference/interval, hardware, adaptation/prediction time and peak memory. Leave unexecuted results absent and mark route status; do not fill a results table with example numbers.

## 8. Implementation work packages and acceptance gates

Steps 1–3 supply the protocol/environment, `models/tabicl_v2/`, focused tests, and accepted registered TRAIN-only smoke evidence. Both original smoke attempts are retained, with the first explicitly not accepted because of query ordering. Step 4 adds all 36 CV records and a hash-bound handoff. Step 5 delivers two full-TRAIN bundles, validation predictions, producer offline self-replay and strict submissions. Step 6 compares six accepted submissions plus the TRAIN-prior constant using the unchanged scorer and 2,000 shared group draws. The archived log-loss-selected RF is imported byte-for-byte, not retrained; a separate hash-restricted replay reproduces all 640 probabilities exactly. Tuned TabICL's log-loss difference from Logistic is −0.094040, with descriptive 95% bounds [−0.136688, −0.053821]. Its secondary difference from RF is −0.023545, with bounds [−0.058187, +0.014569]; this does not establish an advantage or equivalence. The fixed route does not replace the primary tuned route. **Full-roster Step 6 acceptance and Step 7 remain pending** until the L1/XGBoost deliveries pass review. No new fitting, search, final-test access or teammate-branch merge occurred. Follow existing module/report conventions rather than building a general-purpose foundation-model framework.

| Order | Deliverable | Acceptance |
| --- | --- | --- |
| 1 | `protocols/tabicl_v2_comparison_v1.json`; method-specific locked environment | Reviewed pins, feature/fold contracts, all 12 settings and ordering, fixed-route role, device/resource policy, reference and failure rules; root locks and frozen protocols unchanged |
| 2 | `models/tabicl_v2/` adapter and training entry | Existing data helper and scorer reused; clean fold state; class-1 probabilities; all candidate/fold records; explicit local checkpoint |
| 3 | Focused adapter/runner boundary tests and registered TRAIN-only smoke | Leakage/state boundaries, class mapping, finite probabilities and threshold ties, query identity/batching, deterministic selection/ties, failed-run handling and the fixed real-checkpoint resource gate |
| 4 | Declared TRAIN-only CV | All 12 candidates × 3 folds, complete predictions/records, verified selection and handoff; no validation scoring, unexpected downloads or hidden context reduction |
| 5 | Full-TRAIN adaptations, new result directories and submission manifests | Real artifacts, source/helper/environment/plan/checkpoint/data hashes, complete 640-row CSVs, trusted offline replay and strict packaging |
| 6 | Unified development comparison | All intended accepted routes supplied together, one metric implementation, paired uncertainty, error/calibration diagnostics and transparent resource/budget columns |
| 7 | Joint model-freeze amendment | TabICL's inclusion and the actual fitted artifact(s) fixed before any independent final collection; no private inputs accessed during development |

The prediction CSV must keep the current exact schema:

```text
row_index,trial_id,group_id,split,success,p_success,predicted_success
```

Reports must satisfy the existing `protocol`, `audit.sha256`, `code_sha256`, `versions` and nonempty `selection` contract. Add actual resolved TabICL settings, all source/helper/lock hashes, checkpoint identity, fold results, attempts/warnings, hardware and timing. An upstream version string or a checkpoint filename alone is insufficient provenance.

### Persistence is a specific integration risk

The pinned upstream [persistence implementation](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_sklearn/base.py) excludes neural weights from ordinary pickle state by default. A plain `joblib.dump(pipeline)` must **not** be assumed to produce a self-contained offline artifact.

Use one hash-bound bundle containing the fitted external encoder, the TabICL state saved through the documented API with `save_model_weights=True`, `save_training_data=True`, `save_kv_cache=False`, and a component manifest. Preserve the exact numerical context/order and input/class mapping. The generic evaluator can hash that bundle without deserializing it; a reviewed method-specific loader performs trusted replay. Do not publish large weights to Git merely to make a path resolve; provide the complete artifact through an appropriate reviewed delivery channel.

Test trusted reload with network disabled, no Hub cache dependency and all validation probabilities compared against saved predictions. Predeclare the absolute/relative tolerance and report maximum discrepancy; do not demand bitwise equality across devices or loosen tolerance after observing a mismatch. Preserve the existing original-reference-only verifier rather than turning it into an arbitrary pickle loader. Prediction IDs, schema and threshold decisions must match exactly.

## 9. Final-test and stopping boundaries

Follow [INDEPENDENT_TEST_PROTOCOL.md](INDEPENDENT_TEST_PROTOCOL.md). Adding TabICL requires an explicit extension to the joint model-freeze roster, not silently changing the sealed final design or postponing teammates' current deliverables indefinitely.

Freeze all included pipelines, checkpoint/context/preprocessing state, source/environment identities, threshold and query policy before collection. Collect the same new planned conditions for all methods; lock predictions before joining labels. No test-guided checkpoint/configuration selection, calibration or refitting is allowed.

The current shared evaluator is **validation-only**. Do not feed final inputs into its v1 loader or relabel final rows as validation. A separately reviewed final-scoring path must be ready for all frozen models before the final run; this plan neither implements it nor claims the final test has run. If final labels have already been opened before a new model freezes, its comparison on those labels is exploratory, not another untouched final test.

A scientifically useful outcome may be **no improvement** or a probability-quality gain that costs too much inference time. Stop at the declared experiments, preserve negative/infeasible results and do not add candidates or checkpoints until the model wins. Any further extension needs a new version and disclosure of previous development inspections.

## Source notes

Upstream evidence was inspected on 2026-12-12: [paper abstract](https://arxiv.org/abs/2602.11139), [pinned README](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/README.md), [classifier API source](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_sklearn/classifier.py), [dependency manifest](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/pyproject.toml), [code license](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/LICENSE), and the linked official model card/LFS metadata. Paper benchmark claims remain attributed to their reported setting; no paper benchmark or robotic control experiment is reproduced here. The linked Step 3 record reports only the registered downstream compatibility/resource smoke.
