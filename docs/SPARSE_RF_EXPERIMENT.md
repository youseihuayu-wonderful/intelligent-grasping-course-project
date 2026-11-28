# Sparse-feature quality comparison and full-feature Random Forest

## Research question and scope

Can a smaller measured-input representation retain approximately the probability-prediction quality of full-feature Logistic Regression, and how accurately can a full-feature Random Forest classify the same development trials?

The versioned [v2 exploration plan](../protocols/sparse_rf_exploration_v2.json) is separate from the unchanged [original training plan](../protocols/model_training_v1.json). It follows inspection of the first LASSO run, so it is **exploratory**, not a pristine confirmatory preregistration. No simulator physics, label, dataset, historical partition, pilot or sealed final input is changed. Assistant implementation/execution must be disclosed under the instructor's actual course rules.

## What “fewer features” means

Count original input requirements, not just encoded columns. Ten numeric fields plus one categorical family make 11 raw inputs. Multiple retained `target=...` columns count as one raw `target` requirement. Removing a single redundant category indicator does not eliminate the need to observe object family.

The new absolute mean-log-loss tolerance is **0.01** relative to the contemporaneously tuned full model. It is a transparent exploratory trade-off choice, not an application-derived safety threshold. It is not selected from the new validation rankings. Failure recall, calibration diagnostics and other metrics remain visible; satisfying this loss budget does not guarantee operational acceptability.

## Nested grouped comparison

Four routes use the same raw input interface, with internal projections declared explicitly:

| Route | Internal representation | Candidate search |
| --- | --- | --- |
| `logistic_full_v2` | All 11 raw inputs | Original 12-C Logistic grid |
| `lasso_sparse_v2` | Fold-local squared-loss LASSO then L2 Logistic | C: 0.1, 1, 10 crossed with alpha: 0.01, 0.02, 0.05, 0.1 |
| `logistic_speed_only_v2` | Only descent-speed command | Same 12-C Logistic grid |
| `logistic_object_only_v2` | Family, scale, mass, friction | Same 12-C Logistic grid |

Keep the original three TRAIN folds as outer folds. Inside each outer fitting side, construct three grouped inner folds with seed 5644. Held-out outer groups do not enter preprocessing, subset selection or tuning. Save the exact global row IDs for both nesting levels and require both classes on each fit/score side.

For each stage, first select the full-model candidate by minimum mean inner-fold log loss. A sparse candidate is acceptable only when every inner fold selects nonzero features, the maximum raw-feature count across inner folds is below 11, and its mean loss is within 0.01 of that full-model minimum. Among acceptable candidates minimize maximum raw count, then mean loss, then candidate index. No acceptable sparse candidate means an explicit missing route, not a fallback, relaxed tolerance or convenient-subset score. Actual refit complexity can differ from inner-fold complexity and must be reported.

The four nested routes allow at most 432 candidate fold fits and 12 outer refits. Their out-of-fold predictions retain **TRAIN** identities and must cover all 2,560 rows once for a complete route. These rows are not renamed validation/test to bypass a scorer's partition guard. Accuracy, failure recall, balanced accuracy, Brier, AUC, log loss and labelled confusion matrices are calculated with the same conventions as the shared validation metrics.

Then repeat the same selection procedure on the three original full-TRAIN folds, permitting at most 144 candidate fits and four TRAIN-only refits. Produce predictions on the same 640 development-validation rows without using their scores to select features or parameters.

OOF uncertainty uses 2,000 paired whole-condition bootstrap draws within family. The saved percentile interval concerns the observed cross-fitted predictions, conditional on overlapping fitted models; it does not capture complete retraining uncertainty or establish untouched-final noninferiority. Record whether its upper loss-difference bound is below 0.01 as a descriptive development diagnostic. Confirming performance on new conditions still requires the separate frozen-model/final-test gate.

## Full-feature Random Forest

Use all 11 inputs with fold-local dense categorical encoding and no scaler. Reuse the original 12 RF candidates and fixed 300-tree, CPU, single-job settings. Compute each candidate's three-fold TRAIN-CV log loss and accuracy, using class-1 probabilities and the common `p_success >= 0.5` decision, including exact ties.

Select separately by minimum mean CV log loss and maximum mean CV accuracy; exact ties use candidate index. Fit each distinct winner on TRAIN once. If both rules select the same configuration, share that fit and report it explicitly. Only the CV-selected winners are evaluated on development validation; evaluating every candidate on validation and publishing the highest number would be selection bias.

“Best accuracy” therefore means best by TRAIN-CV accuracy **within this finite declared grid**, not the global maximum possible accuracy or an untouched-test result. Accuracy also needs class supports, majority-class baseline, balanced accuracy and failure recall for context. It is not the robot's physical grasp-success rate.

## Evidence and reproducibility

Implementations must preserve all candidate/fold statuses, numerical failures, selected raw/encoded names, fold identities, source/plan/data/lock hashes, environment/thread information and measured timings. New serializable transformers belong in imported modules. Artifact self-replay uses only a model just produced and trusted by this run; it is not a general untrusted-pickle loader or independent training audit.

Actual run commands and outputs are recorded in repository logs and model reports. No model-driven grasp execution or final-test collection is part of this exploration. See the [independent final-test gate](INDEPENDENT_TEST_PROTOCOL.md#6-team-handoff-and-freeze-order) before any future collection.

## Executed results

Both real commands completed from source commit `68dd5cb237ee6642b6031bbe04ee28f7d59a43f7`. The original v1 data, historical reference and sealed final inputs were not changed. The nested comparison performed all 576 candidate fold fits, 12 outer refits and four final TRAIN refits, with no zero-feature ineligibilities. Its measured core run time was approximately 3.10 seconds on this recorded environment; this is classifier computation, not simulation time or a portable runtime guarantee.

### What happened to sparsity?

The final all-TRAIN selected pipeline uses **five raw inputs**: `target`, `mass_kg`, `sliding_friction`, `closing_force_n` and `close_trigger_m`, with alpha 0.05 and C 0.1. Every fitted route also reproduced its probabilities when given only its claimed retained raw inputs, with maximum difference zero. This checks actual input independence, not just a count of small coefficients.

The outer sparse fits selected alpha 0.02 and retained **8, 9 and 7** raw inputs; they do not establish a stable universal five-feature subset. The pooled nested TRAIN-OOF log loss was 0.514674 for full inputs and 0.521710 for the sparse selection procedure. The difference was +0.007036, with descriptive paired 95% bounds [-0.000517, +0.014997]. The upper bound exceeds 0.01, so the registered descriptive preservation flag is **false**. This is not proof that compression is impossible; it means this evidence is insufficient to establish preservation under the chosen budget.

The fixed five-input final model's validation point loss is close to the full model, but its validation difference interval also crosses the budget: +0.004833, bounds [-0.018489, +0.031306]. Do not replace the nested conclusion with the more favourable validation point estimate, keep tuning until it passes, or call a non-significant difference equivalence. The probability-loss budget does not imply equal failure recall.

### Same-row development validation

All entries below use the same 640 validation trials. RF appears once because both CV objectives chose the same candidate.

| Model | Raw inputs in final fit | Accuracy | Balanced accuracy | ROC-AUC | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Logistic | 11 | 74.84% | 70.94% | 0.838226 | 0.494009 |
| Sparse LASSO + Logistic | 5 | 73.28% | 69.28% | 0.838029 | 0.498842 |
| Object-property-only Logistic | 4 | 69.84% | 64.68% | 0.810560 | 0.537944 |
| Speed-only Logistic | 1 | 62.03% | 50.00% | 0.490671 | 0.669831 |
| Full Random Forest | 11 | 81.09% | 79.17% | 0.892294 | 0.423514 |
| TRAIN-prior constant | 0 | 62.03% | 50.00% | 0.500000 | 0.669812 |

The speed-only linear route is close to the constant reference in this domain; that does not prove speed is physically irrelevant or incapable of interacting with other inputs. The object-only route loses predictive quality relative to the full route. These are development comparisons of the specified learners, not causal feature tests or results on new geometry.

### Random Forest accuracy result

All 12 declared RF candidates completed three grouped TRAIN folds (36 pipeline fits). Both minimum CV log loss and maximum CV accuracy selected candidate 8: **300 trees, unrestricted max depth, `max_features=\"sqrt\"`, `min_samples_leaf=1`**, seed 5644. One shared TRAIN-only refit was performed, not two duplicate fits. The measured RF command took approximately 11.14 seconds in the recorded environment.

Mean TRAIN-CV accuracy was **76.97%**. Development-validation accuracy was **519/640 = 81.09%**, compared with 479/640 for full Logistic. The RF confusion matrix is `[[346,51],[70,173]]`, true rows and predicted columns ordered [failure,success]. Failure recall remains 346/397 = 87.15%. These are prediction results, not changes to physical grasp success.

The RF-minus-full-Logistic validation log-loss contrast was -0.070495, with descriptive paired 95% bounds [-0.118922,-0.022926]. This supports better probability prediction on the current development data, not guaranteed population superiority or untouched-final performance. The 81.09% is not a global maximum: parameters were selected by TRAIN CV, and only the selected winners were scored on validation.

## Actual artifacts and reproduction

- [Nested summary](../results/sparse_feature_comparison_v2/summary.md), [full record](../results/sparse_feature_comparison_v2/report.json), [OOF uncertainty and saved group draws](../results/sparse_feature_comparison_v2/oof_uncertainty.json).
- [Sparse feature-count/loss candidate table](../results/sparse_feature_comparison_v2/final_train_cv/lasso_sparse_v2_feature_count_tradeoff.csv), [final selected features](../results/sparse_feature_comparison_v2/models/lasso_sparse_v2/feature_selection.json).
- [RF report](../results/random_forest_v1/report.json), [all RF CV candidates](../results/random_forest_v1/cv_results.csv), [CV-accuracy-selected fitted model report](../results/random_forest_v1/models/random_forest_accuracy/report.json).
- [Shared validation summary](../results/sparse_rf_validation_v2/summary.md), [complete metrics/provenance](../results/sparse_rf_validation_v2/report.json), [grouped uncertainty](../results/sparse_rf_validation_v2/uncertainty.json), and [all model errors](../results/sparse_rf_validation_v2/errors).
- Evidence: [12 sparse tests](../records/sparse_comparison_tests.log), [13 RF tests](../records/random_forest_tests.log), [real nested run](../records/sparse_comparison_run.log), [real RF run](../records/random_forest_run.log), [six strict submissions](../records/sparse_rf_submission_create.log), and [shared scoring](../records/sparse_rf_unified_evaluation.log).

To rerun training, choose new paths; existing outputs are refused:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --locked python run_sparse_comparison.py \
  --output results/sparse_feature_comparison_local
uv run --locked python train_random_forest.py \
  --output results/random_forest_local
```

To rescore the **committed real predictions**, without retraining:

```sh
uv run --locked python evaluate_models.py \
  --submission submissions/logistic_full_v2.json \
  --submission submissions/lasso_sparse_v2.json \
  --submission submissions/logistic_speed_only_v2.json \
  --submission submissions/logistic_object_only_v2.json \
  --submission submissions/random_forest.json \
  --submission submissions/random_forest_accuracy.json \
  --reference logistic_full_v2 \
  --output results/sparse_rf_validation_local
```

For newly rerun training files, create new manifests pointing to those actual files using the [shared submission tool](UNIFIED_EVALUATION.md), rather than reusing committed manifests for different bytes. All producer artifact replays had probability difference zero; they are not independent training audits. No private-final collection, unseen-geometry claim, XGBoost training, explicit interaction study, data-size learning curve or model-driven grasp-speed gain has been executed by this delivery.
