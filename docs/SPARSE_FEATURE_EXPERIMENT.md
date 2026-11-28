# Sparse-feature quality comparison: Logistic Regression and LASSO

## Research question and scope

Can a smaller measured-input representation retain approximately the probability-prediction quality of full-feature Logistic Regression?

The versioned [v2 exploration plan](../protocols/sparse_rf_exploration_v2.json) is separate from the unchanged [original training plan](../protocols/model_training_v1.json). It follows inspection of the first LASSO run, so it is **exploratory**, not a pristine confirmatory preregistration. No simulator physics, label, dataset, historical partition, pilot or sealed final input is changed. Assistant implementation/execution must be disclosed under the instructor's actual course rules.

`main` and `logistic-lasso` contain the Logistic Regression and LASSO work. The [archived `random-forest` branch](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/random-forest), preserved at commit [`367c033`](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/367c03383fc2edb7ec9222bc7b18c52ee1b8f8cb), retains RF classification and physical-execution evidence together with its original reproducible comparison and baseline dependencies. It is a complete historical snapshot, not a newly retrained forest-only experiment; branch separation does not rewrite history or change historical results.

The frozen plan keeps its historical mixed filename `sparse_rf_exploration_v2.json` byte-for-byte because model provenance binds its original bytes/hash. The current sparse runner consumes only `linear_routes`; no RF result is delivered on `main`.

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

## Evidence and reproducibility

Implementations must preserve all candidate/fold statuses, numerical failures, selected raw/encoded names, fold identities, source/plan/data/lock hashes, environment/thread information and measured timings. New serializable transformers belong in imported modules. Artifact self-replay uses only a model just produced and trusted by this run; it is not a general untrusted-pickle loader or independent training audit.

Actual run commands and outputs are recorded in repository logs and model reports. No model-driven grasp execution or final-test collection is part of this exploration. See the [independent final-test gate](INDEPENDENT_TEST_PROTOCOL.md#6-team-handoff-and-freeze-order) before any future collection.

## Executed results

The real nested comparison completed from source commit `68dd5cb237ee6642b6031bbe04ee28f7d59a43f7`. The original v1 data, historical reference and sealed final inputs were not changed. It performed all 576 candidate fold fits, 12 outer refits and four final TRAIN refits, with no zero-feature ineligibilities. Its measured core run time was approximately 3.10 seconds on this recorded environment; this is classifier computation, not simulation time or a portable runtime guarantee.

### What happened to sparsity?

The final all-TRAIN selected pipeline uses **five raw inputs**: `target`, `mass_kg`, `sliding_friction`, `closing_force_n` and `close_trigger_m`, with alpha 0.05 and C 0.1. Every fitted route also reproduced its probabilities when given only its claimed retained raw inputs, with maximum difference zero. This checks actual input independence, not just a count of small coefficients.

The outer sparse fits selected alpha 0.02 and retained **8, 9 and 7** raw inputs; they do not establish a stable universal five-feature subset. The pooled nested TRAIN-OOF log loss was 0.514674 for full inputs and 0.521710 for the sparse selection procedure. The difference was +0.007036, with descriptive paired 95% bounds [-0.000517, +0.014997]. The upper bound exceeds 0.01, so the registered descriptive preservation flag is **false**. This is not proof that compression is impossible; it means this evidence is insufficient to establish preservation under the chosen budget.

The fixed five-input final model's validation point loss is close to the full model, but its validation difference interval also crosses the budget: +0.004833, bounds [-0.018489, +0.031306]. Do not replace the nested conclusion with the more favourable validation point estimate, keep tuning until it passes, or call a non-significant difference equivalence. The probability-loss budget does not imply equal failure recall.

### Same-row development validation

All entries below use the same 640 validation trials.

| Model | Raw inputs in final fit | Accuracy | Balanced accuracy | ROC-AUC | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Logistic | 11 | 74.84% | 70.94% | 0.838226 | 0.494009 |
| Sparse LASSO + Logistic | 5 | 73.28% | 69.28% | 0.838029 | 0.498842 |
| Object-property-only Logistic | 4 | 69.84% | 64.68% | 0.810560 | 0.537944 |
| Speed-only Logistic | 1 | 62.03% | 50.00% | 0.490671 | 0.669831 |
| TRAIN-prior constant | 0 | 62.03% | 50.00% | 0.500000 | 0.669812 |

The speed-only linear route is close to the constant reference in this domain; that does not prove speed is physically irrelevant or incapable of interacting with other inputs. The object-only route loses predictive quality relative to the full route. These are development comparisons of the specified learners, not causal feature tests or results on new geometry.

## Actual artifacts and reproduction

- [Nested summary](../results/sparse_feature_comparison_v2/summary.md), [full record](../results/sparse_feature_comparison_v2/report.json), [OOF uncertainty and saved group draws](../results/sparse_feature_comparison_v2/oof_uncertainty.json).
- [Sparse feature-count/loss candidate table](../results/sparse_feature_comparison_v2/final_train_cv/lasso_sparse_v2_feature_count_tradeoff.csv), [final selected features](../results/sparse_feature_comparison_v2/models/lasso_sparse_v2/feature_selection.json).
- [LR-only shared validation summary](../results/sparse_linear_validation_v2/summary.md), [complete metrics/provenance](../results/sparse_linear_validation_v2/report.json), [grouped uncertainty](../results/sparse_linear_validation_v2/uncertainty.json), and [all model errors](../results/sparse_linear_validation_v2/errors). This scoring uses the four retained linear/sparse submissions and the automatic TRAIN-prior constant; it does not relabel the archived mixed comparison.
- Retained execution evidence: [12 sparse tests](../records/sparse_comparison_tests.log) and [real nested run](../records/sparse_comparison_run.log). The [original v1 LASSO comparison](../results/lasso_validation_comparison_v1/summary.md) remains available.

To rerun training, choose new paths; existing outputs are refused:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --locked python run_sparse_comparison.py \
  --output results/sparse_feature_comparison_local
```

To rescore the **committed real predictions**, without retraining:

```sh
uv run --locked python evaluate_models.py \
  --submission submissions/logistic_full_v2.json \
  --submission submissions/lasso_sparse_v2.json \
  --submission submissions/logistic_speed_only_v2.json \
  --submission submissions/logistic_object_only_v2.json \
  --reference logistic_full_v2 \
  --output results/sparse_linear_validation_v2_local
```

For newly rerun training files, create new manifests pointing to those actual files using the [shared submission tool](UNIFIED_EVALUATION.md), rather than reusing committed manifests for different bytes. All producer artifact replays had probability difference zero; they are not independent training audits. No private-final collection, unseen-geometry claim, XGBoost training, explicit interaction study, data-size learning curve or model-driven grasp-speed gain has been executed by this delivery.
