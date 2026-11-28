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
