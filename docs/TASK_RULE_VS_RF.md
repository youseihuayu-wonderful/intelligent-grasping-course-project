# Simple interpretable rule versus the existing Random Forest

## Status and ownership

This Draft PR establishes an assignment and review requirements only. It does not claim a new rule implementation, fitted threshold, executed comparison, or performance result. The assigned teammate maintains this branch; the project lead reviews the definition and evidence before merging.

## Goal

Evaluate how well a simple, interpretable rule predicts grasp success and identify where its predictions differ from the existing Random Forest model.

## Tasks

- Define one rule using inputs available before the grasp and supported by the frozen 11-feature interface. Explain its assumptions and physical rationale.
- Before fitting, record the exact rule, input derivations, output type (hard label or probability), any fixed threshold, and any training-only threshold/parameter selection procedure in a reviewed task-specific plan. Do not silently rewrite a frozen protocol.
- If thresholds are estimated, use only the current training portion of each frozen group fold. Any searched values, selection metric, tie rule, and budget must be agreed before running. Never choose a threshold because it looks best on the fixed validation set.
- Compare the rule and the identified existing RF on the same 640 validation examples. Reuse RF predictions only after verifying dataset identity, authoritative trial IDs, group/split assignments, and the exact RF route/model provenance. Matching the word `validation` alone is insufficient.
- Otherwise reproduce predictions from the existing reviewed RF code. Do not tune a different RF or choose a favourable RF variant after inspecting disagreement results.
- Include at least one disagreement if one occurs. Show the relevant pre-grasp inputs, both decisions, RF probability, observed outcome, and a cautious explanation. If none occurs, report that fact rather than inventing an example.

## Supported inputs and rule choices

Use frozen `data/v1`: 2,560 TRAIN rows/160 groups and 640 validation rows/40 groups, with the original three grouped TRAIN folds. Keep raw identities and data/fold hashes unchanged.

The current CSV contains relative `scale`, not measured absolute object width. Do not compare `opening_m` directly to a dimensionless scale value. A width-based rule is acceptable only if the width can be derived from approved pre-grasp inputs and documented fixed geometry, without adding hidden measurements or outcomes. Record that derivation and its limits before running.

The existing supplementary plan offers another supported option: a one-variable Logistic baseline using

```text
log(sliding_friction * closing_force_n / (mass_kg * 9.81))
```

For that option, use fold-local scaling and the declared 12-C Logistic search, with TRAIN-only refitting. This is a command-based heuristic, not a measured contact-force law, force-closure certificate, or safety guarantee. It is a suggested supported baseline, not permission to try many rules and report only the best validation result.

## Output and evaluation contract

Use the shared prediction columns and all authoritative validation rows:

```text
row_index,trial_id,group_id,split,success,p_success,predicted_success
```

Use original global row indices. For a probabilistic rule, `p_success` is the estimated class-1 probability and the class decision is `p_success >= 0.5`, including ties.

For a hard rule, its decision may be represented as deterministic 0.0/1.0 in `p_success` only when the report explicitly identifies this encoding as a hard decision, not an estimated/calibrated success probability. Its principal RF comparison is balanced accuracy, failure-class-0 recall, and labelled confusion matrices. If common probability losses are also shown, identify the deterministic encoding and shared clipping convention; do not describe those numbers as evidence of calibrated rule probabilities. Do not invent confidence values to make a rule look probabilistic.

For the probabilistic baseline, report the full shared metrics, with log loss primary, followed by Brier score, ROC-AUC, balanced accuracy, failure recall, and confusion matrix. Reuse the shared scorer and whole-condition paired uncertainty. Any different threshold-selection objective for a hard rule must be explicitly reviewed and versioned before fitting, not presented as the unchanged probability-model protocol.

## Ready for review when

- [ ] The rule definition, assumptions, input availability, output type, and threshold/parameter-selection method are documented and were reviewed before fitting.
- [ ] The rule can be run with the setup and actually executed command provided in the PR; its definition and any learned parameters are saved.
- [ ] A table compares the rule and exact existing RF on identical validation identities using the applicable shared metrics.
- [ ] At least one disagreement is documented if one exists, with inputs, predictions, observed label, and limitations. A predictive disagreement alone is not proof of a physical failure cause.
- [ ] Source/environment/data/CV/RF provenance, actual fitting history where relevant, saved rule or pipeline, predictions, reports, and raw logs are supplied without overwriting reference runs.
- [ ] The strict shared packaging/evaluation checks pass; the reviewed rule/pipeline reproduces its reported decisions or probabilities.
- [ ] Reused RF artifacts, personal contributions, and AI assistance are disclosed according to course rules.

## Boundaries

Do not change data, labels, splits, reference RF results, or the independent final plan. Do not append the 320-trial pilot or use historical/final test outcomes for rule selection. Do not merge the entire RF archive into this branch merely to obtain predictions; retain precise references to the files actually reused.

An interpretable rule may perform worse than RF. A reproducible negative result with a useful disagreement analysis is a valid outcome. This assignment does not run MuJoCo or claim real-robot performance.

## Shared references

- [Frozen data and feature definitions](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/DATASET.md)
- [Shared evaluation contract](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/UNIFIED_EVALUATION.md)
- [Supplementary plan and physical proxy](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/proposal/Study_Plan.md)
- [Archived RF evidence](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/random-forest)
- [Team protocol and attribution](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/main/docs/TEAM_PROTOCOL.md)
