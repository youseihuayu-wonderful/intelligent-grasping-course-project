# Interpretable grip-margin rule vs Random Forest: results

Development validation only (640 rows, 40 condition groups). No historical-test, pilot or final-test rows were scored. Everything below follows the frozen plan [`protocols/rule_proxy_v1.json`](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/blob/fe92f861002c19763e4f26f057eed383153c5be8/protocols/rule_proxy_v1.json) (SHA-256 `b4df73ffd7add2658eb42f7c3d1c3db182c1665cee463dae95f4a696de9c8c77`), approved by the project lead on 2026-12-02 before any fitting.

## Summary

- One physically motivated feature, `grip_margin_log = ln(sliding_friction * closing_force_n / (mass_kg * 9.81))`, fed to a logistic regression, reaches ROC-AUC 0.786 and log loss 0.557.
- On this validation set, the original Random Forest (candidate 8) scores better on every shared metric, and every paired 95% interval excludes zero. The same holds against the x86 RF reproduction (candidate 4).
- The models disagree on 146 of 640 trials; RF is correct in 114 of them, the rule in 32. In the plan's fixed example, a very light pen, the rule assigns a high success probability to a grasp that failed.
- Per object, the picture is mixed: the rule ranks bowl and glass outcomes about as well as or better than RF, but ranks pen outcomes worse than chance. These per-object estimates rest on 8 condition groups each and are descriptive.

## What was run

Commands as executed, from the repository root:

```
uv run --locked python -m models.rule_proxy.train --output results/rule_proxy_v1

uv run --locked python evaluation_submission.py create --model-id rule_proxy --predictions results/rule_proxy_v1/validation_predictions.csv --run-report results/rule_proxy_v1/report.json --training-code models/rule_proxy/train.py --model-artifact results/rule_proxy_v1/model.joblib --output submissions/rule_proxy_v1.json

uv run --locked python evaluate_models.py --submission submissions/rule_proxy_v1.json --submission submissions/random_forest.json --reference random_forest --output results/rule_vs_rf_v1

uv run --locked python evaluate_models.py --submission submissions/rule_proxy_v1.json --submission submissions/random_forest_rerun_v1.json --reference random_forest --output results/rule_vs_rf_x86_reproduction_v1

uv run --locked python -m models.rule_proxy.disagreements --output results/rule_vs_rf_v1_disagreements
```

| Output | Contents |
| --- | --- |
| `results/rule_proxy_v1/` | official run: report, CV results, validation predictions, model, run log |
| `submissions/rule_proxy_v1.json` | packaged rule submission |
| `results/rule_vs_rf_v1/` | primary comparison (vs RF candidate 8) |
| `results/rule_vs_rf_x86_reproduction_v1/` | secondary comparison (vs RF candidate 4) |
| `results/rule_vs_rf_v1_disagreements/` | disagreement analysis |
| `results/rule_proxy_v1_verify/` | reproducibility rerun (supporting evidence only) |

Model selection used only the three frozen grouped TRAIN folds: 12 values of C, minimum mean CV log loss, ties to the lowest index. Candidate 9 (C = 3.0) was selected (mean CV log loss 0.599206). Mean CV log loss changes very little for C values above 0.1, suggesting that weaker regularization provides little additional benefit for this one-feature model. The RF files were restored from the pinned commits and matched all ten SHA-256 values in the plan before use; they are referenced, not committed here.

## The fitted rule

In raw units, `P(success) = sigmoid(0.583 * grip_margin_log - 0.977)`. The rule predicts success when `grip_margin_log >= 1.676`, that is, when **friction x closing force / object weight >= 5.34**. The positive coefficient is consistent with the physical expectation that more grip relative to weight makes a held grasp more likely.

## Primary comparison: rule vs original RF (candidate 8)

| Model | Log loss (lower is better) | Brier (lower is better) | ROC-AUC | Balanced accuracy | Failure recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant training prior | 0.6698 | 0.2384 | 0.5000 | 0.5000 | 1.0000 |
| Grip-margin rule | 0.5571 | 0.1890 | 0.7863 | 0.6533 | 0.7758 |
| Random Forest, candidate 8 | 0.4235 | 0.1358 | 0.8923 | 0.7917 | 0.8715 |

Confusion matrices (rows = true 0, 1; columns = predicted 0, 1): rule `[[308, 89], [114, 129]]`; RF `[[346, 51], [70, 173]]`.

Paired differences, rule minus RF, with 95% whole-condition-group bootstrap intervals (2,000 resamples, stratified by object):

| Metric | Estimate | 95% interval |
| --- | ---: | ---: |
| Log loss | +0.134 | [+0.094, +0.174] |
| Brier | +0.053 | [+0.036, +0.071] |
| ROC-AUC | -0.106 | [-0.158, -0.060] |
| Balanced accuracy | -0.138 | [-0.202, -0.070] |
| Failure recall | -0.096 | [-0.158, -0.041] |

### Per-object observation

From `results/rule_vs_rf_v1/family_metrics.json`:

| Object | Rule ROC-AUC | RF ROC-AUC | Rule balanced accuracy | RF balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Bottle | 0.887 | 0.906 | 0.744 | 0.796 |
| Bowl | 0.952 | 0.904 | 0.571 | 0.709 |
| Glass | 0.980 | 0.984 | 0.567 | 0.933 |
| Pen | 0.359 | 0.783 | 0.443 | 0.682 |
| Spoon | 0.718 | 0.841 | 0.635 | 0.702 |

The rule ranks bowl outcomes better than RF and glass outcomes about as well, yet its balanced accuracy on both is much lower at the shared 0.5 threshold. Ranking performance and performance at a fixed threshold are different properties. On pens the rule ranks worse than chance: within pens, higher grip margins tend to go with lower success, as in the disagreement example below. Each object has only 8 validation condition groups, so these are descriptive observations, not tested findings, and no threshold or model was changed on the basis of them.

## Secondary comparison: rule vs x86 RF reproduction (candidate 4)

Reported separately, as agreed. The conclusion is unchanged: log loss +0.131 [+0.093, +0.172], Brier +0.053 [+0.036, +0.070], ROC-AUC -0.107 [-0.158, -0.061], balanced accuracy -0.128 [-0.196, -0.060], failure recall -0.103 [-0.162, -0.051]. All intervals exclude zero.

## Disagreements (primary RF only)

Definition from the plan: validation rows where the two hard decisions differ.

| Object | RF correct | Rule correct |
| --- | ---: | ---: |
| Bottle | 11 | 5 |
| Bowl | 17 | 9 |
| Glass | 24 | 2 |
| Pen | 37 | 11 |
| Spoon | 25 | 5 |
| **All** | **114** | **32** |

The rule is correct in a larger share of disagreements on bowls (9 of 26) and pens (11 of 48) than on glass (2 of 26). All 146 rows, with inputs and both predictions, are in `results/rule_vs_rf_v1_disagreements/disagreements.csv`.

**Pre-registered example** (largest |p_rule - p_rf|, ties to the lowest row_index): `five_object_v2.s20261121.pen_19.control_2.draw_0`, row 3378. A 0.005 kg pen with sliding friction 1.2 and closing force 4.0 N gives a grip ratio of about 98 (`grip_margin_log` 4.58), well above the 5.34 boundary. The rule predicts success with p = 0.845; RF predicts failure with p = 0.139; the grasp failed.

One possible explanation, not tested here: for very light objects the force-to-weight ratio may stop being the limiting factor, so the rule assigns high success probabilities that the outcomes do not support, while RF can use object type, pose and gripper opening, which the rule ignores. This is a predictive disagreement, not evidence of the physical cause of the failure.

## Provenance and reproducibility

- The official run was executed before the trainer was committed, so its report records revision `fe92f86`, which does not contain `models/`. The trainer was then committed unchanged at `9184027`: its SHA-256 matches the run report's `code_sha256`, and `features.py` matches `source_hashes`.
- A rerun from `9184027` (`results/rule_proxy_v1_verify/`) reproduced all 640 validation predictions byte for byte. The official result remains `results/rule_proxy_v1/`.
- The trainer checks the plan and base-protocol hashes before running, refuses existing output folders, and confirms that the saved model reproduces every saved probability exactly.
- Cross-platform retraining agrees to within 1.1e-16 per probability; see How to reproduce, step 4.

## How to reproduce

Tested on a fresh clone (Linux x86) on 2026-12-08. Use a clone with line conversion off so file hashes match: `git clone -c core.autocrlf=false --branch team/simple-rule-vs-rf https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project.git`.

1. Set up and check the frozen data:
   ```
   uv sync --locked
   uv run --locked python baseline.py --validate-only
   ```
2. Restore the two RF runs from their pinned commits (they stay uncommitted), then check all ten files against the plan's hashes:
   ```
   git restore --source=367c03383fc2edb7ec9222bc7b18c52ee1b8f8cb -- results/random_forest_v1/models/random_forest/validation_predictions.csv results/random_forest_v1/models/random_forest/report.json results/random_forest_v1/models/random_forest/model.joblib submissions/random_forest.json train_random_forest.py
   git restore --source=6c7d376864e12508034a537f0fb6fb5d97bff1f7 -- results/random_forest_rerun_v1/models/random_forest/validation_predictions.csv results/random_forest_rerun_v1/models/random_forest/report.json results/random_forest_rerun_v1/models/random_forest/model.joblib submissions/random_forest_rerun_v1.json
   uv run --locked python -c "import json,hashlib;p=json.load(open('protocols/rule_proxy_v1.json'));a=p['rf_reference']['artifacts']+p['rf_reproduction']['artifacts'];bad=[x['path'] for x in a if hashlib.sha256(open(x['path'],'rb').read()).hexdigest()!=x['sha256']];print('all OK' if not bad else bad)"
   ```
3. Re-score from the committed predictions (any new output folder name):
   ```
   uv run --locked python evaluate_models.py --submission submissions/rule_proxy_v1.json --submission submissions/random_forest.json --reference random_forest --output results/check_primary
   uv run --locked python evaluate_models.py --submission submissions/rule_proxy_v1.json --submission submissions/random_forest_rerun_v1.json --reference random_forest --output results/check_secondary
   uv run --locked python -m models.rule_proxy.disagreements --output results/check_disagreements
   ```
   Expected: `comparison.csv`, `disagreements.csv` and the disagreement `summary.json` are byte-identical to the committed ones. `uncertainty.json` has identical content; its bytes can differ only by line endings, because the shared evaluator writes text in the platform's default mode.
4. Optionally retrain the rule into a new folder:
   ```
   uv run --locked python -m models.rule_proxy.train --output results/check_rule
   ```
   On the same platform this reproduces the committed predictions byte for byte (shown by `results/rule_proxy_v1_verify/`). On the fresh Linux x86 clone, 84 of 640 probabilities differed in the last binary digit (at most 1.1e-16) from the Windows run, with no decision changes and identical log loss and Brier score. ROC-AUC changed in the fourth decimal (0.7863 to 0.7861) because the one-feature rule yields only about 41 distinct probabilities, and two values tied on Windows were one last-bit apart on Linux; ROC-AUC scores tied values differently.

## Limitations

- Development-validation evidence only, on data the team has already inspected; not a fresh test or a physical-execution claim.
- Per-object results rest on 8 condition groups per object and are descriptive.
- The rule is a command-based heuristic, not a measured contact-force law or force-closure guarantee, and ignores geometry, pose, opening, trigger distance and approach speed.
- The group-bootstrap intervals account for within-condition dependence, but remain approximate given only 40 validation groups.
- The reported metrics include no multiple-comparison adjustment.

## Contributions and AI assistance

Experiment design, execution, and verification by Francesco Di Mise, with the plan reviewed and approved by the project lead. The plan, trainer, disagreement script, and this write-up were drafted with AI assistance and reviewed and run by the author. RF artifacts are reused from the original published run (`367c033`) and the x86 reproduction (`6c7d376`).