# Supplementary study plan — proposal revision

Revision 2026-12-03 — planned work, not results. The paired L1 comparison replaces only the former `lasso_interactions` extension. The four primary models, frozen data/base protocol and sealed final-test design remain unchanged.

## Source and budget

The base is `protocols/model_training_v1.json` at course commit `17ad7fe70441d004587558a5c75092c20e0805bd`, file SHA-256 `a6f61ea220a0742922f8a58d16b8c9e9357a7319a286d3b34066298107145156`. Keep its frozen data, three grouped folds, seed 5644, 12-candidate budget, mean-log-loss selection, candidate ordering and TRAIN-only refitting. General training/warning rules remain; the L1 exceptions below do not change primary routes. Any later grid change needs a new version.

The old committed three-candidate Logistic result is a reference, not a newly trained budget-matched result. XGBoost's extra version/environment must be pinned and reviewed before fitting. Equal candidate counts do not mean equal computation.

## Additional learned routes

Keep the common 11-raw-input interface. Record the actual internal representation and any selected subset separately; never add forbidden predictors.

| Route ID | Inputs / representation | Inherited search |
| --- | --- | --- |
| `logistic_speed_only` | `descent_speed_m_s` only | All 12 `C` values from the base `logistic` route |
| `logistic_object_only` | `target`, `scale`, `mass_kg`, `sliding_friction`; no pose or commands | Base `logistic` grid |
| `physics_proxy_logistic` | One scalar: log(sliding_friction × closing_force_n / (mass_kg × 9.81)); fold-local standardization then L2 Logistic | Base `logistic` grid |
| `l1_logistic` | Original main effects and encoded family; L1 Logistic | All 12 `C` values from base `logistic` |
| `l1_interactions` | Same main effects plus all 45 numeric pairwise products; L1 Logistic | Same 12-C grid |

The proxy is a command-based heuristic, not a force-closure or safety law; its Logistic mapping supplies probabilities. Its positive raw inputs permit the log, but log/scaled values may be zero or negative and must remain finite.

For the L1 pair, form all unordered products of the ten raw numeric inputs before fold-local scaling; exclude squares and categorical products. Match encoding/scaling, fixed L1-compatible solver/convergence settings and seed. Select each route's C independently; exact ties use the lowest candidate index. Freeze the pair list and coefficient-reporting tolerance before fitting. Report fold/final coefficients and retention, not causal importance. All-zero L1 coefficients are valid intercept-only models; the LASSO-selector zero-column failure rule does not apply.

Four primary routes plus five extensions give nine learned routes: at most 324 fold-level pipeline fits and nine selected TRAIN refits, excluding the old reference and constant prior. Any fixed XGBoost-baseline TRAIN fit is recorded separately, not an extra search candidate. These are planned counts; report actual timings and failures. A reviews source, versions and CV history, not just declared hashes.

## Matched execution experiment

This is a separate small policy study, not a modification of the frozen 3,840-trial classification-final plan. Before collection, freeze the best primary full-feature pipeline by development-validation log loss; exact ties follow the base route order. Freeze its artifact/source/environment hashes and every policy rule. No final-test ranking is used for selection.

- Twenty fresh conditions: four per existing object family; declared property strata stay within existing family-specific mass levels, scales and friction values. Save the exact stratum design before sampling/execution. Do not choose conditions to obtain a preferred class ratio.
- Keep concrete poses, error seeds and plan outside Git until model freeze. Use new same-domain poses and two fresh hidden XYZ-error draws per condition, uniform within ±4 mm per axis, paired across all five policies. Freeze and hash this plan before execution; release the plan and raw evidence after predictions/outcomes are locked.
- Settle one scene per condition/draw; save its full simulator state and observed context. Reproduce that state for each policy and apply the same latent-error draw. Candidate scoring uses this one observed context, not observations obtained by executing candidates.
- Candidate grid: descent speed [0.04, 0.10, 0.20] m/s; opening [0.04, 0.08] m; closing command [2, 4, 8] N; trigger [0, 0.01, 0.02] m. Enumerate in this order with the rightmost field changing fastest. Exclude only predeclared command/workspace violations, never predicted or observed failures.
- Fixed slow/medium/fast policies: respective speed above, opening 0.08 m, closing command 8 N, trigger 0 m. These are comparison settings, not guaranteed-safe choices.
- Success-first: greatest predicted probability; exact ties use lowest candidate index.
- Speed-aware: candidates with predicted probability ≥0.80; choose greatest speed, then greatest probability, then lowest candidate index. If none qualifies, record abstention without executing a grasp. The classification threshold stays 0.5; 0.80 is a separate fixed policy threshold.

Budget: 20 conditions × 2 draws × 5 policies = 200 planned policy opportunities. Abstentions reduce executed grasps, not the registered denominator. Record completion across all opportunities, conditional success among attempted grasps, coverage/abstentions, simulated attempt durations and failed-attempt durations. Total simulated attempt time divided by successful completions is null when none succeeds; do not silently omit failures or confuse it with mean successful-attempt duration. Report inference wall time separately. No retries are part of this comparison.

Preserve ordinary physical failures as negative outcomes. Invalid initialization/software/numerical faults remain nonlabels with evidence and block a complete matched comparison; do not silently replace them. Use the unchanged physical success rule. Any model/controller/data change after outcome inspection becomes a separately versioned exploratory study.

## Uncertainty and completion gates

Use 2,000 bootstrap draws, seed 5644, resampling whole condition groups within family and pairing the same draws across compared models/policies. Save the draws, valid/undefined counts and denominators. Validation and the small policy study provide descriptive evidence, not guaranteed power, population coverage, or multiplicity-adjusted proof.

A reviews added implementations before new policy labels are collected. Freeze all learners/settings before independent-final collection and lock predictions before label joining. The primary final IDs remain `logistic`, `lasso_logistic`, `random_forest`, and `xgboost`; L1 routes do not replace them. Any expanded final model list needs a separately reviewed amendment before model freeze. This revision runs no experiments and opens no sealed plan.
