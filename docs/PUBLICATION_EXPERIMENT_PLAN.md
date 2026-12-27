# Publication experiment plan

## Purpose and proposed contribution

**Main question: When do better grasp-success probabilities produce better configuration decisions at acceptable compute cost?**

A classifier can improve log loss without changing the command selected for a scene. A selective policy can raise success among attempted grasps simply by abstaining more often. A computationally expensive predictor can also be unsuitable for a decision deadline despite strong offline scores. The paper should connect probability quality, executed decisions, coverage, and computational cost rather than present a classifier leaderboard as a robotics result.

The proposed contribution is a reproducible empirical study of these connections in the existing five-family MuJoCo/Panda grasp-and-hold domain. It combines a genuinely independent probability comparison, paired policy execution, targeted explanations of decision differences, and decision-sized resource measurements. It does **not** propose a new learning algorithm, promise TabICL superiority, establish robot safety, or guarantee publication. Negative or mixed findings are valid outcomes.

This document proposes six work packages. It does not authorize collection, training, or access to sealed material. The first implementation step is the public prerequisite preparation described in [Independent test readiness](INDEPENDENT_TEST_READINESS.md), not completion of the 3,840 planned final trials.

## Evidence we have, and questions still open

| Evidence class | Current basis | What it supports—and what it does not |
| --- | --- | --- |
| Reported development evidence | Frozen v1: 2,560 TRAIN rows / 160 groups; 640 development-validation rows / 40 groups; [data definitions](DATASET.md) | Reproducible development comparisons. The old 640-row historical test is already public and is not fresh final evidence. |
| Reported model acceptance | [Full-model freeze](FULL_MODEL_FREEZE.md) and its linked source, artifact, environment, and prediction records | Ten accepted fitted models, including fixed and CV-selected TabICL. This current record supersedes the earlier handoff blockers in the [TabICL comparison plan](TABICL_V2_COMPARISON_PLAN.md). Acceptance is not an independent-test result. |
| Reported collection/evaluation development evidence | [Development pilot](DEVELOPMENT_PILOT.md), [evaluation workflow](FINAL_EVALUATION.md), and freeze acceptance | Public pilot execution and replay support pipeline development. They do not constitute blind final evaluation or demonstrate improved configuration selection. |
| Registered, unexecuted study | [Independent classification design](INDEPENDENT_TEST_PROTOCOL.md): 3,840 new trials / 240 conditions | A same-domain design with new poses and execution errors. No final scores or real-robot performance are available. |
| Registered, separate policy study | [Supplementary study plan](proposal/Study_Plan.md): 20 conditions × 2 paired errors × 5 policies | A small planned execution comparison, not an executed result and not part of the classification-final budget. |
| Conditional interpretation | Better probabilities could improve ranking or eligibility decisions under a fixed candidate set and policy | Requires policy execution and cost evidence. Improved classification accuracy or calibration alone does not establish better control. |
| Untested proposals | Cross-model policies, calibration/feature ablations, robustness/generalization, data-efficiency curves, and decision-sized resource measurements below | Each requires a pre-outcome specification and its own evidence. None is described here as completed. |

The current validation table is development evidence, not an equal-compute final ranking. Historical search budgets differ, and TabICL uses externally pretrained weights. Simulator-known object properties are available here; a physical deployment would need to estimate them and account for observation error and age.

## Scientific boundaries and order of work

1. **Preserve the original experiment.** Do not modify frozen data, folds, accepted models, final collection policy, or final-plan commitment to accommodate paper extensions. Do not relabel the historical test or pilot. Planning/readiness work must not open the sealed final plan, seed, concrete inputs, or outcomes, and must not launch collection or expensive inference.
2. **Separate development from evaluation.** Fit and select new methods using TRAIN only, with group-aware internal validation. Previously inspected development validation can motivate explicitly disclosed hypotheses, but it is not a new blind test or calibration-fitting set. Historical test labels are not development inputs for this program.
3. **Choose the evaluation route before outcomes.** Freeze desired new variants and policies before a common **new, separately registered blind evaluation**, or retain the original frozen comparison as its own study and evaluate additions on separate fresh data. The common-new-study option does not amend or replace the original sealed final plan. Do not inspect original final outcomes and then present adapted additions as if they had shared its untouched evaluation.
4. **Freeze the analysis as well as the methods.** Record hypotheses, primary contrasts, endpoints, exclusions, denominators, uncertainty procedure, budget, stopping rules, and artifact identities before the applicable outcomes are available. Any confirmatory extension needs its own multiplicity plan; otherwise label its comparisons descriptive. Never stop or enlarge a batch because significance, ranking, or class balance looks favorable.
5. **Keep every attempt.** Retain physical failures, abstentions, initialization/software/numerical faults, partial runs, and diagnostics with immutable identities. Ordinary grasp failures are negatives; unusable attempts are explicit nonlabels, not fabricated failures or discarded rows. Missing/nonlabel attempts block the original complete confirmatory comparison under its existing rules.
6. **Keep units of evidence distinct.** Condition groups, not rows or paired execution opportunities, are the independent experimental units. Simulated task time and inference wall time are different measurements. No simulator result becomes a real-robot claim without physical evidence.

### Work-package map

| Package | Question | Dependency / release gate | Measurable completion criterion |
| --- | --- | --- | --- |
| WP1: Independent probabilities | Do the frozen classifiers generalize to fresh same-domain conditions? | Public readiness record, then custodian authorization and unchanged freeze/collection gates | Complete all-attempt audit, ten-model blind prediction lock, and registered grouped comparison; otherwise an explicit blocked/incomplete record |
| WP2: Configuration decisions | Do better probabilities improve executed decisions and useful completion? | Separate policy registration; frozen models, scenes, candidate rules, and sample size before outcomes | Every registered policy opportunity accounted for, with paired completion/coverage/time estimates |
| WP3: Explanatory ablations | Are differences due to ranking, probability scale, features, or coverage? | TRAIN-only variant selection and freeze before fresh evaluation | Matched variant comparisons, decision-change diagnostics, and group-aware uncertainty |
| WP4: Robustness and transfer | What happens under observation error or held-out geometry/families? | Separate domain/perturbation registration and new evaluation material | Audited ground-truth/observation separation and results for every declared severity and held-out domain |
| WP5: Data efficiency | How does performance change with available labeled groups? | Predeclared common subset/draw/budget manifest and evaluation route | All 20/40/80/160-group comparisons completed or explicitly failed, with paired uncertainty and actual costs |
| WP6: Computational feasibility | Can each route serve a decision-sized query at an acceptable cost? | Frozen workloads, hardware, thread settings, deadlines, and repeat schedule | Cold/warm wall-time and memory records, with any cache variant separately validated |

WP1 readiness is the immediate starting point. WP2–WP6 specifications can be developed in parallel using public evidence, but their freeze gates cannot depend on sealed-test results. The rest of this document describes future execution, not permission to execute it in the readiness PR.

## WP1 — Complete the registered independent probability comparison

**Problem.** Repeated development inspection cannot establish generalization to untouched conditions. The independent final design answers this narrower question before any configuration-policy claim.

**Method and workflow.** Follow the [unchanged independent design](INDEPENDENT_TEST_PROTOCOL.md), [current ten-model acceptance](FULL_MODEL_FREEZE.md), and [prediction-lock workflow](FINAL_EVALUATION.md):

- Preserve `logistic`, `lasso_logistic`, `random_forest`, `rule_proxy`, `l1_logistic_main`, `l1_logistic_interactions`, `xgboost_baseline`, `xgboost`, `tabicl_v2_fixed`, and `tabicl_v2_tuned`. The scorer adds the frozen TRAIN-prevalence reference: ten fitted models and eleven scoring routes. Do not drop a slow, inconvenient, or poorly performing route.
- Keep the exact accepted fitted artifacts, TRAIN-only preprocessing/context, settings, sources, checkpoint identities, environments, query behavior, and thresholds. No retraining, recalibration, new selection, or TRAIN-plus-validation refit is part of WP1.
- Complete public prerequisite preparation first. The [readiness record](INDEPENDENT_TEST_READINESS.md) must distinguish repository evidence from custodian-only checks and unresolved local prerequisites. This plan asserts no new readiness result.
- Only after readiness and authorization may the custodian execute the existing 240-condition / 3,840-attempt plan. Preserve raw collection evidence and every attempted identity; audit settled inputs, label predicates, faults, and completeness without selective replacement.
- Export label-free inputs and separately held labels through the existing contract. Produce predictions for every accepted route, retain the exact prediction commitment outside the mutable bundle, and lock predictions **before label joining or release for scoring**. A failed model or missing/nonlabel attempt blocks the complete comparison; preserve the failure rather than score a convenient subset.
- Report primary log loss and registered secondary Brier score, ROC-AUC, balanced accuracy, failure recall, confusion matrices, and supports. Use the existing 2,000 paired whole-condition bootstrap draws, stratified by family, seed 5644, with identical sampled groups across models. Preserve undefined metrics and their reasons.

**Completion and interpretation.** Deliver a source-bound all-attempt audit, complete export, externally retained review/prediction commitments, unrounded per-row predictions, and registered reports. Retain raw errors and failed attempts as well as accepted outputs. The intervals remain descriptive and conditional on this constrained design, not multiplicity-adjusted superiority evidence. Even a clear probability improvement establishes neither faster grasp execution nor unseen-family generalization.

## WP2 — Test configuration decisions with paired execution

**Problem.** Probability scores do not measure whether a model chooses a useful action. Conditional success alone can reward a policy that attempts very few scenes.

**Preserve the registered study.** Keep the original small study separate: **20 conditions × 2 paired error draws × 5 policies = 200 policy opportunities**. Its single full-feature primary model is selected by development-validation log loss with the registered tie rule, not by final-test ranking. Preserve its exact rules and denominator; do not rename it as the expanded paper experiment.

**Proposed paper extension.** Compare the accepted RF, TRAIN-CV-selected XGBoost, and TRAIN-CV-selected TabICL under the same scenes and candidate rules. Before any policy outcomes, register a new cross-model policy-roster and sample-size amendment for this separate execution study. The natural base roster has three common fixed policies plus two learned policies for each of three models: nine policies, not five. Any calibration/feature variants add explicitly named policies and change the registered budget; they must not be added retrospectively.

For each fresh condition/error draw, settle one scene, save its complete simulator state and observed context, restore it for every compared policy, and apply the same hidden error draw. Score all candidates against that same observed settled scene—not observations obtained by trying candidates. Register sample size in **independent condition groups**, balanced across families, with a precision/power justification based only on development information and explicit assumptions. Two draws and multiple policies per group do not multiply the independent sample size. The small original study's 20 groups do not guarantee adequate power for the expanded comparison.

Use the existing candidate grid and deterministic ordering:

- Speed: 0.04, 0.10, 0.20 m/s; opening: 0.04, 0.08 m; closing command: 2, 4, 8 N; trigger: 0, 0.01, 0.02 m. This is **54 joint candidates before exclusions**. Enumerate in that order with the rightmost field changing fastest.
- Exclude only predeclared command/workspace violations, identically across models. Save the admissible candidate set and every exclusion reason. Predicted or observed failure is not an admissibility exclusion.
- Fixed slow/medium/fast: the respective speed, opening 0.08 m, closing command 8 N, trigger 0 m. These are baselines, not safety guarantees.
- Success-first: greatest predicted success probability; exact ties use the lowest candidate index.
- Speed-aware: eligibility at the fixed probability threshold **0.80**, then greatest speed, greatest probability, and lowest candidate index. If no candidate qualifies, record abstention without a grasp. This threshold is distinct from the classifier's 0.5 decision threshold and is not tuned on execution outcomes.

**Endpoints and analysis.** Predeclare the primary paired completion contrast and any secondary contrasts. For every policy report:

| Endpoint | Denominator / meaning |
| --- | --- |
| All-opportunity completion | Successful grasp-and-hold completions / all registered policy opportunities, including abstentions |
| Attempted success | Successful completions / executed, valid grasps; report null if none were attempted |
| Coverage | Attempted grasps / all registered opportunities, with abstention and nonlabel counts separately visible |
| Failure-inclusive simulated time per completion | Total simulated attempt duration, including failed attempts, / successful completions; null if none succeeds |
| Inference wall time | Separately measured prediction/selection cost, not simulated duration or physical robot time |

The execution registration must specify duration start/end events, timeouts, and any reset/settling costs included or excluded. Log abstention handling rather than implying a cost-free physical deployment. Ordinary physical failures retain negative labels; faults remain nonlabels and block a complete matched comparison. There are no selective retries or significance-based stopping rules.

Use paired, family-stratified whole-condition uncertainty, retaining both errors and all policies together when resampling. Report denominators and undefined bootstrap draws. **Completion** requires every registered opportunity accounted for, raw state/action/outcome/timing evidence, and paired estimates of completion, coverage, conditional success, and time. An improvement establishes only performance of the registered policies over their admissible candidate grids and simulator conditions—not global control optimality.

## WP3 — Explain differences with calibration, decision, and feature ablations

**Problem.** A changed policy outcome may arise from better candidate ranking, a shifted probability scale, changed eligibility coverage, or a different input representation. These mechanisms should not be conflated.

**Proposed workflow.** Before fresh evaluation, register a compact set of variants and contrasts rather than a post-result search:

1. **Calibration:** compare an uncalibrated route with a separately fitted, predeclared calibrator. Use TRAIN-only grouped out-of-fold predictions with nested selection when choosing calibrator/settings, or a group-held-out TRAIN calibration partition. Keep each calibration label out of its base predictor's fitting context, and document how the final base-model/calibrator pair is constructed. Apply the same declared construction across compared methods; fit no calibrator on development validation, historical test, or final labels.
2. **Decision mapping:** hold each probability vector and candidate set fixed while comparing success-first and the registered 0.80 speed-aware policy. Record rank agreement, selected-action agreement, eligible-candidate counts, abstention changes, and probability mass near the eligibility threshold. Report probability losses and reliability diagnostics alongside—not instead of—execution endpoints.
3. **Features:** predeclare a small full-input versus reduced-input comparison, informed by the [existing exploratory feature study](SPARSE_FEATURE_EXPERIMENT.md). Keep fitting and feature selection fold-local within TRAIN. Separate a changed model from a changed policy or candidate set; freeze feature lists, preprocessing, selection budgets, and artifacts before fresh evaluation. Report predictive and decision consequences, not just coefficient counts.

A **strictly monotone calibration map applied identically across a scene's candidates preserves their ordering and success-first argmax**. It can still change 0.80 eligibility, coverage, and speed-aware actions. A non-strict monotone map can create ties, so tie rules matter. The existing TabICL temperature choice is an internal TRAIN-CV-selected prediction hyperparameter, **not a separately fitted calibrator** and not automatically a monotone post-processing transformation of the final ensemble output.

Keep three notions distinct: candidate admissibility/availability, probability-threshold eligibility, and policy attempt coverage. A ranking metric on the registered sampled commands does not prove ranking quality over every possible command. The classification final provides eight commands per condition, not outcomes for all 54 candidate commands. Do not fabricate counterfactual candidate success or regret from model probabilities. Feature importance and observational subgroup associations are not causal effects; controlled paired execution can support only the specified policy contrast under the fixed simulator/controller.

**Completion.** Deliver TRAIN split/OOF provenance, frozen calibration/feature artifacts, all declared contrasts, decision-change diagnostics, and group-aware uncertainty on a valid fresh evaluation. A causal explanation or claim of better execution requires the corresponding controlled evidence, not merely an improved calibration plot.

## WP4 — Register robustness and held-out-domain studies separately

**Problem.** The original final design varies conditions within five known families and uses settled simulator inputs. It cannot establish robustness to uncertain perception, unseen shapes, or physical transfer.

**Input-error study.** Separately register which observed inputs are perturbed, their units, distributions, correlations, severities, repetitions, and valid-domain handling. Choose ranges from independent sensor/estimator specifications, external measurements, or explicitly labeled sensitivity assumptions—not from final outcomes. Distinguish:

- **Physical ground truth:** simulator object properties, true settled state, executed command, and the unchanged physical success observer.
- **Observed model inputs:** noisy estimates supplied to the predictor and policy. Perturbing an observed mass does not change the simulated object's physical mass; changing both is a different experiment.
- **Latent execution errors:** the hidden command disturbances already in the original design. They are not the same as observation noise and never become predictors.

Pair physical conditions and error draws across observation-noise variants and models. Freeze clipping, missing-input handling, and any reject/abstain behavior before outcomes. Measure probability degradation, action changes, completion, and coverage with whole-condition uncertainty. A physical-domain-shift arm, if desired, needs its own parameter changes and evaluation registration.

**Geometry/family generalization study.** Separately define held-out asset identities and the train/evaluation split at the geometry or family level. New geometry within a known family and an entirely unseen family are different claims. For leave-family-out experiments, exclude that family's rows from all task-specific fitting, selection, and calibration; the existing five-family-trained frozen models cannot serve as leave-family-out fits. Do not treat random held-out poses as held-out geometry.

Document `target` precisely: it is the categorical object-family input, not the success label. Freeze encoding and unseen-category behavior using training information only. If an unseen family lacks a meaningful encoding, register an explicit representation change or a family-input ablation and evaluate it as a new variant. Do not invent a test-tuned category mapping or fit outcome-based target encoding on evaluation data. Disclose that external TabICL pretraining limits claims about total prior data exposure.

**Completion.** Deliver a separate registration, asset/input identities, ground-truth and noisy-observation logs, and every declared severity/domain result with group-aware uncertainty and supports. Report sensitivity assumptions as assumptions. No real-robot claim follows from these simulations; physical validation is a separate expansion below.

## WP5 — Measure labeled-data efficiency fairly

**Problem.** A model may be useful with fewer labeled conditions even when its full-data score is similar. Row-wise subsampling would overstate the amount of independent evidence.

**Proposed workflow.** Use the same whole-group subsets of frozen TRAIN for LR, RF, XGBoost, and TabICL:

- Sizes: **20, 40, 80, and 160 groups**, balanced across five families: 4, 8, 16, and 32 groups per family. Retain every row of each selected condition group.
- Predeclare multiple seeded subset draws, their exact count, and whether subsets are nested within each draw. Publish a common subset manifest for all methods. At 160 groups, draws contain the same full TRAIN set; do not count duplicate full-data evaluations as independent evidence.
- Preserve the existing grouped fold assignments for retained groups where applicable; any nested calibration/selection splits are also TRAIN-only and recorded. Refit each learned preprocessing/selection stage only on its allowed subset/fold, never on omitted TRAIN groups or validation.
- Give all four methods the same declared subset-specific selection budget and common folds; freeze the candidate definitions and budget accounting before runs. Record actual fits, attempts, time, and failures. Equal candidate counts are not equal compute, so include measured resource costs and, if desired, a separately registered matched-compute budget tier.
- Keep TabICL's pretrained weights fixed while reducing its labeled TRAIN context to exactly the chosen subset. Refit its task-specific preprocessing on that subset; no full-TRAIN context or preprocessing may leak into a small-data arm. Disclose checkpoint identity and external pretraining; this is task-label efficiency, not equal total-data exposure.
- Make no historical-test-label or test-guided subset, hyperparameter, draw, or stopping choices. Freeze all learning-curve variants before their fresh evaluation; keep them out of the original frozen comparison.

Evaluate every method/draw on the same fresh evaluation conditions under the selected registration. Pair methods on identical TRAIN subsets and evaluation groups. Predeclare uncertainty that represents both training-draw variation and evaluation-condition variation, preserving overlap and pairing; repeated draws and repeated evaluation rows are not independent new samples. Report between-draw variation separately when a population-level interval is not justified.

**Completion.** Deliver the common subset/fold/budget manifests, all selected settings and attempts, per-draw predictions, probability and chosen policy endpoints, and actual fitting/context/inference costs. Plot learning curves with paired group-aware uncertainty, not a best-draw curve. Undefined or failed runs remain visible. The finding concerns the declared TRAIN population and fixed external priors, not universal sample complexity.

## WP6 — Measure decision-sized compute and memory

**Problem.** Offline batch timing and simulator duration do not measure the cost of selecting a command from one observed scene.

**Proposed workflow.** Register hardware, operating system, exact method environments, thread limits, workloads, repeats, and timing boundaries before measurement. Compare methods on the same hardware and same CPU-thread allowance; keep any accelerator study separately named. The principal workload is **one observed context's admissible candidate batch: 54 candidates before predeclared exclusions**, scored in the registered order. Record actual candidate count, batching, and query behavior. Use public or separately authorized contexts, not sealed final inputs for benchmarking.

Measure separately:

- **Cold path:** process/library startup and model loading, preprocessing/context restoration, prediction, and policy selection, with clearly defined inclusion boundaries.
- **Warm path:** repeated decision queries after documented warm-up, with context/model residency and all state reuse disclosed.
- **Memory:** peak process memory and measurement method/resolution, model/context residency, and any accelerator memory if applicable. Sampling is not an enforced memory limit.
- **Optional cached variant:** a separately versioned implementation with a predeclared probability-equivalence tolerance and matching action/eligibility checks against the frozen uncached route. Report maximum probability discrepancy, cache-build time, cache memory, lifetime/invalidation rules, and warm-query cost. Do not silently replace the accepted original model or omit cache-build costs from an amortized claim.

Choose a sufficient repeat schedule and quantile-precision criterion in advance. Report p50/p95 only when that schedule supplies adequate measurements for the claimed quantiles; otherwise report raw times and a modest summary with limitations. Do not invent p95 from a handful of expensive runs or stop when a favorable latency appears. Include failed/time-limited attempts without silently excluding them. Preserve raw timestamp and memory records.

Set an application-specific wall-time/memory budget before interpreting results. If no actual controller deadline is available, report an empirical trade-off curve and state that acceptability is unresolved. A 640-row validation batch time is **not** one-decision latency, nor is batch time divided by 640 a substitute for this workload. Do not add simulated task seconds to inference wall seconds and call the sum measured robot execution time. A deployment claim would additionally need observation capture/receipt times, inference start/end, actuator application, and resulting observation age.

**Completion.** Deliver reproducible workload/hardware manifests, cold/warm wall-time and memory samples, sufficiently supported summaries, and cache-equivalence evidence for any cache arm. Relate resource use to WP2 completion and coverage without asserting that faster inference proves better task execution.

## Smallest coherent paper and optional expansion

The smallest coherent paper is **WP1 + the separately registered cross-model WP2 + a compact WP3 explanation + WP6**. It asks whether observed probability differences translate into useful paired execution decisions and what computation they require. It needs both completion and abstention-aware reporting; a leaderboard plus a simulation video is insufficient. A null result can still reveal when ranking is unchanged, thresholds alter coverage, or computation dominates.

Before collecting this bundle, freeze its selected variants and decide whether they share a new blind evaluation or have fresh evaluation separate from the original WP1 comparison. Clearly label distinct datasets and registrations in the paper. Do not let original final outcomes determine the supposedly predeclared ablation or policy roster.

WP4 and WP5 broaden the paper only if their independently specified experiments are completed. If they are not included, limit claims to same-domain performance at the observed task-label budget; do not imply robustness or label efficiency. Their omission is a stated scope choice, not permission to claim unmeasured results.

An **optional real-robot expansion** requires a separate physical protocol: measured sensing uncertainty, controller/interface and safety review, explicit abort rules, fresh condition groups, paired/randomized policy order where feasible, actual capture-to-action timing, calibrated time/memory measurement, and all physical attempts and failures. Keep grasp-and-hold distinct from storage completion. Simulator properties cannot be treated as available robot observations without an estimation procedure. Report simulator and physical evidence separately; neither a rendered demo nor simulator robustness is sim-to-real validation.

## Execution checklist and evidence deliverables

Use these gates in order; each item is complete only when its named evidence exists. Assign accountable owners during planning without assuming that a particular teammate already completed a task.

- [ ] **Step 1 — Prepare public prerequisites.** Complete [Independent test readiness](INDEPENDENT_TEST_READINESS.md) using public policies, commitments, acceptance records, and evidence locations. Record passed, blocked, and custodian-only prerequisites separately. Preserve the unchanged protocol/model identities. Do not collect, train, rerun expensive inference, or access sealed files in this step.
- [ ] **Choose the paper bundle and evaluation boundary.** Record included work packages, hypotheses, primary/secondary contrasts, and the common-new-evaluation versus separate-fresh-evaluation decision. Keep the original classification-final design unchanged.
- [ ] **Register additions before outcomes.** Publish the policy-roster/sample-size amendment, ablation definitions, subset manifests, perturbation/domain rules where included, resource workload/repeats, uncertainty and multiplicity plans, stopping rules, and failure/abstention accounting.
- [ ] **Freeze every evaluated variant.** Retain fitted artifact/context/checkpoint, source, environment, feature, setting, calibration, threshold, candidate, and policy identities. Document TRAIN-only selection and external pretraining. Review the complete roster; do not substitute routes after results.
- [ ] **Authorize and execute only the applicable registered batch.** The custodian records satisfaction of collection gates. Retain raw plans under their custody rules, scene states, all attempts/nonlabels, errors, and integrity audits. Preserve incomplete or failed batches rather than selectively repair their outcomes.
- [ ] **Lock before release.** Retain label-free input identities and all required unrounded predictions; externally retain prediction commitments before label joining. For policy execution, freeze artifacts/rules beforehand and record candidate scores and selected actions before each outcome. Release sealed reproduction material only at the authorized stage.
- [ ] **Analyze the fixed endpoints.** Produce paired whole-group estimates, uncertainty artifacts, supports, undefined counts, exclusions, abstentions, failure-inclusive durations, and separate inference wall-time/memory records. Preserve all predeclared arms and report deviations.
- [ ] **Assemble the paper evidence package.** Supply registrations and amendments; dataset/condition manifests; model/source/environment inventories; TRAIN selection records; all-attempt audits; prediction/action locks; per-row predictions and per-opportunity execution logs; scoring/uncertainty outputs; resource raw samples; and a claim-to-evidence table separating development, independent simulation, and any physical findings. Report remaining limitations and incomplete gates explicitly—never fill them with inferred results.
