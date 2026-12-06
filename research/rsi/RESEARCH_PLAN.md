# Contact-Validated Recursive Workflow Improvement for Robotic Grasping

## Status and scope

**Proposed research; simulation only.** This document specifies future work. The associated HTML is a literature analysis and interactive conceptual explanation, not an implemented agent or physical experiment. No new model training, MuJoCo trial or sealed-test access is part of this archive.

Work remains on `research/rsi-for-robotics`. Do not merge it into the course deliverable or change teammates' assigned models without a separate team decision. Hardware is optional future work, not a dependency or acceptance condition.

## 1. Research question

Under matched target-task search and physical-trial budgets, does persistent, applicability-bounded experience help an agent find a reliable grasping workflow on a new simulated task faster than search without history, direct configuration transfer, or warm-start non-LLM optimization?

The specific mechanism to investigate after a basic benchmark is **contact-grounded refinement memory supported by paired interventions and counterexamples**. Test whether it reduces negative transfer and admission of incorrect fixes—not merely whether a larger system obtains a higher best score.

Ordinary classifier retraining, a larger log, more samples, repeated planning or multiple agents alone do not establish this effect.

## 2. What is borrowed from MolRSI

Source: [MolRSI, arXiv:2610.39714v2](https://arxiv.org/html/2610.39714v2).

- Executable, versioned components are validated before reuse; example execution is not a safety or scientific-validity guarantee (§4.1.1, §S1.1).
- Solution memory stores workflows and development outcomes; refinement memory stores edits and their positive or negative outcomes; execution memory stores resources, failures and repairs (§S1.2).
- Current scores, exploration and source experience influence family/parent selection; memories also influence modifications and repairs (§S1.3).
- Both with-history and without-history conditions retain current-task feedback. Prior source experience is the key matched difference (§4.2.2, §4.3.2).
- Zero-search transfer retains target fitting and execution cost. It is not zero-shot deployment (§S1.3).

The paper does not report updating its foundation LLM weights. Its new wet-lab outcomes are prospective evaluation; feeding such outcomes back into later policy updates is discussed as future work. Its retrospective memory-pool analysis is not leakage-free online routing evidence. Only Explore Agent is explicitly named as an internal role; the role decomposition below is our proposal, not a reproduced team architecture.

## 3. Existing assets and missing work

| Available starting point | What it does not establish |
| --- | --- |
| MuJoCo/Panda grasping runtime in the upstream simulation repository | An autonomous RSI agent or a safe real-robot controller |
| Frozen v1: 3,840 rows, 240 condition groups, five rigid-proxy families | 240 independent robot tasks or unseen-geometry generalization |
| Eleven allowed inputs: object family and ten numeric context/control fields | Vision-estimated mass/friction, measured volume or contact-force sensing |
| LR/LASSO/RF references, assigned XGBoost work, grouped CV and provenance checks | A cross-task optimizer or a formal advantage of memory |
| Fixed grasp-and-hold acceptance and recorded storage demonstrations | Interchangeable grasp/storage labels or new training labels from video |

Keep the existing dataset, grouped splits, labels, references and sealed final test unchanged. A new task benchmark must be versioned separately. The published historical test cannot be relabelled as an untouched target test.

## 4. Define the two levels before implementing agents

### Inner level: solve a simulated grasping task

A task specification fixes geometry/instances, physical regime, initial-state distribution, execution disturbances, permitted controls, controller version and acceptance criterion. Changing a random seed alone is not a strong new-task definition.

A workflow may include feature construction, learner, hyperparameters, optional calibration and a candidate-configuration selection rule. Choose a bounded workflow grammar before comparing methods. Only declared components may vary.

The object context is not a decision variable during an attempt. Do not improve an episode by changing mass, friction or success criteria. Independently designed experiments may sample new conditions within a declared benchmark.

### Outer level: improve the search process

The search state includes the task descriptor, completed candidate records, remaining budget and permitted memory. A search action chooses a workflow family/parent, proposes an allowed modification, allocates a counterexample trial or selects a permitted repair.

Executed results update persistent memories, which must demonstrably affect later decisions. Freeze the source memory and search policy before final target assessment. Do not quietly train the optimizer on target test outcomes.

## 5. Proposed roles and immutable boundaries

| Role | Permitted responsibility |
| --- | --- |
| Explore/library builder | Package relevant existing methods with interfaces, provenance and validation records |
| Search/proposer | Choose family/parent and propose bounded workflow changes |
| Counterexample designer | Select admissible conditions that could falsify a proposed repair |
| Execution/repair worker | Run approved software and controller interfaces; diagnose permitted implementation/environment failures |
| Verifier/memory curator | Check raw evidence and regressions with a read-only evaluator; admit condition-bounded memories |

The fixed evaluator, labels, split/group identities, final-test access, trial accounting and physical-control limits are not editable tools. LLM votes do not assign physical success labels. Changes are validated and deployed between episodes, not while a contact controller is running.

Use the same backbone and available tools in single-agent/team comparisons. More roles are not inherently better and may cost more.

## 6. Milestones and review gates

### M0 — freeze a simulation-only experiment protocol

- Choose one initial grasp-and-hold task family and a concrete source/target separation. Preregister which physical regimes or object instances are new; reserve any unseen-geometry claim for genuinely new geometries.
- Separate source development, optimizer/meta-validation, target adaptation and final target assessment. Clone the same source-memory snapshot for each target; do not share target-specific results across target evaluations.
- Declare candidate grammar, fixed evaluator, feedback visibility, random seeds, failure accounting and resource caps. Determine practical budgets from a small runtime pilot rather than promise unmeasured throughput.
- Specify source-cost accounting and matched target budgets for all methods.

**Ready:** the task and permission contracts, split identities and budget accounting are reviewable before search begins. No sealed course-test materials are opened.

### M1 — reusable components and typed records

- Wrap existing feature, fitting, scoring and simulator interfaces without changing their scientific meaning.
- Save source/config/environment hashes, dependencies, input/output contracts and execution status. Validate in an isolated environment before admission.
- Define solution/refinement/execution records with task context, development metric, partition/seed, parent and child identities, logs, artifacts, observed costs and interpretation limits.
- Retain failed candidates and unsuccessful repairs. Distinguish invalid runs from valid physical failures.
- Record negative diagnostic findings too: for example, standardized one-hot columns are not missing categorical encoding. A repair must not silently disable scaling or alter regularization semantics.

**Ready:** a workflow can be replayed from its records, incorrect inputs are rejected, and training-only preprocessing/group separation remain intact. No uncontrolled code-generation or arbitrary model loading is introduced.

### M2 — D1: comparable workflow search

- Implement the same bounded candidate space for no-history search, history-guided search, direct retrieval/refit and non-LLM random/TPE-style optimization.
- Begin with a fixed, auditable search policy and typed memory. A retrieval-only warm start is a baseline, not sufficient evidence for RSI.
- Count every started candidate evaluation, failures, repairs, validation rollouts and setup costs. Avoid hidden candidates and duplicated evaluations; reuse only permitted label-independent computations.
- Return the best development-selected eligible workflow within budget. Do not claim a global optimum.

**Ready:** end-to-end development searches produce replayable decisions, complete attempts and budget–quality outputs; source history is the controlled difference in the main ablation.

### M3 — D2: contact-grounded memory and counterexamples

- Select an observable failure such as post-lift slip. Distinguish observed contacts/displacements from proposed causal explanations.
- Record the candidate repair and its predicted applicability. Design paired interventions under the same nominal condition and matched nuisance draws; isolate one permitted control factor where feasible.
- Include nearby conditions and counterexamples where the repair may stop helping. Log collisions and displaced objects as well as successful holds.
- Admit a memory only with its evidence and applicability limits. Joint changes support a combined-effect claim, not independent causal attribution to each component.

**Ready:** counterexample evidence is executable and traceable; an inapplicable memory can be rejected; effects are compared with text retrieval, applicability/failure-signature memory and ordinary warm-start baselines.

### M4 — freeze and evaluate on new simulated tasks

- Freeze backbone version, skills, source memory, optimizer policy and evaluator before exposing final target assessment.
- Permit only the declared target-adaptation data and feedback. Keep final target scores outside that target's search/memory. Use new held-out simulation conditions, not the already-inspected historical test.
- Report paired task/condition-level uncertainty and negative transfer, not only the best run. Prespecify interpretations for no improvement, invalid candidates and abstentions.
- Separate downstream predictor fitting from workflow selection and from physical-controller execution.

**Ready:** the main claim is supported or falsified under the preregistered comparisons; no test leakage or evaluator modification is required to obtain the result.

## 7. Required comparisons and measurements

| Comparison | Alternative explanation addressed |
| --- | --- |
| Same search, with vs without source history | Current-task search versus cross-task experience |
| Direct retrieval/refit vs retrieval plus search | A strong inherited configuration already suffices |
| Cold and equally informed warm-start random/TPE/BO | Ordinary sequential optimization and configuration reuse |
| Flat vs solution/refinement/execution memory | A larger context alone explains the benefit |
| With vs without physical counterexamples/applicability | The claimed contact-grounded transfer mechanism |
| Same-backbone single agent vs fixed/adaptive teams, if D4 is pursued | Extra tokens, feedback or trials rather than collaboration |

If agents can change program structure, the non-LLM comparison needs access to the same DSL/program grammar; comparing broad code search only with narrow parameter tuning is insufficient.

**Prediction:** grouped-CV log loss for development selection; after freezing, report Brier, AUC, balanced accuracy, failure recall and calibration. Calibration and feature selection must be fitted within training folds.

**Physical execution:** opportunity-level completion, collisions/drops, failed/total attempt time and total task time. Include abstentions and retries in denominators. Use a fixed successful-grasp definition, not the model's probability or a green UI state.

For compatibility with existing grasp-and-hold labels, bilateral finger contact, no table support, lift of at least 0.10 m, and target-to-TCP relative-position displacement below 0.01 m must hold continuously for 2.0 simulation seconds, with controller success. This is not a full-orientation or hardware-safety guarantee. Drawer placement/closure would require a separate task protocol and complete-task labels.

**Search efficiency:** budget–quality trajectories and evaluations/rollouts required to reach prespecified development quality. Count failed evaluations and resource-consuming repairs.

**Cost:** separate skill construction, source experience, target search, fitting, repairs, simulator rollouts, CPU/GPU time, wall time, tokens and monetary cost. Report total and, where justified in advance, amortized source cost. Fewer target iterations are not automatically a cheaper complete system.

**Timing:** search updates occur between episodes. Record observation capture/application on a consistent simulation clock, plus end-to-end wall-clock latency. Pausing simulation or accelerating video playback is not robot speed improvement.

## 8. Other directions remain options

- **D3 Optimizer-RSI:** evolve bounded diagnosis/proposal/retrieval/verification scheduling. Use skill-fixed/evolving × optimizer-fixed/evolving ablations; show improvement to the process producing later improvements.
- **D4 FalsificationTeam-RSI:** adaptively allocate proposer/challenger/verifier calls. Match total resources and isolate falsification, independent verification and scheduling effects.
- **D5 Freshness-RSI:** inject delays and dynamic-state disturbances in MuJoCo; test timestamp-aware workflow selection and freshness gates against fixed lightweight policies. Hardware is not required for this phase.

Do not implement all directions simultaneously. The starting recommendation is M0–M2, followed by the specific M3 contact-memory hypothesis.

## 9. Prior art and defensible novelty

- [MolRSI](https://arxiv.org/html/2610.39714v2): memory-guided workflow-search policy; §4.1, §S1.1–S1.3; matched RSI controls in §4.2.2 and §4.3.2. Exact independent reproduction is limited by missing code/settings and resource-report details.
- [ASPIRE](https://arxiv.org/html/2607.00272v2): program repair, independent verification, applicability/failure signatures and reusable skills already exist.
- [RHO](https://arxiv.org/html/2606.16458): policy repositories and deployment harnesses are already search objects.
- [SHAPER](https://arxiv.org/html/2608.11350): frozen models with evolving skills/context harnesses are already studied.
- [RPG](https://arxiv.org/html/2610.02204v1): MuJoCo practice, multi-agent diagnosis, skill/prompt revision and cross-task regression checks are close precedents.
- [Eureka](https://arxiv.org/abs/2310.12931) and [DrEureka](https://arxiv.org/abs/2406.01967): reward and domain-randomization optimization have substantial prior work and different inner-loop learning assumptions.

This search is not exhaustive. Neither a domain rename, additional agents, a memory database nor ordinary retraining supports a first-RSI-for-robotics claim. A publishable contribution, if obtained, must be a specific mechanism with strong matched controls and new simulation evidence; publication is not promised.
