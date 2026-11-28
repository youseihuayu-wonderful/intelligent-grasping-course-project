# Model recommendation → real MuJoCo execution

This is the separate small policy study specified in [Study_Plan.md](proposal/Study_Plan.md), not the sealed classification-final experiment. It tests whether selecting a configuration using a frozen predictor helps physical grasping. It does not train a new controller or update the predictor online.

## Evidence and interpretation

- [Executed results and conclusions](../results/closed_loop_policy_v1/summary.md)
- [Every policy opportunity, including abstentions](../results/closed_loop_policy_v1/policy_opportunities.csv)
- [Machine-readable metrics and paired uncertainty](../results/closed_loop_policy_v1/summary.json)
- [Pre-collection policy](../protocols/closed_loop_policy_v1/policy.json) and [input-plan commitment](../protocols/closed_loop_policy_v1/commitment.json)
- [Released concrete conditions and perturbations](../results/closed_loop_policy_v1/released_plan.json)
- [Raw evidence publication receipt](../results/closed_loop_policy_v1/publication.json)

The videos elsewhere in this repository are fixed-controller demonstrations. They are not this experiment's predictions or labels. This study runs native MuJoCo dynamics without a graphical viewer; saving a video is unnecessary for executing or measuring a grasp.

## Frozen decision problem

The predictor is the existing **full-feature Random Forest**, selected by development-validation log loss among the executed full-feature primary pipelines. Its artifact SHA-256 is `9f8dfa3244a2a13dec90665f9c0c5ddd0f9284d91bdba457095926c16d5caa47`. It is not retrained, recalibrated or retuned for these outcomes. XGBoost is not part of this executed selection, and this study does not establish closed-loop performance of the five-input sparse Logistic model.

The design uses 20 new physical conditions, four per family (bowl, bottle, spoon, glass, pen). Each has two new independent uniform XYZ execution-offset draws within ±4 mm per axis. New poses are sampled inside the existing workspace. The four property strata per family are explicitly frozen in the policy; this is not exhaustive coverage of all property combinations or an estimate of a population-wide success rate.

For each condition/draw, the robot and object settle once for 500 actual 2 ms steps. The complete `mjSTATE_INTEGRATION` vector is saved and restored bit-exactly before every attempted policy, with the same initial observed pose. Python controller bookkeeping and collision logs are reset, not the physical scene. The original controller remains responsible for contact feedback and execution.

One observed pre-action context is scored over 54 commands, ordered with the rightmost axis varying fastest:

- descent speed: 0.04, 0.10, 0.20 m/s;
- initial opening: 0.04, 0.08 m;
- closing-force command: 2, 4, 8 N;
- closure-trigger height: 0, 0.01, 0.02 m.

The 11 classifier inputs remain the approved raw features. Latent execution offsets, IDs, contact diagnostics and outcomes never enter the predictor. All 54 scores and the five decisions are saved before any policy action.

| Policy | Decision |
| --- | --- |
| Fixed slow / medium / fast | Respective speed, opening 0.08 m, closing command 8 N, trigger 0 |
| Success-first | Highest predicted success probability; exact ties use the lowest candidate index |
| Speed-aware | Among candidates with predicted probability ≥0.80, choose highest speed, then highest probability, then lowest index; abstain if none qualifies |

There are **200 policy opportunities**, not necessarily 200 physical attempts. An abstention is neither a physical success nor a failed grasp. A probability threshold is not a safety or success guarantee. Candidate selection is not continuous/global trajectory optimization, and a speed command is not a constant measured TCP speed.

## Outcome and evaluation

A positive label requires original-controller success and independently observed uninterrupted two-second retention: two force-qualified finger contacts, no tabletop support, lift ≥0.10 m, and relative-position change <0.01 m. This uses the original physical rule. It is not a drawer-storage label, an orientation-stability guarantee or real-robot evidence.

Each actual execution records contacts, normal forces, target/TCP poses and saved controller references at every 2 ms tick. The shared settling prefix is recorded once, then combined with each restored-state execution for the existing independent contact/predicate/timer audit. Reused prefix records are not counted as additional physical settling calls. Verification reconstructs recorded physics; it is not a second independent dynamics simulation or independent sensing.

Report both success per valid attempt and completion per original opportunity, with coverage, abstentions, failures and invalids. Execution simulation time excludes shared settling; inference is reported separately in wall-clock seconds. Total attempt time per successful completion includes failed-attempt time and is undefined when no attempt succeeds. There are no retries or replacement trials. Initialization, software or numerical faults are nonlabels and block a complete matched comparison.

Uncertainty uses 2,000 saved bootstrap draws, seed 5644, resampling whole condition groups within each family and keeping both errors and all policies together. These are descriptive intervals with only four conditions per family, not guaranteed significance or population coverage. Some selected candidate combinations were not directly executed in the v1 eight-controls-per-condition collection; this limits trust in their rankings.

## Reproduce the method

The original simulator and its assets are required. The course's CSV-only lockfile is unchanged. Use Python 3.12 and the supplemental exact dependencies below; no API key, subscription or LLM is used.

```sh
SIM_REPO=/absolute/path/to/robot-grasp-simulation
PRIVATE_PLAN="$HOME/grasp-closed-loop-local/plan.json"
EVIDENCE="$HOME/grasp-closed-loop-local/evidence"

uv run --locked --with mujoco==3.3.7 --with pillow==12.3.0 --with python-dotenv==1.2.4 \
  python run_closed_loop_validation.py prepare --source-repo "$SIM_REPO" \
  --private-plan "$PRIVATE_PLAN" --protocol-dir protocols/closed_loop_policy_local
```

Review and freeze the new public policy and input commitment before physical collection. This creates a fresh local input plan, not a rerun presented as an independent final test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
uv run --locked --with mujoco==3.3.7 --with pillow==12.3.0 --with python-dotenv==1.2.4 \
  python run_closed_loop_validation.py collect --source-repo "$SIM_REPO" \
  --private-plan "$PRIVATE_PLAN" --protocol-dir protocols/closed_loop_policy_local \
  --evidence-dir "$EVIDENCE" --workers 3
```

Use new plan/output paths; the commands refuse overwriting an existing study. The source/runtime must match its newly frozen policy, including Python/platform provenance. The native source/assets must match the v1 environment hashes. The predictor runs under the course's NumPy 2.5.0; the original collector used NumPy 2.2.6. This runtime difference is disclosed in the policy, not silently treated as identical.

After collection and auditing finish, export the compact CSV, all candidate scores, trial rows, saved bootstrap draws and a short report:

```sh
uv run --locked python export_closed_loop_results.py \
  --evidence-dir "$EVIDENCE" --output results/closed_loop_policy_local
```

The exporter requires the locked completion receipt, checks the input-plan and summary hashes, preserves all 200 opportunities, and roundtrips every CSV field. It does not rerun physics, fit a model or replace a failed grasp.

To reproduce the reported metrics without rerunning dynamics, download/extract the complete evidence archive linked by the publication receipt, then call `closed_loop_analysis.audit_and_summarize(evidence_root, released_plan)` in the same supplemental package environment. That rechecks every saved physical trace and recomputes the paired bootstrap; it does not add new trials. The compact CSV is an evaluation record, not a replacement training dataset. Keep v1 splits and the separate sealed classification-final plan unchanged.

Assistant-produced implementation and results must be attributed under the course's actual collaboration and AI-assistance rules.
