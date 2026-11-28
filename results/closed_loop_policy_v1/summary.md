# Closed-loop policy validation — executed reference

Complete matched comparison: **True**. 200 opportunities; 176 independently audited physical attempts. Abstentions remain in opportunity denominators.

| Policy | Successes / valid attempts | Completion / opportunity | Coverage | Abstentions | Successful grasp time (sim s) | All attempt time / success (sim s) |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_slow | 24/40 | 60.0% | 100.0% | 0 | 18.259 | 28.341 |
| fixed_medium | 25/40 | 62.5% | 100.0% | 0 | 13.751 | 20.006 |
| fixed_fast | 26/40 | 65.0% | 100.0% | 0 | 12.160 | 17.033 |
| success_first | 25/40 | 62.5% | 100.0% | 0 | 13.784 | 20.255 |
| speed_aware | 15/16 | 37.5% | 40.0% | 24 | 13.197 | 14.004 |

## Conclusion

- **Closed-loop execution is feasible:** 200 planned opportunities produced 176 real grasps and 24 declared abstentions, with zero nonlabel faults. Every attempted grasp passed dense contact/predicate/timer consistency checks; all 2,160 candidate scores replayed exactly against the frozen model.
- **No observed benefit over fixed fast:** success-first completed 25/40 opportunities versus 26/40 for fixed fast, and used 20.255 versus 17.033 simulation seconds of total attempt time per successful completion. The completion-difference interval includes zero; this small study establishes neither general superiority nor general inferiority of the model.
- **93.75% is conditional on attempting:** speed-aware succeeded in 15/16 attempts but abstained on 24/40 opportunities. Its overall completion was 15/40 = 37.5%, not 93.75%. Its mean successful-grasp time was also longer than fixed fast; “speed-aware” is a policy name, not an observed speed guarantee.
- **Next research step:** investigate candidate ranking, probability calibration and the coverage threshold using development-only folds, with physical-rule baselines. Freeze any revised policy before a fresh execution study; do not tune on these outcomes and then call them an untouched test.

## Paired differences from each fixed strategy

Differences below are model-policy minus fixed-policy completion per original opportunity. Intervals are descriptive 95% whole-condition, family-stratified bootstrap intervals (2,000 paired draws), not guarantees of population benefit.

| Comparison | Observed difference (percentage points) | Descriptive 95% interval | Undefined draws |
| --- | --- | --- | --- |
| success_first − fixed_slow | +2.5 | [-5.0, +7.5] | 0 |
| success_first − fixed_medium | +0.0 | [-10.0, +7.5] | 0 |
| success_first − fixed_fast | -2.5 | [-15.0, +7.5] | 0 |
| speed_aware − fixed_slow | -22.5 | [-37.5, -10.0] | 0 |
| speed_aware − fixed_medium | -25.0 | [-42.5, -10.0] | 0 |
| speed_aware − fixed_fast | -27.5 | [-45.0, -12.5] | 0 |

## What this establishes

The frozen full-feature RF scored configurations before execution, and the unchanged native Panda controller actually attempted the selected grasps in MuJoCo. No animation, classifier accuracy or invented label substituted for execution. Every recorded recommendation is replayed against the exact fitted model. The result is a small closed-loop feasibility study, not proof that learned decisions generally improve grasping.

The learned policies can change speed, opening, force command and closure timing; fixed baselines use opening 0.08 m, force 8 N and trigger 0. Any observed difference is not an isolated speed effect and does not establish superiority to the best fixed configuration or a physical-rule policy. Twenty conditions are not exhaustive object/property coverage. Five-input sparse-Logistic closed-loop effectiveness is not tested here.

Unique recorded physics ticks: 1,189,813, including 20,000 genuinely shared settling ticks. End-to-end physical collection wall time (including instrumentation): 406.154 s with 3 workers. Shared 54-candidate inference wall time: 0.226074 s across 40 contexts. Simulation seconds and wall seconds are different quantities.

[Every opportunity](policy_opportunities.csv) · [Exact candidate scores](candidate_predictions.json) · [Raw trial rows](trials.json) · [Dense audit](audits.json) · [Saved bootstrap draws](bootstrap_weights.json) · [Full evidence publication](publication.json) · [Method and reproduction](../../docs/CLOSED_LOOP_VALIDATION.md)

Physical source freeze: `ce6aea20ad2594c38a3108b22682b303e13b9286`. The sealed classification-final plan and original training CSV are unchanged. NumPy 2.5.0 is recorded for this run; the original native collector used 2.2.6. Assistant-produced reference work must be disclosed according to course rules.
