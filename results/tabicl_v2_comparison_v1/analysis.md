# TabICLv2 development comparison — Step 6

**Status: seven available routes compared and audited; the full team comparison is incomplete.** PR #5's two L1 routes and PR #3's two XGBoost roles lack acceptable complete handoffs. They have no scores in this comparison. Step 7 model freeze and independent final collection remain blocked.

This run uses the same **640 validation rows / 40 groups**, with 397 failures and 243 successes. Selection and fitting occurred in the earlier TRAIN-only runs; Step 6 fits no model, performs no new search, and does not access the historical test, pilot or independent final test. The original `logistic` submission remains the primary reference; `tabicl_v2_tuned` remains the primary TabICL route.

## 1. Shared validation results

| Model | Log loss ↓ | Brier ↓ | ROC-AUC ↑ | Balanced accuracy ↑ | Failure recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| L2 Logistic reference | 0.494009 | 0.163581 | 0.838226 | 0.709431 | 0.871537 |
| LASSO selector + L2 Logistic | 0.494178 | 0.163578 | 0.837977 | 0.713546 | 0.871537 |
| Archived Random Forest | 0.423514 | 0.135798 | 0.892294 | 0.791735 | 0.871537 |
| Physical proxy | 0.557107 | 0.188976 | 0.786345 | 0.653341 | 0.775819 |
| TabICLv2 fixed (diagnostic) | 0.399614 | 0.127951 | 0.894533 | 0.795851 | 0.871537 |
| TabICLv2 tuned (primary) | 0.399969 | 0.127240 | 0.894844 | 0.820542 | 0.871537 |
| TRAIN-prior constant | 0.669812 | 0.238389 | 0.500000 | 0.500000 | 1.000000 |

All metrics come from `baseline.validation_metrics`. Threshold: success at `p_success >= 0.5`. The automatic constant uses the TRAIN-label mean, not validation prevalence. Full-precision results, labelled confusion matrices, and source provenance are in [report.json](report.json), [comparison.csv](comparison.csv), and [confusion_matrices.json](confusion_matrices.json).

The fixed diagnostic has slightly lower log loss than the tuned route. It does **not** replace the preregistered primary route. These development observations do not establish an overall team winner: the L1 and XGBoost handoffs are missing.

## 2. Paired uncertainty and interpretation

Candidate-minus-reference differences below use **2,000 identical family-stratified whole-group bootstrap draws**, seed 5644. Negative log-loss differences favour tuned TabICL.

| Reference for tuned TabICL | Role | Log-loss difference | Descriptive 95% interval |
| --- | --- | ---: | --- |
| L2 Logistic | Primary | -0.094040 | [-0.136688, -0.053821] |
| Random Forest | Secondary | -0.023545 | [-0.058187, +0.014569] |
| Fixed TabICL | Secondary | +0.000355 | [-0.005020, +0.005700] |

Tuned TabICL has lower observed log loss than the Logistic reference. Against Random Forest, the secondary interval crosses zero; this does not establish a reliable advantage or equivalence. The fixed-versus-tuned interval also crosses zero. These are descriptive development intervals—not multiplicity-adjusted significance tests, equal-compute evidence, or an untouched final assessment.

[uncertainty.json](uncertainty.json) contains all five metrics and original candidate-minus-Logistic contrasts. [secondary_contrasts.json](secondary_contrasts.json) contains additional tuned-TabICL log-loss/Brier contrasts. The latter pool shared-metric group losses using the exact saved [draw multiplicities](bootstrap_group_weights.csv), rather than rerunning models or subtracting unrelated interval endpoints. The additive calculation reproduces all existing log-loss/Brier intervals within `1e-12`.

## 3. Family, error and calibration diagnostics

Each family has eight condition groups and 128 rows. These are small descriptive slices, not independent confirmatory experiments.

| Family | Successes / 128 rows | Logistic log loss | Tuned TabICL log loss | Difference |
| --- | ---: | ---: | ---: | ---: |
| bottle | 56 | 0.386255 | 0.347734 | -0.038521 |
| bowl | 42 | 0.426771 | 0.362281 | -0.064490 |
| glass | 30 | 0.262309 | 0.133140 | -0.129169 |
| pen | 79 | 0.849539 | 0.662118 | -0.187421 |
| spoon | 36 | 0.545172 | 0.494574 | -0.050598 |

The observed tuned-route log loss is lower than Logistic's in all five families. Pen remains its highest-loss family. These associations do not identify physical causes.

| Model | Failures predicted successful | Successes predicted failed |
| --- | ---: | ---: |
| L2 Logistic reference | 51 | 110 |
| LASSO selector + L2 Logistic | 51 | 108 |
| Archived Random Forest | 51 | 70 |
| Physical proxy | 89 | 114 |
| TabICLv2 fixed (diagnostic) | 51 | 68 |
| TabICLv2 tuned (primary) | 51 | 56 |
| TRAIN-prior constant | 0 | 243 |

Relative to Logistic, tuned TabICL reduces missed successes from 110 to 56, but the missed-failure count stays at 51. Equal counts do not imply identical error cases. The constant's failure recall of 1.0 comes from predicting failure for every row; it misses all 243 successes. Every model's complete error cases and source-trial links are retained in [errors/](errors/), with deterministic highest-loss summaries in [error_summary.json](error_summary.json).

Tuned TabICL's ten fixed reliability bins:

| Probability bin | Rows | Mean predicted success | Observed success fraction |
| --- | ---: | ---: | ---: |
| [0.0, 0.1) | 216 | 0.031268 | 0.027778 |
| [0.1, 0.2) | 58 | 0.125728 | 0.103448 |
| [0.2, 0.3) | 42 | 0.251734 | 0.095238 |
| [0.3, 0.4) | 52 | 0.356479 | 0.403846 |
| [0.4, 0.5) | 34 | 0.453909 | 0.558824 |
| [0.5, 0.6) | 62 | 0.533045 | 0.709677 |
| [0.6, 0.7) | 34 | 0.661244 | 0.882353 |
| [0.7, 0.8) | 44 | 0.746605 | 0.840909 |
| [0.8, 0.9) | 66 | 0.866989 | 0.742424 |
| [0.9, 1.0] | 32 | 0.928540 | 0.843750 |

The bins show both over- and underprediction; lower Brier score and higher AUC are not proof of calibration. These counts are correlated within condition groups. No calibrator or new threshold was fitted. [calibration_bins.json](calibration_bins.json) and [family_metrics.json](family_metrics.json) retain all models, supports and undefined-value conventions.

## 4. Search budgets and effective inputs

| Model | Candidate budget | Effective inputs | Mean TRAIN-CV log loss |
| --- | --- | --- | ---: |
| L2 Logistic reference | 3 | 11 raw → 15 encoded → 15 retained | 0.514831 |
| LASSO selector + L2 Logistic | 12 | 11 raw → 15 encoded → 14 retained | 0.515244 |
| Archived Random Forest | 12 | 11 raw → 15 encoded → 15 retained | 0.480170 |
| Physical proxy | 12 | 3 raw → 1 encoded → 1 retained | 0.599206 |
| TabICLv2 fixed (diagnostic) | 1, reused within the 12-setting search | 11 raw → 15 encoded → 15 retained | 0.468740 |
| TabICLv2 tuned (primary) | 12 | 11 raw → 15 encoded → 15 retained | 0.467666 |
| TRAIN-prior constant | 0 | 0 raw → 0 encoded → 0 retained | — |

LASSO here is a squared-loss selector followed by L2 Logistic, not Matt's L1 classifier. Its 14 retained encoded columns still represent all 11 raw inputs. The physical proxy derives one grip-margin feature from friction, closing force and mass; it is prior-engineered, not a plain full-feature classifier.

Both TabICL routes use external synthetic pretraining, 15 encoded inputs and 2,560 retained TRAIN context rows; pretrained neural weights are not fine-tuned. Equal project data or twelve candidates does not mean equal total learning resources. The fixed route reuses candidate 1's three existing folds; the primary route selected candidate 9. Their shared 36-fold search must not be counted twice.

The Random Forest is the original log-loss-selected package from archived revision `367c03383fc2edb7ec9222bc7b18c52ee1b8f8cb`, trained from `68dd5cb237ee6642b6031bbe04ee28f7d59a43f7`. Its accuracy-selected archive role shared the same fitted artifact and is not counted again. Neither the later RF rerun nor a teammate branch was merged. Historical LR/LASSO/RF references and this TabICL extension disclose assistant implementation/execution; they are not independently authored student submissions.

## 5. Observed resource costs and limitations

These are **reused measurements, not a matched-hardware benchmark**. A dash means unrecorded or inapplicable, never zero cost.

| Model | Recorded CV (s) | TRAIN fit (s) | 640-row prediction (s) | Peak RSS (MiB) | Artifact bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| L2 Logistic reference | — | — | — | — | 2257 |
| LASSO selector + L2 Logistic | 0.300 | 0.011240 | 0.001356 | — | 2993 |
| Archived Random Forest | 10.658 | 0.269535 | 0.013001 | — | 22267618 |
| Physical proxy | — | — | — | — | 1617 |
| TabICLv2 fixed (diagnostic) | — | 0.182453 | 69.325233 | 2925.797 | 111317862 |
| TabICLv2 tuned (primary) | 4757.413 | 0.166130 | 273.210006 | 5403.453 | 111318247 |
| TRAIN-prior constant | — | — | — | — | — |

TabICL ran on Apple M5 Pro / arm64, one CPU compute thread, without AMP, KV cache or disk offload. The fixed/tuned checkpoint loads were 0.125347/0.106253 seconds, **included** in their fit times. Worker totals including serialization/replay were 139.743/557.977 seconds, within the unchanged 600-second / 8-GiB limits. Peak RSS is the larger of recorded worker OS peak and sampled process-tree peak.

LASSO and RF report macOS/arm64, 15 logical CPUs and one-thread settings, but not the processor identity or peak RSS. The original Logistic report lacks hardware and separated timings. The proxy reports Windows/AMD64, 22 CPUs and a total run time of 0.541224 seconds; separate phases/effective thread counts are not recorded. Do not derive a cross-machine speedup ratio. Upstream pretraining and checkpoint-acquisition wall costs are not measured.

The predeclared timing fixture was already measured in Step 4: **8 estimators, 320 TRAIN context rows, five TRAIN queries**. Reuse its fixed three repetitions:

| Registered smoke query | Repeats | Median (s) | Minimum (s) | Maximum (s) |
| --- | ---: | ---: | ---: | ---: |
| Warm five-row batch | 3 | 1.231800 | 1.230024 | 1.237967 |
| Singleton | 3 | 1.216354 | 1.214825 | 1.216820 |

This smoke fixture is **not** the 2,560-context full-TRAIN model, the 32-estimator tuned route, or a robot-control latency benchmark. Full-validation prediction times above remain separate. [comparison_context.json](comparison_context.json) and [comparison_context.csv](comparison_context.csv) retain source paths, hardware/thread declarations, feature counts, measured costs and reasons for missing fields.

## 6. Missing handoffs and completion gate

- **[Matt's PR #5](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/5), reviewed at `e8cc93fd7ec45139e815a14dc2e4ed0f3b4d1822`:** the comparison source saves `model_base` twice; both nominal artifacts have the same Git blob. Fitted raw-input encoding/lifting are absent, predictions use local ordinals and six-decimal probabilities, and complete run/replay evidence is missing. Deliver the real raw and interaction pipelines, canonical unrounded predictions, environment/provenance and fresh-process full-validation/singleton replay.
- **[Ben's PR #3](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/3), reviewed at `8471464396e1953bf7c34ee98164e6cb8667ca24`:** no fitted pipelines are published. The script-defined DataFrame transformer/module-scope training prevents the requested portable raw-dictionary replay. Canonical unrounded exports and complete environment/run reports/manifests/replay are also missing.

Recover genuine retained fitted state where possible. If it was lost, record a separate producer refit with reviewed source/settings; do not reconstruct a model from rounded coefficients, treat a new fit as the original, or retune until it wins. Keep the accepted CV choices unchanged. Once both handoffs pass review, run a **new** complete-roster comparison directory, retain this available-route analysis, and only then address the joint Step 7 freeze. The exact roster and blocking evidence are in [the pre-run roster](../../records/tabicl_v2_step6_roster_v1.json).

## 7. Reproduction and verification

First follow [the environment and model download instructions](../../environments/tabicl_v2/README.md). The two TabICL bundles are release assets; the imported RF snapshot and its unchanged manifest are under [the comparator inputs](../tabicl_v2_comparator_inputs_v1/random_forest/). The recorded evaluator run is [logged here](../../records/tabicl_v2_step6_run_v1.log); use a fresh output directory for reproduction:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --offline --locked --project environments/tabicl_v2 python evaluate_models.py \
  --submission submissions/logistic_baseline_v1.json \
  --submission submissions/lasso_logistic_v1.json \
  --submission submissions/rule_proxy_v1.json \
  --submission results/tabicl_v2_comparator_inputs_v1/random_forest/submissions/random_forest.json \
  --submission submissions/tabicl_v2_fixed_v1.json \
  --submission submissions/tabicl_v2_tuned_v1.json \
  --reference logistic \
  --output results/tabicl_v2_comparison_local
```

The common evaluator completed in 19.940 seconds. Six strict submission checks passed; the automatic TRAIN-prior baseline makes seven rows. A separate hash-restricted RF replay checked the original complete 2,560-row fitted state and reproduced all 640 probabilities exactly. It did not rerun training or weaken the original-reference-only verifier.

The output audit checked **4,480 prediction rows, 1,113 error rows, 35 family/model results, 70 reliability bins, all 2,000 paired draws, 14 additive metric intervals and 12 additive reference-contrast intervals**, original-reference regression results, and protected inputs/source identities. No new unit-test suite, model fitting, private-final access or arbitrary model loading was performed. Source/audit programs and limitations are preserved in [the input audit](../../records/tabicl_v2_step6_inputs_v1.json) and [Step 6 record](../../records/tabicl_v2_step6_v1.json). This validates the supplied comparison evidence, not arbitrary producer honesty or an independent rerun of every historical training process.
