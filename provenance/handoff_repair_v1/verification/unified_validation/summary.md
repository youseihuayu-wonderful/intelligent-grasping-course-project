# Unified validation evaluation

Development validation only; no historical-test, pilot or private-final scoring.

| Model | Log loss ↓ | Brier ↓ | ROC-AUC ↑ | Balanced accuracy ↑ | Failure recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| ben_xgb_baseline | 0.388907 | 0.125336 | 0.900929 | 0.808994 | 0.869018 |
| ben_xgb_selected | 0.386998 | 0.124564 | 0.902152 | 0.811389 | 0.861461 |
| constant_train_prior | 0.669812 | 0.238389 | 0.500000 | 0.500000 | 1.000000 |
| matt_l1_baseline | 0.492609 | 0.163021 | 0.840341 | 0.716065 | 0.876574 |
| matt_l1_interactions | 0.428295 | 0.138095 | 0.878798 | 0.788045 | 0.831234 |

Rows: 640; condition groups: 40; paired-difference reference: `matt_l1_baseline`.

Read `uncertainty.json` for paired, family-stratified whole-group intervals, defined-replicate counts and limitations. `bootstrap_group_weights.csv` preserves every draw.

All submitted models use the same authoritative row identities and scoring rules. Training-feature/CV claims are checked declarations tied to hashed files, not an independent audit of arbitrary training execution. The evaluator never unpickles model artifacts.

Only submitted real models are listed. The constant reference uses training prevalence only. No model ranking here is a fresh final-test or physical-execution claim.
