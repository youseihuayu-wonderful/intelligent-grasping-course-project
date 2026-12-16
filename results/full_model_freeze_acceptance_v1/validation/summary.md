# Unified validation evaluation

Development validation only; no historical-test, pilot or private-final scoring.

| Model | Log loss ↓ | Brier ↓ | ROC-AUC ↑ | Balanced accuracy ↑ | Failure recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| constant_train_prior | 0.669812 | 0.238389 | 0.500000 | 0.500000 | 1.000000 |
| l1_logistic_interactions | 0.428295 | 0.138095 | 0.878798 | 0.788045 | 0.831234 |
| l1_logistic_main | 0.492609 | 0.163021 | 0.840341 | 0.716065 | 0.876574 |
| lasso_logistic | 0.494178 | 0.163578 | 0.837977 | 0.713546 | 0.871537 |
| logistic | 0.494009 | 0.163581 | 0.838226 | 0.709431 | 0.871537 |
| random_forest | 0.423514 | 0.135798 | 0.892294 | 0.791735 | 0.871537 |
| rule_proxy | 0.557107 | 0.188976 | 0.786345 | 0.653341 | 0.775819 |
| tabicl_v2_fixed | 0.399614 | 0.127951 | 0.894533 | 0.795851 | 0.871537 |
| tabicl_v2_tuned | 0.399969 | 0.127240 | 0.894844 | 0.820542 | 0.871537 |
| xgboost | 0.386998 | 0.124564 | 0.902152 | 0.811389 | 0.861461 |
| xgboost_baseline | 0.388907 | 0.125336 | 0.900929 | 0.808994 | 0.869018 |

Rows: 640; condition groups: 40; paired-difference reference: `logistic`.

Read `uncertainty.json` for paired, family-stratified whole-group intervals, defined-replicate counts and limitations. `bootstrap_group_weights.csv` preserves every draw.

All submitted models use the same authoritative row identities and scoring rules. Training-feature/CV claims are checked declarations tied to hashed files, not an independent audit of arbitrary training execution. The evaluator never unpickles model artifacts.

Only submitted real models are listed. The constant reference uses training prevalence only. No model ranking here is a fresh final-test or physical-execution claim.
