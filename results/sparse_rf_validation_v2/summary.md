# Unified validation evaluation

Development validation only; no historical-test, pilot or private-final scoring.

| Model | Log loss ↓ | Brier ↓ | ROC-AUC ↑ | Balanced accuracy ↑ | Failure recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| constant_train_prior | 0.669812 | 0.238389 | 0.500000 | 0.500000 | 1.000000 |
| lasso_sparse_v2 | 0.498842 | 0.164835 | 0.838029 | 0.692846 | 0.858942 |
| logistic_full_v2 | 0.494009 | 0.163581 | 0.838226 | 0.709431 | 0.871537 |
| logistic_object_only_v2 | 0.537944 | 0.181366 | 0.810560 | 0.646780 | 0.861461 |
| logistic_speed_only_v2 | 0.669831 | 0.238398 | 0.490671 | 0.500000 | 1.000000 |
| random_forest | 0.423514 | 0.135798 | 0.892294 | 0.791735 | 0.871537 |
| random_forest_accuracy | 0.423514 | 0.135798 | 0.892294 | 0.791735 | 0.871537 |

Rows: 640; condition groups: 40; paired-difference reference: `logistic_full_v2`.

Read `uncertainty.json` for paired, family-stratified whole-group intervals, defined-replicate counts and limitations. `bootstrap_group_weights.csv` preserves every draw.

All submitted models use the same authoritative row identities and scoring rules. Training-feature/CV claims are checked declarations tied to hashed files, not an independent audit of arbitrary training execution. The evaluator never unpickles model artifacts.

Only submitted real models are listed. The constant reference uses training prevalence only. No model ranking here is a fresh final-test or physical-execution claim.
