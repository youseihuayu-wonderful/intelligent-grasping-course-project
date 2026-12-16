# Locked-prediction evaluation

Purpose: **development**

Public development rehearsal, NOT independent final evidence

| Model | Output | Log loss | Brier | ROC-AUC | Balanced accuracy | Failure recall |
| --- | --- | --- | --- | --- | --- | --- |
| constant_train_prior | probability | 0.685352 | 0.246112 | 0.500000 | 0.500000 | 1.000000 |
| l1_logistic_interactions | probability | 0.339302 | 0.107801 | 0.928889 | 0.863492 | 0.905556 |
| l1_logistic_main | probability | 0.381275 | 0.120691 | 0.911587 | 0.842063 | 0.855556 |
| lasso_logistic | probability | 0.384567 | 0.122072 | 0.909762 | 0.836508 | 0.844444 |
| logistic | probability | 0.384474 | 0.122072 | 0.909841 | 0.836508 | 0.844444 |
| random_forest | probability | 0.358736 | 0.104646 | 0.941190 | 0.900000 | 0.900000 |
| rule_proxy | probability | 0.497010 | 0.162094 | 0.864643 | 0.767460 | 0.827778 |
| tabicl_v2_fixed | probability | 0.299194 | 0.090354 | 0.943810 | 0.891270 | 0.861111 |
| tabicl_v2_tuned | probability | 0.289376 | 0.086565 | 0.950873 | 0.896825 | 0.872222 |
| xgboost | probability | 0.306668 | 0.089714 | 0.947024 | 0.907143 | 0.900000 |
| xgboost_baseline | probability | 0.298587 | 0.087357 | 0.951944 | 0.906349 | 0.905556 |

Deterministic outputs are not included in probability-model rankings.
The 2,000 paired family-stratified whole-group bootstrap draws are descriptive.
No training, new physics trials, private plan reads, or final-test tuning occurred.
