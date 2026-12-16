# Locked-prediction evaluation

Purpose: **development**

Public development rehearsal, NOT independent final evidence

| Model | Output | Log loss | Brier | ROC-AUC | Balanced accuracy | Failure recall |
| --- | --- | --- | --- | --- | --- | --- |
| constant_train_prior | probability | 0.685352 | 0.246112 | 0.500000 | 0.500000 | 1.000000 |
| logistic_reference | probability | 0.384474 | 0.122072 | 0.909841 | 0.836508 | 0.844444 |
| random_forest | probability | 0.358736 | 0.104646 | 0.941190 | 0.900000 | 0.900000 |

Deterministic outputs are not included in probability-model rankings.
The 2,000 paired family-stratified whole-group bootstrap draws are descriptive.
No training, new physics trials, private plan reads, or final-test tuning occurred.
