# Exploratory nested sparse-feature comparison

Descriptive development evidence conditional on fitted, overlapping outer-fold predictions; not independent confirmation, retraining uncertainty, confirmatory noninferiority, or a guarantee of 95% coverage.

Assistant-produced reference experiments at the user's request, not independently authored student submissions.

TRAIN OOF scores below are development evidence, not validation or final-test scores.

| Route | OOF status | Raw inputs in final refit | OOF log loss | Validation accuracy |
| --- | --- | ---: | ---: | ---: |
| logistic_full_v2 | completed | 11 | 0.5146741701560099 | 0.7484375 |
| lasso_sparse_v2 | completed | 5 | 0.5217098067490609 | 0.7328125 |
| logistic_speed_only_v2 | completed | 1 | 0.6843421824205492 | 0.6203125 |
| logistic_object_only_v2 | completed | 4 | 0.5475629453698321 | 0.6984375 |

| Route | Actual refits all use fewer raw inputs | OOF loss difference vs full | Descriptive 95% interval | Within exploratory budget flag |
| --- | --- | ---: | --- | --- |
| lasso_sparse_v2 | True | 0.0070356365930509535 | [-0.0005173496481354039, 0.014996939997075362] | False |
| logistic_speed_only_v2 | True | 0.16966801226453931 | [0.13482634867809973, 0.20439767311481757] | False |
| logistic_object_only_v2 | True | 0.03288877521382216 | [0.015533398480833382, 0.05152914573329938] | False |

Only all-row OOF routes receive metrics/bootstrap contrasts. No acceptable sparse candidate means no fallback.
The 0.01 loss budget is exploratory, not an application-derived safety guarantee.
Actual outer/final raw counts, descriptive contrast flags and exact saved fold identities are in report.json.
Target dummies count as one raw input. Inner projections alone do not establish fewer-feature refits.
