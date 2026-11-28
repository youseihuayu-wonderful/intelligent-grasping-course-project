# LASSO feature selection + Logistic Regression

Actual frozen-v1 TRAIN fitting and development-validation evaluation; not final-test or robot execution results.

Selected alpha=0.0001, C=0.1; 14/15 encoded columns retained.

Raw predictors represented: target, scale, mass_kg, sliding_friction, x_m, y_m, yaw_rad, opening_m, closing_force_n, close_trigger_m, descent_speed_m_s.

| Metric | Validation value |
| --- | ---: |
| log_loss | 0.49417803 |
| brier | 0.16357834 |
| roc_auc | 0.83797722 |
| balanced_accuracy | 0.71354604 |
| failure_recall | 0.87153652 |

Full coefficients, per-fold selection and source identities are in feature_selection.csv, cv_results.json and run_config.json.

LASSO coefficients are screening coefficients, not success probabilities or causal importance. The fitted Logistic supplies p_success.

Implemented and executed with the coding assistant at the user's request; reference implementation, not an independently authored student submission.
