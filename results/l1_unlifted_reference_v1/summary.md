# Original-feature L1 Logistic Regression: executed reference

**Selected C: 0.1**, independently selected from the shared 12-value grid by the lowest unweighted mean log loss across the three frozen grouped TRAIN folds. Mean TRAIN-CV log loss: **0.513962**.

This is an actual **L1 Logistic Regression without interaction features**, not the older L2 baseline and not squared-loss LASSO feature selection followed by L2 Logistic. The selected C happens to equal the earlier L2 reference's C; it was not copied from that run.

## Data and procedure

- Frozen `data/v1`: 2,560 TRAIN rows / 160 condition groups; 640 development-validation rows / 40 groups.
- All 11 approved original inputs: `target`, `scale`, `mass_kg`, `sliding_friction`, `x_m`, `y_m`, `yaw_rad`, `opening_m`, `closing_force_n`, `close_trigger_m`, `descent_speed_m_s`.
- `data_access.make_preprocessor(scale=True)`: fold-local `DictVectorizer(sparse=False)` followed by `StandardScaler` on all encoded columns, including the one-hot columns. The final pipeline has 15 encoded columns. Column order is reported in `report.json`; do not assume the one-hot columns come first.
- No pairwise products, squares, LASSO selector, feature resampling, class reweighting or fitted probability calibrator.
- Fit preprocessing and the classifier separately within each training fold. Select C using TRAIN CV only; refit once on all TRAIN; score validation only after selection.
- Twelve candidates and 36 fold fits, followed by one final TRAIN refit. Exact CV-score ties select the lowest candidate index. Zero-coefficient, intercept-only L1 candidates are valid and were not discarded.
- No historical-test scoring, sealed-final access, new simulation trials or changes to frozen data.

## Model settings

```python
LogisticRegression(
    C=0.1,                 # selected by TRAIN CV, not validation
    solver="saga",
    l1_ratio=1.0,          # L1, using the locked scikit-learn 1.9.1 API
    fit_intercept=True,
    class_weight=None,
    max_iter=50000,
    tol=1e-8,
    random_state=5644,
)
```

The complete searched grid is:

```python
[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03,
 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
```

Training ran sequentially on CPU with thread pools limited to one. Convergence and runtime warnings abort the run rather than silently removing candidates. The producer used Python 3.12.12, NumPy 2.5.0, SciPy 1.18.1, scikit-learn 1.9.1 and joblib 1.6.0.

## Development-validation results

All entries below use the same 640 validation rows. Classification uses `p_success >= 0.5`; failure recall refers to class 0.

| Metric | Value |
| --- | ---: |
| Log loss | 0.492608 |
| Brier score | 0.163020 |
| ROC-AUC | 0.840341 |
| Accuracy | 75.47% |
| Balanced accuracy | 71.61% |
| Failure-class recall | 87.66% |

The confusion matrix has actual labels as rows and predicted labels as columns, ordered `[0, 1]`:

```text
[[348,  49],
 [108, 135]]
```

The final refit has 14 of 15 encoded coefficients above the reporting tolerance `1e-8`, excluding the intercept. This is not a causal feature-importance result or evidence of a substantially reduced raw-input requirement.

## Evidence and verification

- [Full producer report](report.json): full-precision scores, CV results, selected C, source/data hashes, environment and limitations.
- [All 12 C scores](cv_results.csv), [36 fold records](fold_records.csv), [CV coefficients](cv_coefficients.csv), [final coefficients](coefficients.csv).
- [640 validation predictions](validation_predictions.csv) and [saved pipeline](model.joblib). Only deserialize models from a source you trust.
- [Frozen plan](frozen_plan.json), [initial run configuration](run_config.json), [producer artifact hashes](artifact_hashes.json).
- [Full merged stdout/stderr capture](producer_console.txt) and [producer progress log](run_log.txt).
- [Independent result verification](verification.json): 34 checks passed; saved-model replay reproduces all 640 probabilities exactly, with maximum absolute error 0. This replay did not retrain the model.
- Focused tests: [L1 boundaries](l1_tests.log), [baseline/data boundaries](baseline_tests.log), [shared data access](data_access_tests.log): 15 tests passed. The L1 tests cover exact CV ties, nonfinite candidate scores and valid all-zero coefficients.

The training source and plan were committed locally **before fitting** at `54a64b3079fd5bca149687d9a28af9bee09925dc`, based on course revision `c79050c471806051a676095b01103573e79154c8`. Publication adds these artifacts without changing the fitted source, frozen plan or predictions. `run_config.json` records the start of the run; the completed outcome is in `report.json`.

## Reproduce

In a clean checkout of this experiment branch, with `uv` installed:

```sh
uv sync --locked
uv run --locked python l1_baseline.py --output results/l1_unlifted_reference_v1_local
```

Use a new output directory. The trainer refuses an uncommitted worktree and never overwrites an existing run. Source: [training entry point](../../l1_baseline.py), [pre-fit plan](../../protocols/l1_unlifted_v1.json), [boundary tests](../../tests/test_l1_baseline.py).

## How to compare with Matt's interaction model

This supplies the original-feature L1 reference requested for the comparison. Matt's local interaction source and settings have not been supplied here. Before treating the runs as a matched comparison, verify the same frozen data/folds, raw main effects, fold-local preprocessing, solver, convergence settings, C grid and selection criterion. Choose C separately for the two routes; do not force the interaction model to use 0.1.

These are development classifier results, not a sealed final assessment, a physical robot grasp-success rate, or evidence that interactions improve prediction. A paired interaction comparison and group-level uncertainty still require both matched sets of predictions.
