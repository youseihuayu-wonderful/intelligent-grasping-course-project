# Data quick start — shared sklearn inputs

Use this page for loading data, not for changing the experiment. The original `data/v1` CSV, labels, group IDs, row order, partitions and three TRAIN-CV folds are unchanged. No new simulation trials or classifier results are added.

## Run the example

Update your working branch from the shared repository's `main`, then run from the repository root:

```sh
uv sync --locked
uv run --locked python data_quickstart.py
```

This actually loads the frozen data and encodes/scales each of the three training folds separately. It prints the resulting numeric array shapes. It does **not** fit a classifier, search hyperparameters, score validation/test, or open the sealed final test. No pandas or additional dependency is required.

To inspect just the data summary: `uv run --locked python data_access.py`.

## Load X, y, groups and the fixed folds

```python
from data_access import load_development_data, make_preprocessor

data = load_development_data()
X_train = data["train"]["X"]
y_train = data["train"]["y"]
groups = data["train"]["groups"]
metadata = data["train"]["metadata"]
cv = data["cv"]
X_validation = data["validation"]["X"]
y_validation = data["validation"]["y"]
preprocessing = make_preprocessor(scale=True)  # UNFITTED; put inside your model pipeline
```

- **X:** a list of dictionaries containing only the 11 approved pre-grasp features. The ten numeric values are floats. `target` remains the categorical object family—it is **not** the label. IDs, groups, split names, success labels, execution time and provenance never enter X.
- **y:** a one-dimensional NumPy integer array of `success` labels (0/1).
- **groups:** a separate one-dimensional array of condition-group IDs; not a predictor.
- **metadata:** original global `row_index`, `trial_id`, `group_id` and `split` for joining predictions. Rows are not renumbered.
- **cv:** the frozen three `(fit_indices, held_out_indices)` pairs, already mapped to TRAIN-local positions in the returned X/y order. Do not apply raw global manifest indices to a training-only array, regenerate folds or randomize row order.

**X is ready for the supplied sklearn preprocessor, not a bare classifier.** `make_preprocessor(scale=True)` returns an unfitted `DictVectorizer` + `StandardScaler` pipeline, matching the existing linear-route convention. For tree routes use `scale=False` (encoding only). Put it **inside the full preprocessing-plus-classifier Pipeline**, then pass that full pipeline to `GridSearchCV` or fit a fresh one on each frozen training fold. Do not fit preprocessing once on all TRAIN rows before inner CV, or on validation/test data.

The helper does not implement the classifier, the 45 interactions, or the physical proxy. Those remain the assigned experiments. Numeric interaction products must be formed before scaling; a physical proxy uses its reviewed transformation. Existing solver, search-budget, warning and delivery rules remain unchanged. If your training code imports `data_access.py`, include it in your source/helper hash inventory.

## Separate raw CSV files

These are convenient views of the master CSV, **not a new dataset or a new split**. They retain all original columns, including tracking/diagnostic columns; do not pass the whole CSV into a classifier. The loader above selects the approved inputs.

| File | Rows | Use |
| --- | ---: | --- |
| [train.csv](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/results/data_access_v1/train.csv) | 2,560 | Fitting with the frozen grouped TRAIN-CV folds |
| [validation.csv](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/results/data_access_v1/validation.csv) | 640 | Development evaluation after TRAIN-only selection/refit |
| [historical_test.csv](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/results/data_access_v1/historical_test.csv) | 640 | Already public/inspected; **not for current tuning/scoring and not the sealed final test** |

[Export manifest, hashes and read-back verification](../results/data_access_v1/manifest.json) · [Authoritative frozen package](../data/v1/) · [Feature units and physical label definition](DATASET.md).

`load_development_data()` returns only TRAIN and VALIDATION arrays, not historical-test arrays. The underlying frozen-package validator structurally checks the complete already-public v1 package. Nothing here accesses the private final plan, final inputs or final labels.

Recreate a separate export without overwriting the committed files:

```sh
uv run --locked python data_access.py --export-dir results/data_access_local
```

Every destination must be new and outside the authoritative input package. Exported headers and row values/order are read back and compared with the frozen source. The manifest records source/export hashes; it does not claim a new physical experiment or model evaluation.
