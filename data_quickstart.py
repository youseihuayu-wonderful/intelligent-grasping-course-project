"""Show safe sklearn inputs on the frozen folds; preprocessing only, no classifier."""
import json

import numpy as np

from data_access import load_development_data, make_preprocessor


def main():
    data = load_development_data()
    X_train = data["train"]["X"]
    y_train = data["train"]["y"]
    groups = data["train"]["groups"]
    metadata = data["train"]["metadata"]
    folds = []
    for fold, (fit_indices, held_out_indices) in enumerate(data["cv"]):
        # Fit a fresh preprocessor on this fold's fitting rows only.
        preprocessing = make_preprocessor(scale=True)
        X_fit = preprocessing.fit_transform([X_train[i] for i in fit_indices])
        X_held_out = preprocessing.transform([X_train[i] for i in held_out_indices])
        if not np.isfinite(X_fit).all() or not np.isfinite(X_held_out).all():
            raise ValueError("Nonfinite encoded features")
        if set(groups[fit_indices]) & set(groups[held_out_indices]):
            raise ValueError("Condition groups cross a CV fold")
        folds.append({"fold": fold, "fit_shape": list(X_fit.shape),
                      "held_out_shape": list(X_held_out.shape)})
    print(json.dumps({
        "train_rows": len(y_train), "validation_rows": len(data["validation"]["y"]),
        "raw_features": data["feature_names"], "label_dtype": str(y_train.dtype),
        "train_condition_groups": len(set(groups)),
        "tracking_fields_kept_separate": list(metadata[0]), "folds": folds,
        "classifier_fits": 0, "historical_or_final_test_scoring": False,
        "next": "Place make_preprocessor inside your full classifier Pipeline; use the same data['cv'] on TRAIN.",
    }, indent=2))


if __name__ == "__main__":
    main()
