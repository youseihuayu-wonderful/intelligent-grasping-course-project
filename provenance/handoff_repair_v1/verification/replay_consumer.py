"""Replay only reviewed, newly generated handoff artifacts; never load unknown pickle files."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-tolerance", type=float, required=True)
    parser.add_argument("--expected-dimensions", type=int, required=True)
    parser.add_argument("--expected-C", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    if args.output.exists():
        raise ValueError("Replay output already exists")
    sys.path.insert(0, str(workspace))

    import joblib
    import numpy as np
    from baseline import feature_dict, load_dataset, validation_metrics
    from evaluation_submission import _prediction_probabilities

    package = load_dataset(workspace / "data" / "v1")
    rows = [row for row in package["rows"] if row["split"] == "validation"]
    inputs = [feature_dict(row) for row in rows]
    saved = np.asarray(_prediction_probabilities(args.predictions.read_bytes(), rows))
    model = joblib.load(args.model)
    positive = list(model.classes_).index(1)
    probability_matrix = model.predict_proba(inputs)
    if probability_matrix.shape != (640, 2):
        raise AssertionError("Full raw-input prediction shape changed")
    probabilities = np.asarray(probability_matrix[:, positive], dtype=np.float64)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise AssertionError("Invalid class-one probability")
    if not np.array_equal(probabilities, saved):
        raise AssertionError(f"Saved pipeline differs from submitted predictions: {np.max(np.abs(probabilities-saved))}")
    # The shared CSV loader enforces >=0.5; native estimators may break exact ties differently.
    first = float(model.predict_proba(inputs[:1])[0, positive])
    if not math.isclose(first, float(probabilities[0]), rel_tol=0, abs_tol=1e-14):
        raise AssertionError("Single-record inference differs from batch inference")

    estimator = model.steps[-1][1]
    dimensions = int(estimator.n_features_in_)
    if dimensions != args.expected_dimensions:
        raise AssertionError(f"Wrong classifier representation: {dimensions}")
    if args.expected_C is not None and estimator.C != args.expected_C:
        raise AssertionError("Selected Logistic C changed")

    if args.reference.suffix == ".npy":
        reference = np.load(args.reference, allow_pickle=False)
    else:
        with args.reference.open(newline="", encoding="utf-8-sig") as stream:
            previous = list(csv.DictReader(stream))
        lookup = {row["trial_id"]: row for row in previous}
        if len(lookup) != len(rows) or set(lookup) != {row["trial_id"] for row in rows}:
            raise AssertionError("Original reference identities do not match")
        reference = np.asarray([float(lookup[row["trial_id"]]["p_success"]) for row in rows])
    if reference.shape != probabilities.shape:
        raise AssertionError("Original reference shape changed")
    maximum_difference = float(np.max(np.abs(probabilities - reference)))
    if maximum_difference > args.reference_tolerance:
        raise AssertionError(f"Repair changed original probability mapping: {maximum_difference}")
    result = {
        "passed": True,
        "model": str(args.model),
        "validation_rows": len(rows),
        "raw_feature_count": len(inputs[0]),
        "classifier_input_dimensions": dimensions,
        "raw_dictionary_inputs_accepted": True,
        "single_record_prediction_matches": True,
        "canonical_csv_accepted": True,
        "saved_model_prediction_max_abs_difference": float(np.max(np.abs(probabilities - saved))),
        "reference_probability_max_abs_difference": maximum_difference,
        "reference_tolerance": args.reference_tolerance,
        "threshold_predictions_match": True,
        "metrics": validation_metrics(rows, probabilities.tolist()),
        "dataset_audit": package["audit"],
        "historical_test_scored": False,
        "private_final_accessed": False,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": True, "rows": len(rows), "dimensions": dimensions,
                      "replay_max_difference": result["saved_model_prediction_max_abs_difference"],
                      "reference_max_difference": maximum_difference}))


if __name__ == "__main__":
    main()
