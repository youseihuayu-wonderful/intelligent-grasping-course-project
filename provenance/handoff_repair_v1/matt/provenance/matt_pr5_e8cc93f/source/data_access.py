"""Shared frozen-v1 data access: approved X dictionaries, y, groups and fixed CV."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline import FEATURES, feature_dict, load_dataset, sha256
from evaluate_models import new_output

ROOT = Path(__file__).resolve().parent
SPLIT_FILES = {"train": "train.csv", "validation": "validation.csv", "test": "historical_test.csv"}
SOURCE_FILES = ("data_access.py", "baseline.py", "evaluate_models.py", "evaluation_submission.py",
                "evaluation_uncertainty.py", "pyproject.toml", "uv.lock")


def _partition(rows, split):
    selected = [row for row in rows if row["split"] == split]
    return {
        "X": [feature_dict(row) for row in selected],
        "y": np.asarray([int(row["success"]) for row in selected], dtype=np.int64),
        "groups": np.asarray([row["group_id"] for row in selected], dtype=str),
        "metadata": [{"row_index": int(row["row_index"]), "trial_id": row["trial_id"],
                      "group_id": row["group_id"], "split": row["split"]} for row in selected],
    }


def load_development_data(data_dir=None):
    """Return TRAIN/VALIDATION only; X is raw dictionaries, not globally encoded data.

    cv contains TRAIN-local index pairs and applies to train['X']/train['y'] in
    their returned order. Metadata and group identifiers are never model inputs.
    The public historical test is structurally checked by load_dataset, but no
    historical-test arrays or sealed-final inputs are returned by this API.
    """
    package = load_dataset(ROOT / "data/v1" if data_dir is None else data_dir)
    return {"train": _partition(package["rows"], "train"),
            "validation": _partition(package["rows"], "validation"),
            "cv": package["cv"], "audit": package["audit"],
            "feature_names": list(FEATURES), "categorical_features": ["target"],
            "numeric_features": list(FEATURES[1:])}


def make_preprocessor(*, scale=True):
    """Create an UNFITTED baseline-compatible encoder/scaler for a model pipeline.

    Linear routes use scale=True; tree routes use scale=False. Keep this object
    inside the full pipeline searched/fitted separately on each training fold.
    This helper does not create Matt's interaction terms or Franco's proxy.
    """
    steps = [("vectorizer", DictVectorizer(sparse=False))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def export_splits(output, *, data_dir=None):
    """Write and read-back-check new raw CSV views; never resplit or preprocess."""
    output = new_output(output).resolve()
    source = (ROOT / "data/v1" if data_dir is None else Path(data_dir)).resolve()
    if output.is_relative_to(source):
        raise ValueError("Do not export inside the authoritative input package")
    package = load_dataset(source)
    fields = list(package["rows"][0])
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, filename in SPLIT_FILES.items():
        selected = [row for row in package["rows"] if row["split"] == split]
        path = output / filename
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected)
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            restored = list(reader)
            if reader.fieldnames != fields or restored != selected:
                raise ValueError(f"Exported rows/columns differ from the frozen source: {filename}")
        content = path.read_bytes()
        files[filename] = {"source_split": split, "rows": len(selected),
                           "groups": len({row["group_id"] for row in selected}),
                           "bytes": len(content), "sha256": sha256(content), "readback_verified": True,
                           "development_use": split in {"train", "validation"}}
    manifest = {
        "schema_version": 1, "kind": "derived_raw_csv_views_of_frozen_v1",
        "dataset_version": package["manifest"]["dataset_version"],
        "source_package_sha256": package["audit"]["sha256"], "files": files,
        "columns": fields, "approved_features": list(FEATURES), "label": "success",
        "tracking_columns": ["row_index", "trial_id", "group_id", "split"],
        "cv": "Use load_development_data()['cv']: frozen TRAIN-local arrays, never global IDs on train.csv",
        "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in SOURCE_FILES},
        "original_row_order_and_values_preserved": True, "resplit": False,
        "encoding_or_scaling_applied": False, "new_trials": 0,
        "historical_test_notice": "Already public/inspected; not for current tuning/scoring and not the sealed final test.",
        "sealed_final_inputs_accessed": False,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/v1")
    parser.add_argument("--export-dir", type=Path, help="New output directory for raw fixed-split CSV views")
    args = parser.parse_args(argv)
    if args.export_dir is not None:
        result = export_splits(args.export_dir, data_dir=args.data_dir)
        summary = {"status": "verified_split_export", "files": result["files"],
                   "source_package_sha256": result["source_package_sha256"], "new_trials": 0,
                   "sealed_final_inputs_accessed": False}
    else:
        data = load_development_data(args.data_dir)
        summary = {"status": "verified_development_data", "raw_features": data["feature_names"],
                   "partitions": {split: {"rows": len(data[split]["y"]),
                                          "groups": len(set(data[split]["groups"])),
                                          "label_dtype": str(data[split]["y"].dtype)}
                                  for split in ("train", "validation")},
                   "train_cv_folds": len(data["cv"]), "historical_test_returned": False,
                   "classifier_fits": 0}
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
