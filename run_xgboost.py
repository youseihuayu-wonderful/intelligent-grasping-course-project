"""New maintainer handoff-repair run of Ben PR3; TRAIN fitting, validation scoring only."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import baseline
import evaluation_submission

ROOT = Path(__file__).resolve().parent
SEED = 5644
FEATURES = list(baseline.FEATURES)
PARAM_GRID = {
    "clf__learning_rate": [0.03, 0.1],
    "clf__max_depth": [3, 5, 8],
    "clf__min_child_weight": [1, 5],
}
BASELINE = {"clf__learning_rate": 0.03, "clf__max_depth": 3, "clf__min_child_weight": 1}
FIXED_PARAMS = {
    "objective": "binary:logistic", "eval_metric": "logloss",
    "tree_method": "hist", "device": "cpu", "n_estimators": 300,
    "subsample": 1.0, "colsample_bytree": 1.0,
    "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0, "scale_pos_weight": 1.0,
    "random_state": SEED, "n_jobs": 1,
}
REVIEWED_VERSIONS = {
    "python": "3.12.12", "numpy": "2.5.0", "pandas": "3.0.0",
    "scikit-learn": "1.9.1", "xgboost": "3.2.0", "joblib": "1.6.0",
    "scipy": "1.18.1",
    "cloudpickle": "3.1.3", "narwhals": "2.31.0",
    "python-dateutil": "4.0.0", "threadpoolctl": "3.8.0", "tzdata": "2026.6",
}
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)


def make_pipeline(**xgb_params):
    """Accept raw allowed feature dictionaries at both fit and prediction time."""
    return Pipeline([
        ("vec", DictVectorizer(sparse=False)),
        ("clf", XGBClassifier(**FIXED_PARAMS, **xgb_params)),
    ])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, default=json_default)
        stream.write("\n")


def run(output):
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Refusing existing output: {output}")
    protected = [ROOT / name for name in ("data", "protocols", "provenance", "records")]
    protected.extend(path for path in (ROOT / "results").iterdir() if path.is_dir())
    for directory in protected:
        if output.resolve() == directory.resolve() or directory.resolve() in output.resolve().parents:
            raise ValueError(f"Refusing protected output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    print(f"New maintainer handoff-repair run: {started_at}", flush=True)
    print(f"Output: {output}", flush=True)
    try:
        versions = {"python": platform.python_version(),
                    **{name: importlib.metadata.version(name)
                       for name in REVIEWED_VERSIONS if name != "python"}}
        environment = {
            "versions": versions, "executable": sys.executable,
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
            "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
            "command": shlex.join([sys.executable, *sys.argv]),
            "console_capture": "Run with unbuffered Python and redirect stdout and stderr to a new log; retain failed attempts.",
        }
        write_json(output / "environment.json", environment)
        if versions != REVIEWED_VERSIONS:
            raise ValueError(f"Reviewed runtime required: {REVIEWED_VERSIONS}; found: {versions}")
        if any(os.environ.get(name) != "1" for name in THREAD_VARIABLES):
            raise ValueError("Set all five declared BLAS/OpenMP thread variables to 1 before launch")

        plan_path = ROOT / "protocols/model_training_v1.json"
        plan = json.loads(plan_path.read_text())
        route = next(item for item in plan["routes"] if item["model_id"] == "xgboost")
        if (route["fixed_parameters"] != FIXED_PARAMS
                or {f"clf__{key}": value for key, value in route["parameter_grid"].items()} != PARAM_GRID):
            raise ValueError("XGBoost source differs from the frozen shared plan")
        package = baseline.load_dataset(ROOT / "data/v1")
        # Retain Ben's pandas numeric parsing, then project to dictionaries BEFORE
        # GridSearchCV. No entry-script callable is retained in either artifact.
        frame = pd.read_csv(ROOT / "data/v1/dataset.csv")
        if not np.array_equal(frame["row_index"].to_numpy(), frame.index.to_numpy()):
            raise ValueError("Frozen CSV positions must equal global row_index")
        train_frame = frame.loc[frame["split"] == "train"]
        validation_frame = frame.loc[frame["split"] == "validation"]
        if len(train_frame) != 2560 or len(validation_frame) != 640:
            raise ValueError("Unexpected TRAIN/validation row count")
        x_train = train_frame[FEATURES].to_dict("records")
        y_train = train_frame["success"].to_numpy()
        x_validation = validation_frame[FEATURES].to_dict("records")
        validation_rows = [row for row in package["rows"] if row["split"] == "validation"]
        folds = package["cv"]

        source_files = [
            Path(__file__), Path(baseline.__file__), Path(evaluation_submission.__file__),
            ROOT / "evaluation_statistics.py",
            ROOT / "requirements-xgboost-handoff.txt",
            ROOT / "provenance/handoff_repair_v1/ben/provenance/ben_pr3_8471464/run_xgboost.py",
            ROOT / "provenance/handoff_repair_v1/ben/provenance/ben_pr3_8471464/source_identity.json",
            plan_path,
        ]
        snapshots = output / "source"
        snapshots.mkdir()
        identities = {}
        for path in source_files:
            relative = path.resolve().relative_to(ROOT)
            target = snapshots / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            identities[relative.as_posix()] = digest(path)
        source = {
            "run_kind": "new_maintainer_handoff_repair",
            "upstream": {"pull_request": 3, "revision": "8471464",
                         "shared_main_revision": "c79050c"},
            "original_producer_environment": "not supplied; not inferred from this repair runtime",
            "local_change_disclosure": "Maintainer repair, not an original Ben producer run or committed upstream revision.",
            "sha256": identities,
            "helper_sha256": {name: identities[name] for name in ("baseline.py", "evaluation_submission.py")},
        }
        run_config = {
            "started_at_utc": started_at, "source": source,
            "code_sha256": digest(Path(__file__)), "audit": package["audit"],
            "plan": {"path": "protocols/model_training_v1.json", "sha256": digest(plan_path)},
            "environment": environment, "parameter_grid": PARAM_GRID,
            "fixed_parameters": FIXED_PARAMS, "seed": SEED,
            "fold_sizes": [{"train": len(train), "validation": len(valid)} for train, valid in folds],
            "selection_rule": "Minimum unweighted mean frozen TRAIN-CV log loss; exact ties choose lowest candidate index.",
            "development_history": [
                "Validation was inspected in upstream/review history. This run is development evidence.",
                "Repair changes serialization and delivery only; no validation-informed parameter selection.",
                "All original workspace records remain unchanged; this fresh output contains a new actual run.",
            ],
        }
        write_json(output / "run_config.json", run_config)
        print(json.dumps(run_config, indent=2), flush=True)
        print("Frozen TRAIN-CV fold sizes:", run_config["fold_sizes"], flush=True)
        search = GridSearchCV(
            make_pipeline(), PARAM_GRID, scoring="neg_log_loss", cv=folds,
            n_jobs=1, refit=True, error_score="raise", return_train_score=False, verbose=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            search_start = time.perf_counter()
            search.fit(x_train, y_train)
            search_seconds = time.perf_counter() - search_start
            results = search.cv_results_
            if not all(np.isfinite(results[f"split{k}_test_score"]).all() for k in range(3)):
                raise ValueError("Nonfinite TRAIN-CV scores")
            if len(results["params"]) != 12 or results["params"][0] != BASELINE:
                raise ValueError("Unexpected fixed grid cardinality/order")
            selected_index = int(search.best_index_)
            if selected_index != int(np.argmin(-results["mean_test_score"])):
                raise ValueError("Selection violates frozen mean-loss/tie rule")
            baseline_model = make_pipeline(learning_rate=0.03, max_depth=3, min_child_weight=1)
            baseline_start = time.perf_counter()
            baseline_model.fit(x_train, y_train)
            baseline_seconds = time.perf_counter() - baseline_start
            cv_records = [
                {
                    "candidate_index": i, "parameters": parameters, "eligible": True,
                    "status": "completed", "cv_log_loss": float(-results["mean_test_score"][i]),
                    "folds": [{"fold": k, "status": "completed",
                               "log_loss": float(-results[f"split{k}_test_score"][i])}
                              for k in range(3)],
                    "mean_fit_seconds": float(results["mean_fit_time"][i]),
                    "std_fit_seconds": float(results["std_fit_time"][i]),
                    "mean_score_seconds": float(results["mean_score_time"][i]),
                }
                for i, parameters in enumerate(results["params"])
            ]
            write_json(output / "xgb_cv_results.json", {"candidates": cv_records, "raw_grid_search_cv": results})
            pd.DataFrame(results).assign(
                candidate_index=np.arange(12), cv_log_loss=-results["mean_test_score"],
                **{f"fold{k}_log_loss": -results[f"split{k}_test_score"] for k in range(3)},
            ).to_csv(output / "xgb_cv_results.csv", index=False)
            print(json.dumps(cv_records, indent=2), flush=True)
            print("Selected candidate:", selected_index, search.best_params_, flush=True)
            timing = {
                "search_and_selected_refit_seconds": search_seconds,
                "selected_refit_seconds": float(search.refit_time_),
                "search_excluding_selected_refit_seconds": search_seconds - float(search.refit_time_),
                "baseline_refit_seconds": baseline_seconds,
            }
            for name, model, index in (
                ("xgb_baseline", baseline_model, 0),
                ("xgb_selected", search.best_estimator_, selected_index),
            ):
                prediction_start = time.perf_counter()
                positive_column = list(model.classes_).index(1)
                probabilities = np.asarray(model.predict_proba(x_validation)[:, positive_column], dtype=float)
                metrics = baseline.validation_metrics(validation_rows, probabilities)
                prediction_seconds = time.perf_counter() - prediction_start
                prediction_path = output / f"val_predictions_{name}.csv"
                with prediction_path.open("x", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=evaluation_submission.FIELDS)
                    writer.writeheader()
                    for row, probability in zip(validation_rows, probabilities, strict=True):
                        writer.writerow({
                            **{key: row[key] for key in evaluation_submission.FIELDS[:5]},
                            "p_success": float(probability),
                            "predicted_success": int(probability >= 0.5),
                        })
                artifact_path = output / f"{name}.joblib"
                joblib.dump(model, artifact_path)
                report = {
                    "model": name,
                    "protocol": {
                        "fit_partition": "train", "score_partition": "validation",
                        "features": FEATURES, "decision_threshold": 0.5, "seed": SEED,
                        "selection": (run_config["selection_rule"] if name == "xgb_selected"
                                      else "Fixed predeclared baseline candidate 0; separate TRAIN refit."),
                    },
                    "audit": package["audit"], "code_sha256": run_config["code_sha256"],
                    "versions": versions, "source": source, "plan": run_config["plan"],
                    "environment": environment, "selection": {
                        "candidate_index": index, "parameters": results["params"][index],
                        "mean_cv_log_loss": cv_records[index]["cv_log_loss"],
                        "search_selected_candidate_index": selected_index,
                    },
                    "cv_results": cv_records, "validation": metrics,
                    "fit_counts": {"attempted_candidates": 12, "eligible_candidates": 12,
                                   "completed_candidates": 12, "completed_fold_fits": 36,
                                   "selected_train_refits": 1, "baseline_train_refits": 1},
                    "timing": {**timing, "validation_prediction_and_metrics_seconds": prediction_seconds},
                    "warnings": [], "failures": [],
                    "development_history": run_config["development_history"],
                    "artifacts": {
                        "model": {"path": artifact_path.name, "sha256": digest(artifact_path)},
                        "predictions": {"path": prediction_path.name, "sha256": digest(prediction_path)},
                    },
                }
                write_json(output / f"report_{name}.json", report)
                print(name, json.dumps(metrics), flush=True)
        write_json(output / "run_completed.json", {
            "status": "completed", "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_elapsed_seconds": time.perf_counter() - started,
            "timing": timing, "selected_candidate_index": selected_index,
        })
    except BaseException as error:
        write_json(output / "run_failed.json", {
            "status": "failed", "started_at_utc": started_at,
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            "exception_type": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc(),
        })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory; never overwrite")
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
