"""Execute the predeclared LASSO-selector + L2 Logistic route on frozen v1."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info

from baseline import FEATURES, feature_dict, load_dataset, sha256, validation_metrics
from evaluate_models import FIELDS, new_output, save_csv, save_json
from lasso_features import LassoSelector, NoSelectedFeaturesError

ROOT = Path(__file__).resolve().parent
PLAN_SHA256 = "a6f61ea220a0742922f8a58d16b8c9e9357a7319a286d3b34066298107145156"


def load_plan(path):
    content = Path(path).read_bytes()
    if sha256(content) != PLAN_SHA256:
        raise ValueError("Training plan differs from the predeclared v1 bytes")
    plan = json.loads(content)
    route = next(route for route in plan["routes"] if route["model_id"] == "lasso_logistic")
    return plan, route


def make_pipeline(route, parameters):
    return Pipeline([
        ("vectorizer", DictVectorizer(sparse=False)),
        ("scaler", StandardScaler()),
        ("selector", LassoSelector(alpha=parameters["alpha"],
            coefficient_threshold=route["selector"]["coefficient_threshold"],
            lasso_parameters=route["selector"]["fixed_parameters"])),
        ("logistic", LogisticRegression(C=parameters["C"], **route["fixed_parameters"]))])


def selection_record(model):
    selector = model.named_steps["selector"]
    names = model.named_steps["vectorizer"].get_feature_names_out()
    mask = selector.get_support()
    return {"encoded_count": len(names), "selected_count": int(mask.sum()),
            "selected_names": names[mask].tolist(),
            "lasso_intercept": float(selector.estimator_.intercept_),
            "lasso_iterations": int(selector.estimator_.n_iter_),
            "lasso_dual_gap": float(selector.estimator_.dual_gap_),
            "coefficients": [{"name": str(name), "raw_feature": str(name).split("=", 1)[0],
                              "lasso_coefficient": float(coefficient), "selected": bool(selected)}
                             for name, coefficient, selected in
                             zip(names, selector.estimator_.coef_, mask, strict=True)]}


def success_probabilities(model, features):
    classes = list(model.classes_)
    if set(classes) != {0, 1} or len(classes) != 2:
        raise ValueError("Expected both binary classes in fitted classifier")
    probabilities = np.asarray(model.predict_proba(features)[:, classes.index(1)], dtype=np.float64)
    if (probabilities.shape != (len(features),) or not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()):
        raise ValueError("Invalid class-1 probabilities")
    return probabilities


def fit_fold(features, labels, train_ids, score_ids, route, parameters):
    """Fit a fresh whole pipeline without accessing the outer validation partition."""
    model = make_pipeline(route, parameters)
    started = time.perf_counter()
    try:
        model.fit([features[i] for i in train_ids], labels[train_ids])
    except NoSelectedFeaturesError:
        return {"status": "ineligible_zero_features", "log_loss": None,
                "elapsed_s": time.perf_counter() - started, "selection": selection_record(model)}
    probabilities = success_probabilities(model, [features[i] for i in score_ids])
    loss = float(log_loss(labels[score_ids], probabilities, labels=[0, 1]))
    if not np.isfinite(loss):
        raise ValueError("Nonfinite fold log loss")
    return {"status": "completed", "log_loss": loss,
            "elapsed_s": time.perf_counter() - started, "selection": selection_record(model)}


def choose_candidate(records):
    eligible = [record for record in records if record["eligible"]]
    if not eligible:
        raise ValueError("No eligible LASSO candidate; no model or fallback was produced")
    if any(not np.isfinite(record["mean_cv_log_loss"]) for record in eligible):
        raise ValueError("Nonfinite eligible-candidate score")
    return min(eligible, key=lambda record: (record["mean_cv_log_loss"], record["candidate_index"]))


def search_candidates(features, labels, folds, route, progress):
    records = []
    for index, parameters in enumerate(ParameterGrid(route["parameter_grid"])):
        record = {"candidate_index": index, "parameters": parameters, "folds": []}
        for fold, (train_ids, score_ids) in enumerate(folds):
            try:
                result = fit_fold(features, labels, train_ids, score_ids, route, parameters)
            except Exception as error:
                progress.write(json.dumps({"candidate_index": index, "parameters": parameters,
                    "fold": fold, "status": "failed", "error_type": type(error).__name__,
                    "error": str(error)}, allow_nan=False) + "\n")
                progress.flush()
                raise
            result["fold"] = fold
            record["folds"].append(result)
            progress.write(json.dumps({"candidate_index": index, "parameters": parameters,
                                       **result}, allow_nan=False) + "\n")
            progress.flush()
        record["eligible"] = all(fold["status"] == "completed" for fold in record["folds"])
        record["mean_cv_log_loss"] = (float(np.mean([fold["log_loss"] for fold in record["folds"]]))
                                      if record["eligible"] else None)
        records.append(record)
        print(json.dumps({"candidate_index": index, "parameters": parameters,
                          "eligible": record["eligible"], "mean_cv_log_loss": record["mean_cv_log_loss"]}), flush=True)
    return records


def feature_summary(model, winning_record):
    final = selection_record(model)
    counts = Counter(name for fold in winning_record["folds"] for name in fold["selection"]["selected_names"])
    logistic_coefficients = dict(zip(final["selected_names"], model.named_steps["logistic"].coef_[0], strict=True))
    for item in final["coefficients"]:
        item["selected_cv_folds"] = counts[item["name"]]
        item["cv_fold_selection_fraction"] = counts[item["name"]] / 3
        item["logistic_coefficient"] = (float(logistic_coefficients[item["name"]]) if item["selected"] else None)
    selected_raw = {item["raw_feature"] for item in final["coefficients"] if item["selected"]}
    final.update(raw_features=list(FEATURES), selected_raw_features=[name for name in FEATURES if name in selected_raw],
                 raw_feature_selected_if_any_encoded_column_retained=True,
                 stability_scope="Three overlapping training folds at the selected hyperparameters, not independent repeats or causal importance")
    return final


def run_training(package, output, plan_path):
    output = new_output(output)
    plan, route = load_plan(plan_path)
    train = [row for row in package["rows"] if row["split"] == "train"]
    validation = [row for row in package["rows"] if row["split"] == "validation"]
    if (len(train) != plan["data"]["fit_rows"] or len(validation) != plan["data"]["score_rows"]
            or len(package["cv"]) != 3):
        raise ValueError("Run does not match frozen partition/fold counts")
    features = [feature_dict(row) for row in train]
    labels = np.asarray([int(row["success"]) for row in train])
    source_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_paths = ("train_lasso.py", "lasso_features.py", "baseline.py", "evaluate_models.py",
                    "evaluation_submission.py", "evaluation_uncertainty.py", "pyproject.toml", "uv.lock")
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}
    config = {"source_revision": source_revision, "source_sha256": {name: sha256((ROOT/name).read_bytes()) for name in source_paths},
              "training_plan_sha256": sha256(Path(plan_path).read_bytes()), "route": route,
              "argv": sys.argv, "working_directory": str(Path.cwd()), "versions": versions,
              "hardware": {"platform": platform.platform(), "machine": platform.machine(), "logical_cpus": os.cpu_count()},
              "thread_environment": {key: os.environ.get(key) for key in
                  ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
              "threadpools": threadpool_info(), "audit": package["audit"],
              "assistance": "Implemented and executed with the coding assistant at the user's request; reference implementation, not an independently authored student submission."}
    output.mkdir(parents=True, exist_ok=False)
    save_json(output/"run_config.json", config)
    save_json(output/"cv_folds.json", [{"fold": fold,
        "train_global_row_indices": [int(train[i]["row_index"]) for i in a],
        "score_global_row_indices": [int(train[i]["row_index"]) for i in b]}
        for fold, (a, b) in enumerate(package["cv"])])
    started = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            with (output/"cv_progress.jsonl").open("x") as progress:
                records = search_candidates(features, labels, package["cv"], route, progress)
            cv_seconds = time.perf_counter() - started
            save_json(output/"cv_results.json", records)
            best = choose_candidate(records)
            model = make_pipeline(route, best["parameters"])
            refit_started = time.perf_counter()
            model.fit(features, labels)
            refit_seconds = time.perf_counter() - refit_started
            selected = feature_summary(model, best)
            x_validation = [feature_dict(row) for row in validation]
            prediction_started = time.perf_counter()
            probabilities = success_probabilities(model, x_validation)
            prediction_seconds = time.perf_counter() - prediction_started
            metrics = validation_metrics(validation, probabilities)
            joblib.dump(model, output/"model.joblib")
            artifact_bytes = (output/"model.joblib").read_bytes()
            # Producer self-replay of the artifact just created here, never an arbitrary supplied pickle.
            replay = success_probabilities(joblib.load(io.BytesIO(artifact_bytes)), x_validation)
            difference = float(np.max(np.abs(probabilities - replay)))
            if difference > 1e-12:
                raise ValueError("Saved model does not reproduce validation predictions")
        save_json(output/"feature_selection.json", selected)
        save_csv(output/"feature_selection.csv", selected["coefficients"],
                 ("name", "raw_feature", "lasso_coefficient", "selected", "selected_cv_folds", "cv_fold_selection_fraction", "logistic_coefficient"))
        save_csv(output/"validation_predictions.csv", [
            {**{key: row[key] for key in FIELDS[:5]}, "p_success": float(p), "predicted_success": int(p >= 0.5)}
            for row, p in zip(validation, probabilities, strict=True)], FIELDS)
        save_csv(output/"cv_results.csv", [
            {"candidate_index": record["candidate_index"], **record["parameters"], "eligible": record["eligible"],
             "mean_cv_log_loss": record["mean_cv_log_loss"],
             **{f"fold_{fold['fold']}_log_loss": fold["log_loss"] for fold in record["folds"]},
             **{f"fold_{fold['fold']}_selected": fold["selection"]["selected_count"] for fold in record["folds"]}}
            for record in records], ("candidate_index", "C", "alpha", "eligible", "mean_cv_log_loss",
                "fold_0_log_loss", "fold_1_log_loss", "fold_2_log_loss", "fold_0_selected", "fold_1_selected", "fold_2_selected"))
        report = {"status": "completed", "model_id": "lasso_logistic", "method": route["method"],
            "protocol": {"fit_partition": "train", "score_partition": "validation", "features": list(FEATURES),
                "decision_threshold": 0.5, "seed": plan["common_training"]["seed"],
                "selection": "minimum mean TRAIN-CV log loss over the fixed 12 candidates; fold-local encoding/scaling/LASSO; exact ties use lowest candidate index"},
            "audit": package["audit"], "code_sha256": config["source_sha256"]["train_lasso.py"],
            "versions": versions, "selection": {**best["parameters"], "candidate_index": best["candidate_index"],
                "mean_cv_log_loss": best["mean_cv_log_loss"]}, "cv_results": records,
            "training": {"source_revision": source_revision, "source_sha256": config["source_sha256"],
                "plan_sha256": config["training_plan_sha256"], "candidate_count": len(records),
                "eligible_candidates": sum(record["eligible"] for record in records),
                "fold_pipeline_fit_attempts": sum(len(record["folds"]) for record in records), "selected_pipeline_refits": 1,
                "elapsed_cv_s": cv_seconds, "elapsed_refit_s": refit_seconds, "elapsed_validation_predict_s": prediction_seconds},
            "features": selected, "validation": metrics,
            "producer_self_replay": {"model_sha256": sha256(artifact_bytes), "validation_rows": len(validation),
                "max_probability_absolute_difference": difference, "tolerance": 1e-12,
                "scope": "Producer replay, not an independent training audit"},
            "limitations": ["Development validation only; historical test and private final not scored.",
                "LASSO screens standardized main effects; no explicit interactions or learning curves in this run.",
                "Three-fold selection frequency is descriptive; zeros do not establish physical irrelevance.",
                "Old Logistic reference has three C candidates, versus twelve joint candidates here; not an equal-budget superiority claim.",
                config["assistance"]]}
        save_json(output/"report.json", report)
        summary = ["# LASSO feature selection + Logistic Regression", "",
            "Actual frozen-v1 TRAIN fitting and development-validation evaluation; not final-test or robot execution results.", "",
            f"Selected alpha={best['parameters']['alpha']}, C={best['parameters']['C']}; {selected['selected_count']}/{selected['encoded_count']} encoded columns retained.", "",
            f"Raw predictors represented: {', '.join(selected['selected_raw_features'])}.", "",
            "| Metric | Validation value |", "| --- | ---: |"]
        summary += [f"| {key} | {metrics[key]:.8f} |" for key in ("log_loss", "brier", "roc_auc", "balanced_accuracy", "failure_recall")]
        summary += ["", "Full coefficients, per-fold selection and source identities are in feature_selection.csv, cv_results.json and run_config.json.",
                    "", "LASSO coefficients are screening coefficients, not success probabilities or causal importance. The fitted Logistic supplies p_success.",
                    "", config["assistance"], ""]
        (output/"summary.md").write_text("\n".join(summary))
        save_json(output/"artifact_hashes.json", {path.name: sha256(path.read_bytes()) for path in sorted(output.iterdir()) if path.is_file()})
        print(json.dumps({"status": "completed", "output": str(output), "selection": report["selection"],
            "encoded_features_retained": selected["selected_count"], "validation": metrics,
            "producer_self_replay": report["producer_self_replay"]}, indent=2), flush=True)
        return report
    except Exception as error:
        save_json(output/"failure.json", {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "traceback": traceback.format_exc(), "elapsed_s": time.perf_counter()-started,
            "scope": "Partial evidence retained; this is not a completed model"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data/v1")
    parser.add_argument("--plan", type=Path, default=ROOT/"protocols/model_training_v1.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = new_output(args.output)
    if output.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("Output cannot be inside the input data package")
    run_training(load_dataset(args.data_dir), output, args.plan)


if __name__ == "__main__":
    main()
