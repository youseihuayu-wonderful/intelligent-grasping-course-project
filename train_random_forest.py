"""Fit two TRAIN-CV-selected, full-input Random Forest reference routes on frozen v1."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_info

from baseline import FEATURES, feature_dict, load_dataset, sha256, validation_metrics
from evaluate_models import FIELDS, new_output, save_csv, save_json
from train_lasso import success_probabilities

ROOT = Path(__file__).resolve().parent
BASE_PLAN_SHA256 = "a6f61ea220a0742922f8a58d16b8c9e9357a7319a286d3b34066298107145156"
PLAN_SHA256 = "3cc99c91cde7e355d19efdbab12f4cebc483084e6e1773eb0a0ef77d1b3cf627"
ROUTE_OBJECTIVES = {"random_forest": "log_loss", "random_forest_accuracy": "accuracy"}


def load_plan(path, base_path=ROOT / "protocols/model_training_v1.json"):
    content, base_content = Path(path).read_bytes(), Path(base_path).read_bytes()
    if sha256(content) != PLAN_SHA256 or sha256(base_content) != BASE_PLAN_SHA256:
        raise ValueError("Training plans differ from the frozen v2/base-v1 bytes")
    plan, base = json.loads(content), json.loads(base_content)
    if plan["base_plan_sha256"] != BASE_PLAN_SHA256:
        raise ValueError("Exploratory plan does not pin the expected base plan")
    route = next(item for item in base["routes"] if item["model_id"] == "random_forest")
    return plan, base, route


def make_pipeline(route, parameters):
    return Pipeline([
        ("vectorizer", DictVectorizer(sparse=False)),
        ("forest", RandomForestClassifier(**route["fixed_parameters"], **parameters))])


def journal_event(progress, event):
    progress.write(json.dumps(event, allow_nan=False) + "\n")
    progress.flush()


def feature_summary(model):
    names = model.named_steps["vectorizer"].get_feature_names_out().tolist()
    represented = {name.split("=", 1)[0] for name in names}
    return {"raw_features": list(FEATURES), "raw_count": len(represented),
            "represented_raw_features": [name for name in FEATURES if name in represented],
            "encoded_names": names, "encoded_count": len(names),
            "scaling": "none", "feature_selection": "none; all 11 allowed raw inputs"}


def complexity_summary(model):
    forest = model.named_steps["forest"]
    depths = [tree.tree_.max_depth for tree in forest.estimators_]
    nodes = [tree.tree_.node_count for tree in forest.estimators_]
    leaves = [tree.get_n_leaves() for tree in forest.estimators_]
    return {"tree_count": len(forest.estimators_), "total_nodes": int(sum(nodes)),
            "total_leaves": int(sum(leaves)), "maximum_tree_depth": int(max(depths)),
            "mean_tree_depth": float(np.mean(depths)), "nodes_per_tree": nodes,
            "leaves_per_tree": [int(value) for value in leaves], "depth_per_tree": depths}


def fit_fold(features, labels, train_ids, score_ids, route, parameters):
    """Fit a fresh fold-local encoder/forest; score probability-threshold predictions."""
    model = make_pipeline(route, parameters)
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.simplefilter("error", RuntimeWarning)
        model.fit([features[i] for i in train_ids], labels[train_ids])
        fit_seconds = time.perf_counter() - started
        prediction_started = time.perf_counter()
        probabilities = success_probabilities(model, [features[i] for i in score_ids])
        loss = float(log_loss(labels[score_ids], probabilities, labels=[0, 1]))
        accuracy = float(accuracy_score(labels[score_ids], probabilities >= 0.5))
    if not np.isfinite([loss, accuracy]).all():
        raise ValueError("Nonfinite held-out fold score")
    return {"status": "completed", "log_loss": loss, "accuracy": accuracy,
            "elapsed_fit_s": fit_seconds,
            "elapsed_predict_and_score_s": time.perf_counter() - prediction_started,
            "elapsed_s": time.perf_counter() - started, "features": feature_summary(model)}


def search_candidates(features, labels, folds, route, progress):
    """Search TRAIN-only inputs. Validation data is deliberately absent from this API."""
    records = []
    for index, parameters in enumerate(ParameterGrid(route["parameter_grid"])):
        record = {"candidate_index": index, "parameters": parameters, "folds": []}
        for fold, (train_ids, score_ids) in enumerate(folds):
            try:
                result = fit_fold(features, labels, train_ids, score_ids, route, parameters)
            except Exception as error:
                journal_event(progress, {"event": "fold", "candidate_index": index,
                    "parameters": parameters, "fold": fold, "status": "failed",
                    "error_type": type(error).__name__, "error": str(error)})
                raise
            result["fold"] = fold
            record["folds"].append(result)
            journal_event(progress, {"event": "fold", "candidate_index": index,
                                    "parameters": parameters, **result})
        record["mean_cv_log_loss"] = float(np.mean([item["log_loss"] for item in record["folds"]]))
        record["mean_cv_accuracy"] = float(np.mean([item["accuracy"] for item in record["folds"]]))
        records.append(record)
        journal_event(progress, {"event": "candidate", **record})
        print(json.dumps({key: value for key, value in record.items() if key != "folds"}), flush=True)
    return records


def choose_candidate(records, objective):
    if objective not in ("log_loss", "accuracy"):
        raise ValueError("Unknown TRAIN-CV objective")
    if not records or any(not np.isfinite(item[f"mean_cv_{objective}"]) for item in records):
        raise ValueError("Selection requires finite completed candidate scores")
    direction = 1 if objective == "log_loss" else -1
    return min(records, key=lambda item: (direction * item[f"mean_cv_{objective}"], item["candidate_index"]))


def frozen_fold_evidence(train, folds):
    """Assert complete TRAIN/group containment and save exact global identities."""
    if len(folds) != 3:
        raise ValueError("Expected the three frozen TRAIN folds")
    universe, seen, evidence = set(range(len(train))), Counter(), []
    for fold, (fit_ids, held_ids) in enumerate(folds):
        fit_set, held_set = set(fit_ids), set(held_ids)
        if (len(fit_set) != len(fit_ids) or len(held_set) != len(held_ids)
                or fit_set & held_set or fit_set | held_set != universe):
            raise ValueError("Fold rows overlap or do not cover TRAIN")
        fit_groups = {train[i]["group_id"] for i in fit_ids}
        held_groups = {train[i]["group_id"] for i in held_ids}
        if fit_groups & held_groups:
            raise ValueError("Condition group crosses TRAIN fold sides")
        if any({int(train[i]["success"]) for i in ids} != {0, 1} for ids in (fit_ids, held_ids)):
            raise ValueError("Both classes must occur on both fold sides")
        seen.update(held_ids)
        evidence.append({"fold": fold, "split": "train", "index_space": "global dataset row_index",
            "fit_train_local_indices": list(fit_ids), "score_train_local_indices": list(held_ids),
            "fit_global_row_indices": [int(train[i]["row_index"]) for i in fit_ids],
            "score_global_row_indices": [int(train[i]["row_index"]) for i in held_ids],
            "fit_trial_ids": [train[i]["trial_id"] for i in fit_ids],
            "score_trial_ids": [train[i]["trial_id"] for i in held_ids],
            "fit_group_ids": sorted(fit_groups), "score_group_ids": sorted(held_groups)})
    if set(seen) != universe or any(count != 1 for count in seen.values()):
        raise ValueError("Every TRAIN row must be held out exactly once")
    return evidence


def refit_winners(winners, features, labels, route, progress):
    """Refit each distinct candidate once; two objectives can share the same fit."""
    fitted = {}
    for model_id, winner in winners.items():
        index = winner["candidate_index"]
        if index in fitted:
            fitted[index]["shared_by_model_ids"].append(model_id)
            journal_event(progress, {"event": "refit_reused", "model_id": model_id,
                                    "candidate_index": index, "status": "completed"})
            continue
        started = time.perf_counter()
        try:
            model = make_pipeline(route, winner["parameters"])
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                warnings.simplefilter("error", RuntimeWarning)
                model.fit(features, labels)
            fitted[index] = {"model": model, "elapsed_refit_s": time.perf_counter() - started,
                             "shared_by_model_ids": [model_id]}
        except Exception as error:
            journal_event(progress, {"event": "refit", "model_id": model_id,
                "candidate_index": index, "status": "failed", "error_type": type(error).__name__,
                "error": str(error), "elapsed_s": time.perf_counter() - started})
            raise
        journal_event(progress, {"event": "refit", "model_id": model_id,
            "candidate_index": index, "status": "completed",
            "elapsed_s": fitted[index]["elapsed_refit_s"]})
    return fitted


def run_configuration(package, plan_path, route):
    source_paths = ("train_random_forest.py", "train_lasso.py", "lasso_features.py", "baseline.py",
                    "evaluate_models.py", "evaluation_submission.py", "evaluation_uncertainty.py",
                    "pyproject.toml", "uv.lock")
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}
    return {"source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in source_paths},
        "training_plan_sha256": sha256(Path(plan_path).read_bytes()), "base_training_plan_sha256": BASE_PLAN_SHA256,
        "route": route, "argv": list(sys.argv), "command": shlex.join([sys.executable, *sys.argv]),
        "working_directory": str(Path.cwd()), "versions": versions,
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "logical_cpus": os.cpu_count()},
        "thread_environment": {key: os.environ.get(key) for key in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "threadpools": threadpool_info(), "estimator_jobs": 1, "search_jobs": 1, "audit": package["audit"],
        "assistance": "Assistant-produced reference experiments at the user's request, not independently authored student submissions."}


def save_route(output, model_id, winner, fitted, records, validation, config, cv_seconds, distinct_refits):
    directory = output / "models" / model_id
    directory.mkdir(parents=True, exist_ok=False)
    model, probabilities = fitted["model"], fitted["probabilities"]
    joblib.dump(model, directory / "model.joblib")
    artifact_bytes = (directory / "model.joblib").read_bytes()
    # Replay only the trusted artifact just created by this producer.
    replay_started = time.perf_counter()
    replay = success_probabilities(joblib.load(io.BytesIO(artifact_bytes)), fitted["validation_features"])
    difference = float(np.max(np.abs(probabilities - replay)))
    if difference > 1e-12:
        raise ValueError("Saved forest does not reproduce validation probabilities")
    save_csv(directory / "validation_predictions.csv", [
        {**{key: row[key] for key in FIELDS[:5]}, "p_success": float(probability),
         "predicted_success": int(probability >= 0.5)}
        for row, probability in zip(validation, probabilities, strict=True)], FIELDS)
    objective = ROUTE_OBJECTIVES[model_id]
    selection_description = ("minimum mean TRAIN-CV log loss" if objective == "log_loss"
                             else "maximum mean TRAIN-CV probability-threshold accuracy")
    report = {"status": "completed", "model_id": model_id, "method": config["route"]["method"],
        "protocol": {"fit_partition": "train", "score_partition": "validation", "features": list(FEATURES),
            "decision_threshold": 0.5, "threshold_tie_class": 1, "probability_class": 1, "seed": 5644,
            "selection": selection_description + "; fixed 12 candidates and three frozen grouped folds; exact ties lowest candidate index"},
        "audit": config["audit"], "code_sha256": config["source_sha256"]["train_random_forest.py"],
        "versions": config["versions"],
        "selection": {**winner["parameters"], "candidate_index": winner["candidate_index"],
            "objective": objective, "mean_cv_log_loss": winner["mean_cv_log_loss"],
            "mean_cv_accuracy": winner["mean_cv_accuracy"]},
        "cv_results": records, "features": feature_summary(model), "complexity": complexity_summary(model),
        "training": {"source_revision": config["source_revision"], "source_sha256": config["source_sha256"],
            "training_plan_sha256": config["training_plan_sha256"], "base_training_plan_sha256": BASE_PLAN_SHA256,
            "candidate_count": len(records), "fold_pipeline_fit_attempts": sum(len(item["folds"]) for item in records),
            "distinct_selected_pipeline_refits": distinct_refits, "shared_fit": len(fitted["shared_by_model_ids"]) > 1,
            "shared_by_model_ids": fitted["shared_by_model_ids"], "fit_partition": "train",
            "elapsed_cv_s": cv_seconds, "elapsed_refit_s": fitted["elapsed_refit_s"],
            "elapsed_validation_predict_s": fitted["elapsed_validation_predict_s"]},
        "validation": fitted["validation_metrics"], "validation_accuracy": fitted["validation_accuracy"],
        "producer_self_replay": {"model_sha256": sha256(artifact_bytes), "validation_rows": len(validation),
            "max_probability_absolute_difference": difference, "tolerance": 1e-12,
            "elapsed_s": time.perf_counter() - replay_started, "scope": "Producer self-replay, not independent training verification"},
        "run_configuration": config,
        "limitations": ["Best by the declared finite TRAIN-CV criterion, not a global accuracy maximum.",
            "Validation is development evidence; only the CV-selected winners were scored.",
            "Historical test, private final, and pilot were not scored or used for selection.",
            "No robot speedup, causal interpretation, or independent final confirmation is established.", config["assistance"]]}
    save_json(directory / "report.json", report)
    return report


def run_training(package, output, plan_path=ROOT / "protocols/sparse_rf_exploration_v2.json"):
    output = new_output(output)
    output.mkdir(parents=True, exist_ok=False)
    started, phase = time.perf_counter(), "plan_and_input_validation"
    try:
        plan, base, route = load_plan(plan_path)
        train = [row for row in package["rows"] if row["split"] == "train"]
        validation = [row for row in package["rows"] if row["split"] == "validation"]
        for rows, expected_rows, expected_groups in (
                (train, base["data"]["fit_rows"], base["data"]["fit_condition_groups"]),
                (validation, base["data"]["score_rows"], base["data"]["score_condition_groups"])):
            if len(rows) != expected_rows or len({row["group_id"] for row in rows}) != expected_groups:
                raise ValueError("Run does not match frozen partition row/group counts")
        folds = frozen_fold_evidence(train, package["cv"])
        features = [feature_dict(row) for row in train]
        labels = np.asarray([int(row["success"]) for row in train])
        config = run_configuration(package, plan_path, route)
        config["exploratory_protocol_id"] = plan["protocol_id"]
        save_json(output / "run_config.json", config)
        save_json(output / "cv_folds.json", folds)
        phase = "train_cv_search"
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            with (output / "cv_progress.jsonl").open("x") as progress:
                cv_started = time.perf_counter()
                records = search_candidates(features, labels, package["cv"], route, progress)
                cv_seconds = time.perf_counter() - cv_started
            save_json(output / "cv_results.json", records)
            fields = ("candidate_index", "max_depth", "max_features", "min_samples_leaf", "mean_cv_log_loss", "mean_cv_accuracy",
                      "fold_0_log_loss", "fold_0_accuracy", "fold_1_log_loss", "fold_1_accuracy", "fold_2_log_loss", "fold_2_accuracy")
            save_csv(output / "cv_results.csv", [
                {"candidate_index": record["candidate_index"], **record["parameters"],
                 "mean_cv_log_loss": record["mean_cv_log_loss"], "mean_cv_accuracy": record["mean_cv_accuracy"],
                 **{f"fold_{fold['fold']}_{metric}": fold[metric] for fold in record["folds"] for metric in ("log_loss", "accuracy")}}
                for record in records], fields)
            winners = {model_id: choose_candidate(records, objective) for model_id, objective in ROUTE_OBJECTIVES.items()}
            save_json(output / "selected_candidates.json", winners)
            phase = "train_only_selected_refits"
            with (output / "refit_progress.jsonl").open("x") as progress:
                fitted = refit_winners(winners, features, labels, route, progress)
            # No validation features or labels are touched by candidate selection or fitting.
            phase = "selected_validation_predictions"
            validation_features = [feature_dict(row) for row in validation]
            validation_labels = np.asarray([int(row["success"]) for row in validation])
            for item in fitted.values():
                prediction_started = time.perf_counter()
                probabilities = success_probabilities(item["model"], validation_features)
                item.update(probabilities=probabilities, validation_features=validation_features,
                    elapsed_validation_predict_s=time.perf_counter() - prediction_started,
                    validation_metrics=validation_metrics(validation, probabilities),
                    validation_accuracy=float(accuracy_score(validation_labels, probabilities >= 0.5)))
            phase = "serialization_and_producer_replay"
            reports = {model_id: save_route(output, model_id, winner, fitted[winner["candidate_index"]],
                        records, validation, config, cv_seconds, len(fitted)) for model_id, winner in winners.items()}
        report = {"status": "completed", "protocol_id": plan["protocol_id"],
            "candidate_count": len(records), "fold_pipeline_fits": sum(len(record["folds"]) for record in records),
            "distinct_selected_pipeline_refits": len(fitted), "elapsed_s": time.perf_counter() - started,
            "routes": {model_id: {"report": f"models/{model_id}/report.json", "selection": item["selection"],
                "validation": item["validation"], "validation_accuracy": item["validation_accuracy"]}
                for model_id, item in reports.items()}, "assistance": config["assistance"]}
        save_json(output / "report.json", report)
        save_json(output / "artifact_hashes.json", {str(path.relative_to(output)): sha256(path.read_bytes())
            for path in sorted(output.rglob("*")) if path.is_file()})
        print(json.dumps(report, indent=2), flush=True)
        return report
    except Exception as error:
        save_json(output / "failure.json", {"status": "failed", "phase": phase,
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
            "elapsed_s": time.perf_counter() - started, "scope": "Partial evidence only; not a completed experiment"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/v1")
    parser.add_argument("--plan", type=Path, default=ROOT / "protocols/sparse_rf_exploration_v2.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = new_output(args.output)
    if output.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("Output cannot be inside the input data package")
    run_training(load_dataset(args.data_dir), output, args.plan)


if __name__ == "__main__":
    main()
