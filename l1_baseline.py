"""Original-feature L1 Logistic reference; TRAIN CV and VALIDATION only."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import warnings

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from baseline import sha256, validation_metrics
from data_access import load_development_data, make_preprocessor

ROOT = Path(__file__).resolve().parent
PLAN_PATH = ROOT / "protocols/l1_unlifted_v1.json"
SOURCE_FILES = ("l1_baseline.py", "baseline.py", "data_access.py", "evaluate_models.py",
                "evaluation_submission.py", "evaluation_uncertainty.py", "pyproject.toml", "uv.lock")
PREDICTION_FIELDS = ("row_index", "trial_id", "group_id", "split", "success",
                     "p_success", "predicted_success")


def build_pipeline(C, fixed_parameters):
    return Pipeline([("preprocessor", make_preprocessor(scale=True)),
                     ("logistic", LogisticRegression(C=C, **fixed_parameters))])


def select_candidate(candidates):
    if not candidates or not all(np.isfinite(row["mean_cv_log_loss"]) for row in candidates):
        raise ValueError("Selection requires finite losses for every candidate")
    return min(candidates, key=lambda row: (row["mean_cv_log_loss"], row["candidate_index"]))


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_state():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    state = git("status", "--porcelain=v1", "--untracked-files=all")
    if state:
        raise RuntimeError("Commit the frozen source and plan locally before fitting; worktree is not clean")
    return {"revision": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "clean_before_output_creation": True}


def run(output):
    plan_bytes = PLAN_PATH.read_bytes()
    plan = json.loads(plan_bytes)
    base_path = ROOT / plan["base_protocol"]["path"]
    base_bytes = base_path.read_bytes()
    if sha256(base_bytes) != plan["base_protocol"]["sha256"]:
        raise ValueError("Shared training protocol changed after this plan was frozen")
    base = json.loads(base_bytes)
    logistic_route = next(route for route in base["routes"] if route["model_id"] == "logistic")
    grid = plan["model"]["C_grid"]
    if grid != logistic_route["parameter_grid"]["C"]:
        raise ValueError("L1 C grid differs from the shared twelve-value grid")
    data = load_development_data(ROOT / plan["data"]["directory"])
    if data["feature_names"] != plan["data"]["features"]:
        raise ValueError("Original-feature allowlist differs from the frozen plan")
    if data["audit"]["sha256"]["dataset.csv"] != plan["data"]["dataset_sha256"]:
        raise ValueError("Dataset differs from this plan")
    revision = source_state()
    output.mkdir(parents=True, exist_ok=False)
    source_hashes = {path: sha256((ROOT / path).read_bytes()) for path in SOURCE_FILES}
    source_hashes[plan["base_protocol"]["path"]] = sha256(base_bytes)
    source_hashes[str(PLAN_PATH.relative_to(ROOT))] = sha256(plan_bytes)
    config = {"status": "started", "plan": plan, "plan_sha256": sha256(plan_bytes),
              "git": revision, "source_hashes": source_hashes,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                           "joblib": joblib.__version__},
              "platform": {"system": platform.platform(), "machine": platform.machine(),
                           "thread_env": {k: os.environ.get(k) for k in
                                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}}
    (output / "run_config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    (output / "frozen_plan.json").write_bytes(plan_bytes)

    def log(message):
        print(message, flush=True)
        with (output / "run_log.txt").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    started = time.perf_counter()
    train, validation = data["train"], data["validation"]
    cv_data = [([train["X"][i] for i in fit], train["y"][fit],
                [train["X"][i] for i in held], train["y"][held])
               for fit, held in data["cv"]]
    fixed = plan["model"]["fixed_parameters"]
    tolerance = plan["model"]["coefficient_reporting_tolerance"]
    candidates, folds, coefficients = [], [], []
    log(f"plan {plan['plan_id']} sha256 {sha256(plan_bytes)}; revision {revision['revision']}")
    log(f"TRAIN {len(train['y'])}; VALIDATION {len(validation['y'])}; 3 grouped folds; 12 C values; no interactions")

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.simplefilter("error", RuntimeWarning)
        for candidate_index, C in enumerate(grid):
            losses = []
            for fold_index, (fit_X, fit_y, held_X, held_y) in enumerate(cv_data):
                model = build_pipeline(C, fixed)
                model.fit(fit_X, fit_y)
                positive = list(model.classes_).index(1)
                probability = model.predict_proba(held_X)[:, positive]
                loss = float(log_loss(held_y, probability, labels=[0, 1]))
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite TRAIN-CV loss")
                losses.append(loss)
                names = model.named_steps["preprocessor"].get_feature_names_out()
                clf = model.named_steps["logistic"]
                weights = clf.coef_[0]
                nonzero = int(np.count_nonzero(np.abs(weights) > tolerance))
                folds.append({"candidate_index": candidate_index, "C": C, "fold": fold_index,
                              "log_loss": loss, "n_iter": int(clf.n_iter_[0]),
                              "encoded_features": len(names), "retained_encoded_features": nonzero})
                for name, weight in zip(names, weights, strict=True):
                    coefficients.append({"candidate_index": candidate_index, "C": C,
                                         "fold": fold_index, "feature": str(name),
                                         "coefficient": float(weight), "retained": bool(abs(weight) > tolerance)})
                coefficients.append({"candidate_index": candidate_index, "C": C,
                                     "fold": fold_index, "feature": "__intercept__",
                                     "coefficient": float(clf.intercept_[0]), "retained": "not_a_feature"})
                log(f"candidate {candidate_index:2d} C={C:<7} fold={fold_index} log_loss={loss:.9f} nonzero={nonzero}/{len(names)} n_iter={clf.n_iter_[0]}")
            candidates.append({"candidate_index": candidate_index, "C": C,
                               **{f"fold_{i}_log_loss": v for i, v in enumerate(losses)},
                               "mean_cv_log_loss": float(np.mean(losses))})
        selected = select_candidate(candidates)
        best_C = selected["C"]
        log(f"selected candidate {selected['candidate_index']} C={best_C}; mean CV log loss={selected['mean_cv_log_loss']:.9f}")
        model = build_pipeline(best_C, fixed)
        model.fit(train["X"], train["y"])
        positive = list(model.classes_).index(1)
        probabilities = model.predict_proba(validation["X"])[:, positive]

    predictions = [{**meta, "success": int(y), "p_success": float(p), "predicted_success": int(p >= 0.5)}
                   for meta, y, p in zip(validation["metadata"], validation["y"], probabilities, strict=True)]
    metrics = validation_metrics(predictions, probabilities)
    names = model.named_steps["preprocessor"].get_feature_names_out()
    clf = model.named_steps["logistic"]
    final_coefficients = [{"feature": str(name), "coefficient": float(weight), "retained": bool(abs(weight) > tolerance)}
                          for name, weight in zip(names, clf.coef_[0], strict=True)]
    final_coefficients.append({"feature": "__intercept__", "coefficient": float(clf.intercept_[0]), "retained": "not_a_feature"})
    for row in candidates:
        row["selected"] = row["candidate_index"] == selected["candidate_index"]
    write_csv(output / "cv_results.csv", list(candidates[0]), candidates)
    write_csv(output / "fold_records.csv", list(folds[0]), folds)
    write_csv(output / "cv_coefficients.csv", list(coefficients[0]), coefficients)
    write_csv(output / "coefficients.csv", list(final_coefficients[0]), final_coefficients)
    write_csv(output / "validation_predictions.csv", PREDICTION_FIELDS, predictions)
    joblib.dump(model, output / "model.joblib")
    # This model was generated by this process, not downloaded or user-supplied.
    with threadpool_limits(limits=1):
        replayed = joblib.load(output / "model.joblib").predict_proba(validation["X"])[:, positive]
    with (output / "validation_predictions.csv").open(newline="") as stream:
        saved = np.asarray([float(row["p_success"]) for row in csv.DictReader(stream)])
    if not np.array_equal(saved, replayed):
        raise RuntimeError("Saved model does not reproduce the saved probabilities exactly")
    replay = {"rows": len(saved), "exact_probability_replay": True,
              "max_absolute_probability_error": float(np.max(np.abs(saved - replayed)))}
    report = {"status": "completed_local_reference", "model_id": "l1_unlifted_reference_v1",
              "protocol": {"method": "L1 Logistic Regression on original features; no interactions or LASSO selector",
                           "fit_partition": "train", "score_partition": "validation",
                           "raw_features": data["feature_names"], "encoded_features": names.tolist(),
                           "decision_threshold": 0.5, "plan_sha256": sha256(plan_bytes)},
              "audit": data["audit"], "selection": selected, "cv_results": candidates,
              "validation": metrics, "accuracy": float(np.mean((probabilities >= 0.5) == validation["y"])),
              "coefficients": {"reporting_tolerance": tolerance, "retained_encoded_features": int(np.count_nonzero(np.abs(clf.coef_[0]) > tolerance)),
                               "encoded_feature_count": len(names), "final_n_iter": int(clf.n_iter_[0])},
              "replay": replay, "fit_counts": {"cv": len(folds), "final_refit": 1},
              "elapsed_seconds": time.perf_counter() - started,
              "config": config, "limits": plan["limits"]}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    hashes = {path.name: sha256(path.read_bytes()) for path in output.iterdir()
              if path.is_file() and path.name != "run_log.txt"}
    (output / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    log(f"replay passed: {replay['rows']} probabilities, maximum error 0")
    log(f"validation log loss={metrics['log_loss']:.9f}; Brier={metrics['brier']:.9f}; ROC-AUC={metrics['roc_auc']:.9f}")
    log(f"completed in {report['elapsed_seconds']:.3f}s; results {output}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
