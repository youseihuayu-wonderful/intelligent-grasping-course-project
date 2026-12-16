"""Train the pre-registered grip-margin rule: protocols/rule_proxy_v1.json.

Run once, from the repository root, with a new output folder:
    uv run --locked python -m models.rule_proxy.train --output results/rule_proxy_v1

Selection uses only the three frozen grouped TRAIN folds. VALIDATION is scored
once, after the refit. A failed run leaves its log and failure record in place.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from baseline import FEATURES, SEED, feature_dict, load_dataset, sha256, validation_metrics
from .features import FEATURE_NAME, G_M_S2, RAW_INPUTS, grip_margin_log

ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "protocols" / "rule_proxy_v1.json"
PLAN_SHA256 = "b4df73ffd7add2658eb42f7c3d1c3db182c1665cee463dae95f4a696de9c8c77"
MODEL_ID = "rule_proxy"
PREDICTION_FIELDS = ["row_index", "trial_id", "group_id", "split",
                     "success", "p_success", "predicted_success"]
HELPER_FILES = ["models/__init__.py", "models/rule_proxy/__init__.py",
                "models/rule_proxy/features.py", "baseline.py", "uv.lock"]


def load_plan() -> tuple[dict, dict, str]:
    """Return (plan, logistic fixed parameters, base protocol hash); refuse any drift."""
    plan_bytes = PLAN_PATH.read_bytes()
    if sha256(plan_bytes) != PLAN_SHA256:
        raise ValueError("protocols/rule_proxy_v1.json differs from the approved frozen plan")
    plan = json.loads(plan_bytes)
    base_path = ROOT / plan["base_protocol"]["path"]
    base_bytes = base_path.read_bytes()
    if sha256(base_bytes) != plan["base_protocol"]["sha256"]:
        raise ValueError("Base training protocol differs from the hash recorded in the plan")
    route = next(r for r in json.loads(base_bytes)["routes"] if r["model_id"] == "logistic")
    grid = plan["model"]["parameter_grid"]["C"]
    if grid != route["parameter_grid"]["C"] or len(grid) != plan["model"]["expected_candidates"]:
        raise ValueError("Plan C grid disagrees with the base protocol's logistic grid")
    return plan, route["fixed_parameters"], sha256(base_bytes)


def git_state() -> dict:
    """Record the code revision; refuse to run with uncommitted changes to tracked files."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Commit all tracked changes before the run so the revision is exact")
    return {"revision": git("rev-parse", "HEAD"), "tracked_changes": False}


def build_pipeline(fixed_parameters: dict) -> Pipeline:
    return Pipeline([
        ("proxy", FunctionTransformer(grip_margin_log, validate=False)),
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(**fixed_parameters)),
    ])


def rule_in_raw_units(model: Pipeline) -> dict:
    """Undo the scaler: p = sigmoid(w * grip_margin_log + b), plus the p = 0.5 boundary."""
    scaler, logistic = model.named_steps["scaler"], model.named_steps["logistic"]
    w_std, b_std = float(logistic.coef_[0, 0]), float(logistic.intercept_[0])
    mean, scale = float(scaler.mean_[0]), float(scaler.scale_[0])
    w, b = w_std / scale, b_std - w_std * mean / scale
    boundary = -b / w if w != 0 else None
    return {"standardized": {"coefficient": w_std, "intercept": b_std,
                             "scaler_mean": mean, "scaler_scale": scale},
            "raw_feature": {"coefficient": w, "intercept": b},
            "decision_boundary": None if boundary is None else {
                "grip_margin_log": boundary, "grip_ratio": float(np.exp(boundary)),
                "meaning": "predicted_success = 1 when grip_margin_log >= boundary"
                           if w > 0 else "predicted_success = 1 when grip_margin_log <= boundary"}}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path) -> None:
    plan, fixed_parameters, base_hash = load_plan()
    revision = git_state()
    output.mkdir(parents=True, exist_ok=False)
    log_path = output / "run_log.txt"

    def log(message: str) -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(message + "\n")

    start = time.perf_counter()
    log(f"plan {plan['plan_id']} sha256 {PLAN_SHA256}; revision {revision['revision']}")
    try:
        package = load_dataset(ROOT / plan["data"]["package"])
        rows = package["rows"]
        train = [row for row in rows if row["split"] == "train"]
        validation = [row for row in rows if row["split"] == "validation"]
        x_train = [feature_dict(row) for row in train]
        y_train = np.asarray([int(row["success"]) for row in train])
        x_validation = [feature_dict(row) for row in validation]
        if len(train) != 2560 or len(validation) != 640 or len(package["cv"]) != 3:
            raise ValueError("Unexpected TRAIN/VALIDATION/fold counts for frozen data/v1")
        grid = plan["model"]["parameter_grid"]["C"]
        log(f"TRAIN {len(train)} rows, VALIDATION {len(validation)} rows, "
            f"{len(package['cv'])} folds, {len(grid)} candidates")

        search = GridSearchCV(build_pipeline(fixed_parameters), {"logistic__C": grid},
                              scoring="neg_log_loss", cv=package["cv"], n_jobs=1,
                              refit=True, error_score="raise")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            search.fit(x_train, y_train)
            model = search.best_estimator_
            positive = list(model.classes_).index(1)
            probabilities = model.predict_proba(x_validation)[:, positive]

        results = search.cv_results_
        if not np.isfinite(results["mean_test_score"]).all():
            raise ValueError("Non-finite CV score")
        cv_results = []
        for i, params in enumerate(results["params"]):
            folds = [-float(results[f"split{k}_test_score"][i]) for k in range(3)]
            cv_results.append({"candidate_index": i, "C": float(params["logistic__C"]),
                               "fold_0_log_loss": folds[0], "fold_1_log_loss": folds[1],
                               "fold_2_log_loss": folds[2],
                               "mean_cv_log_loss": -float(results["mean_test_score"][i]),
                               "selected": bool(i == search.best_index_)})
            log(f"candidate {i:2d}  C={params['logistic__C']:<7}  "
                f"mean CV log loss {cv_results[-1]['mean_cv_log_loss']:.6f}")
        best = int(search.best_index_)
        means = [c["mean_cv_log_loss"] for c in cv_results]
        if best != int(np.argmin(means)):  # argmin returns the lowest index among exact ties
            raise RuntimeError("GridSearchCV selection disagrees with the plan's tie rule")
        log(f"selected candidate {best} (C={grid[best]}), refit on all TRAIN rows")

        predictions = [{"row_index": row["row_index"], "trial_id": row["trial_id"],
                        "group_id": row["group_id"], "split": row["split"],
                        "success": row["success"], "p_success": repr(float(p)),
                        "predicted_success": int(p >= 0.5)}
                       for row, p in zip(validation, probabilities, strict=True)]
        metrics = validation_metrics(validation, probabilities)

        report = {
            "protocol": {"fit_partition": "train", "score_partition": "validation",
                         "features": list(FEATURES), "decision_threshold": 0.5,
                         "selection": "Minimum unweighted mean of three grouped TRAIN-fold "
                                      "log losses; ties to the lowest candidate_index",
                         "features_note": "Allowed 11-feature interface required by the shared "
                                          "submission schema; actual inputs are under 'features'.",
                         "seed": SEED, "plan_id": plan["plan_id"], "plan_sha256": PLAN_SHA256},
            "features": {"raw_inputs": list(RAW_INPUTS), "derived_feature": FEATURE_NAME,
                         "definition": plan["rule"]["definition"], "g_m_s2": G_M_S2,
                         "fitted": rule_in_raw_units(model)},
            "audit": package["audit"],
            "code_sha256": sha256(Path(__file__).read_bytes()),
            "source_hashes": {"protocols/rule_proxy_v1.json": PLAN_SHA256,
                              plan["base_protocol"]["path"]: base_hash,
                              **{f: sha256((ROOT / f).read_bytes()) for f in HELPER_FILES}},
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                         "joblib": joblib.__version__},
            "selection": {"C": float(grid[best]), "candidate_index": best,
                          "mean_cv_log_loss": means[best]},
            "cv_results": cv_results,
            "validation": metrics,
            "run": {"model_id": MODEL_ID, "git": revision, "platform": platform.platform(),
                    "machine": platform.machine(), "cpu_count": os.cpu_count(),
                    "thread_env": {k: os.environ.get(k) for k in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                    "elapsed_seconds": time.perf_counter() - start},
            "assistance": plan.get("assistance"),
        }
        report_text = json.dumps(report, indent=2, allow_nan=False) + "\n"

        write_csv(output / "validation_predictions.csv", PREDICTION_FIELDS, predictions)
        write_csv(output / "cv_results.csv", list(cv_results[0]), cv_results)
        (output / "report.json").write_text(report_text, encoding="utf-8", newline="\n")
        joblib.dump(model, output / "model.joblib")

        # Replay check: the saved model must reproduce the saved probabilities exactly.
        replayed = joblib.load(output / "model.joblib").predict_proba(x_validation)[:, positive]
        with (output / "validation_predictions.csv").open(encoding="utf-8", newline="") as s:
            saved = np.asarray([float(r["p_success"]) for r in csv.DictReader(s)])
        if not np.array_equal(replayed, saved):
            raise RuntimeError("Saved model does not reproduce the saved predictions")
        log("replay check passed: saved model reproduces all 640 saved probabilities exactly")
        log(f"validation log loss {metrics['log_loss']:.6f}, Brier {metrics['brier']:.6f}, "
            f"ROC-AUC {metrics['roc_auc']:.6f}")
        log(f"done in {time.perf_counter() - start:.1f}s; outputs in {output}")
    except BaseException:
        log("RUN FAILED; preserved for the record (plan: failed runs are not rerun with changes)")
        log(traceback.format_exc())
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()