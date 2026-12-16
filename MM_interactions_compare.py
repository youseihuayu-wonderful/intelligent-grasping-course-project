"""New maintainer handoff repair: refit Matt's two frozen selected L1 models.

No CV fitting or hyperparameter selection is performed here. Original PR5
source, submitted results, and prior reviewer evidence remain in provenance/.
Run with --output pointing to a fresh directory; capture stdout/stderr externally.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import io
import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
import time
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info

from MM_lift import NumericInteractions
from baseline import FEATURES, validation_metrics
from data_access import load_development_data
from evaluate_models import file_sha256, new_output, save_csv, save_json
from evaluation_submission import FIELDS

ROOT = Path(__file__).resolve().parent
UPSTREAM_HEAD = "e8cc93fd7ec45139e815a14dc2e4ed0f3b4d1822"
PROVENANCE = ROOT / "provenance/handoff_repair_v1/matt/provenance/matt_pr5_e8cc93f"
ARCHIVE = PROVENANCE / "source"
CV_DIRECTORY = Path("results/l1_logistic_feature_interactions")
CANDIDATES = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3,
              1.0, 3.0, 10.0, 30.0)
SELECTED_C = {"baseline": 0.1, "interactions": 0.3}
CV_FILES = {
    "baseline": "CV_eval_baseline_2026-12-11_18-57-14.csv",
    "interactions": "CV_eval_interactions_2026-12-11_18-57-02.csv",
}
FROZEN_HASHES = {
    "MM_baseline_CV.py":
        "eae9753c14a2695b1595dc2f25577ee35c1bc420db31bc1e05aff6c7cd71f21f",
    "MM_interactions_CV.py":
        "9ffc9143067dc55989bb3eb9f4eeb26f23a189b3df39a149e712d0a9238c7c2f",
    "MM_lift.py":
        "113cce311337473ca94f005ade85485b1ee4271b15c9e0620b2ad086a42251a1",
    str(CV_DIRECTORY / CV_FILES["baseline"]):
        "573b72631d40f64c5242d3ae0d506c0daea29b52e4ebb43e8ed353acd89e4110",
    str(CV_DIRECTORY / CV_FILES["interactions"]):
        "746c30887e9bf9ed452dac12a1dcb35048db1e95ed703e4561f93f20f18092b3",
}
SOURCE_FILES = (
    "MM_interactions_compare.py", "MM_lift.py", "baseline.py", "data_access.py",
    "evaluate_models.py", "evaluation_submission.py", "evaluation_uncertainty.py",
    "evaluation_statistics.py",
    "pyproject.toml", "uv.lock", "MM_requirements.txt",
    "protocols/model_training_v1.json",
)
RETENTION_TOLERANCE = 1e-8
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)


def make_model(route):
    """Construct a complete unfitted raw-dictionary pipeline."""
    steps = [("vectorizer", DictVectorizer(sparse=False, sort=True))]
    if route == "interactions":
        steps.append(("interactions", NumericInteractions()))
    steps.extend([
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(
            l1_ratio=1.0, C=SELECTED_C[route], solver="saga",
            max_iter=10000, random_state=5644)),
    ])
    return Pipeline(steps)


def archived_cv(data, destination):
    """Map the existing six-decimal CV records; never fit/reselect a model."""
    for relative, expected in FROZEN_HASHES.items():
        if file_sha256(ARCHIVE / relative) != expected:
            raise ValueError(f"Frozen upstream CV evidence changed: {relative}")
    fold_names = []
    for fit_indices, _ in data["cv"]:
        names = sorted({
            f"{key}={value}" if isinstance(value, str) else key
            for index in fit_indices
            for key, value in data["train"]["X"][index].items()
        })
        if len(names) != 15 or not all(
            name.startswith("target=") for name in names[7:12]
        ):
            raise ValueError("Archived fold feature mapping no longer matches frozen data")
        fold_names.append(names)
    evidence = {}
    for route, filename in CV_FILES.items():
        relative = CV_DIRECTORY / filename
        # Keep each archived numeric field as its original six-decimal string.
        text = (ARCHIVE / relative).read_text(encoding="utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text.removeprefix("# "))))
        if len(rows) != 3 * len(CANDIDATES):
            raise ValueError("Expected the existing 12-C, three-fold CV archive")
        mapped = []
        fold_records = []
        for index, row in enumerate(rows):
            fold, candidate = divmod(index, len(CANDIDATES))
            if float(row["C"]) != CANDIDATES[candidate]:
                raise ValueError("Archived C/fold ordering differs from original source")
            names = fold_names[fold]
            if route == "interactions":
                # Names only: no preprocessing/model fit and no coefficient recovery.
                numeric = [names[column] for column in NumericInteractions.numeric_indices]
                names = names[7:12] + numeric + [
                    f"{numeric[i]} * {numeric[j]}"
                    for i in range(len(numeric)) for j in range(i)
                ]
            if len(row) != len(names) + 3:
                raise ValueError("Archived coefficient columns do not match feature names")
            fold_records.append({
                "fold": fold, "candidate_index": candidate,
                "C_archived_6dp": row["C"],
                "log_loss_archived_6dp": row["Log Loss"],
                "historical_status": "archived completed row",
            })
            for position, name in enumerate(["Intercept", *names]):
                archived_column = "Intercept" if position == 0 else f"β{position}"
                value = row[archived_column]
                mapped.append({
                    "fold": fold, "candidate_index": candidate, "C_archived_6dp": row["C"],
                    "archived_column": archived_column, "feature": name,
                    "coefficient_archived_6dp": value,
                    "retention_at_1e_8": (
                        "not_applicable" if position == 0 else
                        "retained" if abs(float(value)) > RETENTION_TOLERANCE else
                        "unknown_due_to_6_decimal_rounding"),
                })
        mapping_name = f"{route}_archived_fold_coefficients.csv"
        save_csv(destination / mapping_name, mapped, list(mapped[0]))
        candidate_records = [{
            "candidate_index": candidate, "C": C,
            "mean_log_loss_from_archived_6dp_only": float(np.mean([
                float(rows[fold * len(CANDIDATES) + candidate]["Log Loss"])
                for fold in range(3)
            ])),
        } for candidate, C in enumerate(CANDIDATES)]
        evidence[route] = {
            "source": str(ARCHIVE.relative_to(ROOT) / relative),
            "sha256": FROZEN_HASHES[str(relative)],
            "candidate_order": list(CANDIDATES), "fold_records": fold_records,
            "candidate_summaries": candidate_records,
            "selected_C_previously_audited": SELECTED_C[route],
            "selection_rule": (
                "Original unweighted arithmetic mean of three TRAIN-CV log losses; "
                "np.argmin chooses first candidate on an exact tie. "
                "The audited C is frozen, not reselected from rounded CSV values."),
            "coefficient_mapping": mapping_name,
            "precision": (
                "Original fmt=%.6f CV CSV preserved byte-for-byte. Scores and coefficients "
                "have six decimal places; original unrounded values cannot be recovered. "
                "Archived zero coefficients cannot establish retention at tolerance 1e-8."),
            "timing_and_warnings": (
                "No original CV elapsed times or raw producer warning logs supplied; "
                "not reconstructed. Prior reviewer evidence is not a producer log."),
        }
    save_json(destination / "archived_cv_evidence.json", evidence)
    return evidence


def save_coefficients(model, destination, route):
    names = model.named_steps["vectorizer"].get_feature_names_out()
    if route == "interactions":
        names = model.named_steps["interactions"].get_feature_names_out(names)
    classifier = model.named_steps["logistic"]
    scaler = model.named_steps["scaler"]
    rows = [{
        "position": -1, "feature": "Intercept",
        "coefficient": float(classifier.intercept_[0]),
        "retained": "", "scaler_mean": "", "scaler_scale": "",
    }]
    retained = []
    for index, (name, coefficient) in enumerate(
        zip(names, classifier.coef_[0], strict=True)
    ):
        keep = bool(abs(coefficient) > RETENTION_TOLERANCE)
        if keep:
            retained.append(str(name))
        rows.append({
            "position": index, "feature": str(name), "coefficient": float(coefficient),
            "retained": keep, "scaler_mean": float(scaler.mean_[index]),
            "scaler_scale": float(scaler.scale_[index]),
        })
    save_csv(destination / f"{route}_coefficients.csv", rows, list(rows[0]))
    return {
        "coordinate_system": "StandardScaler-standardized main effects/products",
        "encoded_features": names.tolist(), "encoded_feature_count": len(names),
        "retained_terms": retained, "retained_term_count": len(retained),
        "retained_term_rule": "abs(coefficient) > tolerance; intercept excluded",
        "retained_term_tolerance": RETENTION_TOLERANCE,
        "l1_norm_excluding_intercept": float(np.abs(classifier.coef_[0]).sum()),
        "intercept": float(classifier.intercept_[0]),
        "n_iter": classifier.n_iter_.tolist(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = new_output(args.output)
    if not output.resolve().is_relative_to(ROOT):
        raise ValueError("Repair outputs must remain inside this repository")
    if output.resolve().is_relative_to((ROOT / "provenance").resolve()):
        raise ValueError("Do not write new runs inside immutable provenance")
    # Also protect every pre-existing results tree, not just the common reference.
    for directory in (ROOT / "results").iterdir():
        if directory.is_dir() and output.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Do not nest a repair run inside existing results")
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    versions = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl",
                     "narwhals", "cloudpickle")
    }}
    source_hashes = {name: file_sha256(ROOT / name) for name in SOURCE_FILES}
    source_dir = output / "source"
    source_dir.mkdir()
    for name in SOURCE_FILES:
        target = source_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    shutil.copytree(PROVENANCE, output / PROVENANCE.relative_to(ROOT))
    provenance_hashes = {
        path.relative_to(PROVENANCE).as_posix(): file_sha256(path)
        for path in sorted(PROVENANCE.rglob("*")) if path.is_file()
    }
    config = {
        "run_kind": "new maintainer handoff-repair selected-model TRAIN refits",
        "contribution": (
            "Assistant-produced maintainer repair of Matt Mikalsen PR5 delivery; "
            "not a new Matt-authored historical run."),
        "upstream": {"pr": 5, "head": UPSTREAM_HEAD},
        "shared_helper_base_revision": "c79050c",
        "source_sha256": source_hashes,
        "source_snapshot": "source/",
        "original_records": PROVENANCE.relative_to(ROOT).as_posix() + "/",
        "original_record_sha256": provenance_hashes,
        "started_utc": started,
        "command": shlex.join([sys.executable, *sys.argv]),
        "cwd": str(Path.cwd()), "executable": sys.executable,
        "versions": versions, "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "threadpools": threadpool_info(),
        "raw_log": (
            "stdout/stderr are captured by the invoking maintainer, outside the fresh "
            "output directory; no original producer logs are synthesized."),
        "selection": SELECTED_C, "new_cv_fits": 0, "planned_train_refits": 2,
        "warning_policy": "ConvergenceWarning and RuntimeWarning fail the run",
        "plotting": "none; Matplotlib is not a method dependency",
    }
    save_json(output / "run_config.json", config)
    print(f"New maintainer repair started: {started}", flush=True)
    print(f"Output: {output.resolve()}", flush=True)
    print("Frozen selections: baseline C=0.1; interactions C=0.3; no CV rerun.", flush=True)
    warnings.simplefilter("error", ConvergenceWarning)
    warnings.simplefilter("error", RuntimeWarning)
    data = load_development_data()
    cv_evidence = archived_cv(data, output)
    validation_rows = [
        {**metadata, "success": int(label)}
        for metadata, label in zip(
            data["validation"]["metadata"], data["validation"]["y"], strict=True)
    ]
    completed = {}
    for route in SELECTED_C:
        print(f"Fitting {route} complete pipeline on {len(data['train']['y'])} TRAIN rows...",
              flush=True)
        model = make_model(route)
        fit_start = time.perf_counter()
        model.fit(data["train"]["X"], data["train"]["y"])
        fit_seconds = time.perf_counter() - fit_start
        positive = np.flatnonzero(model.classes_ == 1).item()
        probabilities = model.predict_proba(data["validation"]["X"])[:, positive]
        metrics = validation_metrics(validation_rows, probabilities)
        prediction_rows = [
            {**row, "p_success": float(p), "predicted_success": int(p >= 0.5)}
            for row, p in zip(validation_rows, probabilities, strict=True)
        ]
        save_csv(output / f"{route}_validation_predictions.csv", prediction_rows, FIELDS)
        coefficients = save_coefficients(model, output, route)
        joblib.dump(model, output / f"{route}_pipeline.joblib")
        report = {
            "protocol": {
                "fit_partition": "train", "score_partition": "validation",
                "features": list(FEATURES), "decision_threshold": 0.5,
                "probability_class": 1, "seed": 5644,
                "selection": cv_evidence[route]["selection_rule"],
                "historical_test_already_inspected": True,
            },
            "audit": data["audit"], "code_sha256": source_hashes["MM_interactions_compare.py"],
            "versions": versions,
            "selection": {
                "C": SELECTED_C[route], "l1_ratio": 1.0, "solver": "saga",
                "max_iter": 10000, "random_state": 5644,
                "tol": model.named_steps["logistic"].tol,
                "class_weight": None, "fit_intercept": True,
                "origin": "previously audited frozen PR5 TRAIN-CV selection",
            },
            "source": config,
            "search_plan_sha256": source_hashes["protocols/model_training_v1.json"],
            "search_plan_scope": (
                "Shared training/delivery protocol reference; Matt's archived CV sources "
                "define this specific L1 baseline/interaction 12-C search."),
            "archived_cv": cv_evidence[route],
            "new_run": {
                "cv_fits": 0, "train_refits": 1,
                "fit_rows": len(data["train"]["y"]), "validation_rows": len(validation_rows),
                "fit_seconds": fit_seconds, "warning_policy": config["warning_policy"],
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
            "coefficients": coefficients, "validation": metrics,
            "validation_inspection": (
                "New repair evaluates the frozen selected models once on the existing "
                "development validation set; no validation-informed selection or changes."),
            "limitations": [
                "Development evidence, not a blind final-test estimate.",
                "No historical-test/pilot scoring or private final-data access.",
                "Original CV precision, missing timings/logs and reviewer provenance remain explicit.",
                "Coefficient sparsity is not a causal feature-importance claim.",
            ],
        }
        save_json(output / f"{route}_report.json", report)
        completed[route] = {"fit_seconds": fit_seconds, "validation": metrics}
        print(f"{route}: {metrics}", flush=True)
    save_json(output / "run_completion.json", {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "new_cv_fits": 0, "completed_train_refits": 2, "models": completed,
    })
    print("Both selected-model TRAIN refits and handoff exports completed.", flush=True)


if __name__ == "__main__":
    main()
