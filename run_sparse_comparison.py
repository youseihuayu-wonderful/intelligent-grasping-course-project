"""Nested grouped, exploratory sparse main-effect comparison on frozen v1."""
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, log_loss, roc_auc_score)
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from baseline import FEATURES, feature_dict, load_dataset, sha256, validation_metrics
from evaluate_models import FIELDS, new_output, save_csv, save_json
from lasso_features import LassoSelector, NoSelectedFeaturesError
from sparse_features import RawFeatureSubset, feature_record
from train_lasso import PLAN_SHA256 as BASE_PLAN_SHA256, success_probabilities

ROOT = Path(__file__).resolve().parent
PLAN_SHA256 = "3cc99c91cde7e355d19efdbab12f4cebc483084e6e1773eb0a0ef77d1b3cf627"
FULL = "logistic_full_v2"
SPARSE = "lasso_sparse_v2"
DISCLAIMER = (
    "Descriptive development evidence conditional on fitted, overlapping outer-fold "
    "predictions; not independent confirmation, retraining uncertainty, confirmatory "
    "noninferiority, or a guarantee of 95% coverage."
)
ASSISTANCE = "Assistant-produced reference experiments at the user's request, not independently authored student submissions."


def load_plans(path):
    content = Path(path).read_bytes()
    if sha256(content) != PLAN_SHA256:
        raise ValueError("Exploration plan differs from frozen v2 bytes")
    plan = json.loads(content)
    base_content = (ROOT / plan["base_plan"]).read_bytes()
    if sha256(base_content) != BASE_PLAN_SHA256 or plan["base_plan_sha256"] != BASE_PLAN_SHA256:
        raise ValueError("Base plan differs from frozen v1 bytes")
    base = json.loads(base_content)
    inherited = {route["model_id"]: route for route in base["routes"]}
    routes = []
    for declared in plan["linear_routes"]:
        route = dict(declared)
        source = inherited["lasso_logistic" if route["kind"] == "lasso_logistic" else "logistic"]
        route["fixed_parameters"] = source["fixed_parameters"]
        route["parameter_grid"] = route.get("parameter_grid", source["parameter_grid"])
        if route["kind"] == "lasso_logistic":
            route["selector"] = source["selector"]
        routes.append(route)
    return plan, base, routes


def make_pipeline(route, parameters):
    steps = []
    if route["kind"] == "subset_logistic":
        steps.append(("subset", RawFeatureSubset(tuple(route["raw_features"]))))
    steps.extend([("vectorizer", DictVectorizer(sparse=False)), ("scaler", StandardScaler())])
    if route["kind"] == "lasso_logistic":
        steps.append(("selector", LassoSelector(alpha=parameters["alpha"],
            coefficient_threshold=route["selector"]["coefficient_threshold"],
            lasso_parameters=route["selector"]["fixed_parameters"])))
    steps.append(("logistic", LogisticRegression(C=parameters["C"], **route["fixed_parameters"])))
    return Pipeline(steps)


def validate_folds(rows, folds, universe=None):
    """Require a grouped partition of exactly the current fitting universe."""
    universe = set(range(len(rows))) if universe is None else set(map(int, universe))
    if not universe or any(rows[i]["split"] != "train" for i in universe):
        raise ValueError("Folds may use only nonempty TRAIN rows")
    coverage = Counter()
    records = []
    if len(folds) != 3:
        raise ValueError("Exactly three grouped folds are required")
    for fold, (a, b) in enumerate(folds):
        a, b = list(map(int, a)), list(map(int, b))
        if (not a or not b or len(set(a)) != len(a) or len(set(b)) != len(b)
                or set(a) & set(b) or set(a) | set(b) != universe):
            raise ValueError("Fold sides must partition the fitting universe without duplicates")
        if {rows[i]["group_id"] for i in a} & {rows[i]["group_id"] for i in b}:
            raise ValueError("Condition group leakage across fold sides")
        if any({int(rows[i]["success"]) for i in side} != {0, 1} for side in (a, b)):
            raise ValueError("Both classes must occur on each fold side")
        coverage.update(b)
        records.append({"fold": fold, **{f"{name}_identities": [
            {key: rows[i][key] for key in ("row_index", "trial_id", "group_id", "split", "success")}
            for i in side] for name, side in (("train", a), ("score", b))},
            "train_local_indices": a, "score_local_indices": b})
    if set(coverage) != universe or any(count != 1 for count in coverage.values()):
        raise ValueError("Held-out coverage must be exactly once over the whole fitting universe")
    return records


def inner_folds(rows, outer_train):
    outer_train = np.asarray(outer_train, dtype=int)
    groups = np.asarray([rows[i]["group_id"] for i in outer_train])
    splitter = GroupKFold(n_splits=3, shuffle=True, random_state=5644)
    folds = [(outer_train[a].tolist(), outer_train[b].tolist())
             for a, b in splitter.split(outer_train, groups=groups)]
    validate_folds(rows, folds, outer_train)
    return folds


def journal_event(stream, event):
    stream.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")
    stream.flush()


def fit_fold(features, labels, train_ids, score_ids, route, parameters):
    model = make_pipeline(route, parameters)
    started = time.perf_counter()
    try:
        model.fit([features[i] for i in train_ids], labels[train_ids])
    except NoSelectedFeaturesError:
        if route["kind"] != "lasso_logistic":
            raise
        return {"status": "ineligible_zero_features", "log_loss": None,
                "selection": feature_record(model), "elapsed_s": time.perf_counter() - started}
    probabilities = success_probabilities(model, [features[i] for i in score_ids])
    loss = float(log_loss(labels[score_ids], probabilities, labels=[0, 1]))
    if not np.isfinite(loss):
        raise ValueError("Nonfinite fold log loss")
    return {"status": "completed", "log_loss": loss, "selection": feature_record(model),
            "elapsed_s": time.perf_counter() - started}


def search_candidates(features, labels, folds, route, journal, stage):
    records = []
    for index, parameters in enumerate(ParameterGrid(route["parameter_grid"])):
        context = {"stage": stage, "model_id": route["model_id"],
                   "candidate_index": index, "parameters": parameters}
        record = {**context, "folds": []}
        for fold, (a, b) in enumerate(folds):
            started = time.perf_counter()
            try:
                result = fit_fold(features, labels, a, b, route, parameters)
            except Exception as error:
                journal_event(journal, {**context, "event": "candidate_fold", "fold": fold,
                    "status": "failed", "error_type": type(error).__name__, "error": str(error),
                    "elapsed_s": time.perf_counter() - started})
                raise
            result["fold"] = fold
            record["folds"].append(result)
            journal_event(journal, {**context, "event": "candidate_fold", **result})
        record["eligible"] = all(item["status"] == "completed" for item in record["folds"])
        record["mean_cv_log_loss"] = (float(np.mean([item["log_loss"] for item in record["folds"]]))
                                       if record["eligible"] else None)
        record["max_raw_count"] = max(item["selection"]["raw_count"] for item in record["folds"])
        records.append(record)
        journal_event(journal, {"event": "candidate_summary", **record})
    return records


def choose_candidate(records, *, sparse=False, full_reference=None, tolerance=0.01):
    """No sparse fallback: None explicitly means no acceptable declared candidate."""
    eligible = [record for record in records if record["eligible"]]
    if any(not np.isfinite(record["mean_cv_log_loss"]) for record in eligible):
        raise ValueError("Nonfinite eligible-candidate loss")
    if sparse:
        if full_reference is None or not np.isfinite(full_reference):
            raise ValueError("Sparse selection requires a finite contemporaneous full reference")
        eligible = [record for record in eligible
                    if record["max_raw_count"] < len(FEATURES)
                    and all(item["selection"]["raw_count"] > 0 for item in record["folds"])
                    and record["mean_cv_log_loss"] <= full_reference + tolerance]
        return min(eligible, key=lambda r: (r["max_raw_count"], r["mean_cv_log_loss"],
                                            r["candidate_index"]), default=None)
    return min(eligible, key=lambda r: (r["mean_cv_log_loss"], r["candidate_index"]), default=None)


def select_stage(features, labels, folds, routes, journal, stage, directory):
    searches, selections = {}, {}
    reference = None
    for route in routes:
        model_id = route["model_id"]
        records = search_candidates(features, labels, folds, route, journal, stage)
        if route["kind"] == "lasso_logistic":
            for record in records:
                record["sparse_acceptable"] = choose_candidate(
                    [record], sparse=True, full_reference=reference) is not None
                record["full_reference_minimum_mean_log_loss"] = reference
                record["tolerance_absolute"] = 0.01
                journal_event(journal, {"event": "candidate_acceptance", "stage": stage,
                    "model_id": model_id, "candidate_index": record["candidate_index"],
                    "acceptable": record["sparse_acceptable"], "full_reference": reference,
                    "tolerance_absolute": 0.01})
        searches[model_id] = records
        best = choose_candidate(records, sparse=route["kind"] == "lasso_logistic", full_reference=reference)
        selections[model_id] = {"status": "selected" if best is not None else "no_acceptable_candidate",
            "candidate": best, "full_reference_minimum_mean_log_loss": reference,
            "tolerance_absolute": 0.01 if model_id == SPARSE else None}
        if model_id == FULL:
            if best is None:
                raise ValueError("Full Logistic has no eligible candidate")
            reference = best["mean_cv_log_loss"]
        save_json(directory / f"{model_id}_candidates.json", records)
        save_json(directory / f"{model_id}_selection.json", selections[model_id])
        save_csv(directory / f"{model_id}_feature_count_tradeoff.csv", [
            {"candidate_index": item["candidate_index"], "C": item["parameters"]["C"],
             "alpha": item["parameters"].get("alpha"), "eligible": item["eligible"],
             "max_raw_count": item["max_raw_count"], "mean_cv_log_loss": item["mean_cv_log_loss"],
             "sparse_acceptable": item.get("sparse_acceptable"),
             **{f"fold_{fold['fold']}_raw_count": fold["selection"]["raw_count"] for fold in item["folds"]}}
            for item in records], ("candidate_index", "C", "alpha", "eligible", "max_raw_count",
                "mean_cv_log_loss", "sparse_acceptable", "fold_0_raw_count", "fold_1_raw_count", "fold_2_raw_count"))
        journal_event(journal, {"event": "selection", "stage": stage, "model_id": model_id,
                                **selections[model_id]})
    return searches, selections


def prediction_rows(rows, probabilities):
    if len(rows) != len(probabilities):
        raise ValueError("Predictions and metadata are not aligned")
    return [{**{key: row[key] for key in FIELDS[:5]}, "p_success": float(p),
             "predicted_success": int(p >= 0.5)} for row, p in zip(rows, probabilities, strict=True)]


def oof_metrics(rows, probabilities):
    """Score real TRAIN identities directly; validation-only helpers stay untouched."""
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("OOF metrics require actual TRAIN rows")
    y = np.asarray([int(row["success"]) for row in rows])
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()
            or set(y) != {0, 1}):
        raise ValueError("OOF scores require complete finite probabilities and both classes")
    predicted = (p >= 0.5).astype(int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    return {"log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "accuracy": float(accuracy_score(y, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "failure_recall": float(matrix[0, 0] / (y == 0).sum()),
            "confusion_matrix": matrix.tolist(), "confusion_matrix_labels": [0, 1]}


def complete_oof(rows, predictions, coverage):
    if (len(coverage) != len(rows) or np.asarray(coverage).shape != (len(rows),)
            or not np.all(np.asarray(coverage) == 1)):
        raise ValueError("OOF requires exactly one held-out prediction for every TRAIN row")
    return oof_metrics(rows, predictions)


def descriptive_bootstrap(rows, probabilities_by_model, *, reference=FULL, resamples=2000, seed=5644):
    """Paired, family-stratified whole-group bootstrap of fixed OOF log losses."""
    if type(resamples) is not int or resamples <= 0 or type(seed) is not int or seed <= 0:
        raise ValueError("Positive integer bootstrap settings required")
    if reference not in probabilities_by_model:
        raise ValueError("Bootstrap requires the full-model OOF reference")
    point = {name: oof_metrics(rows, p) for name, p in probabilities_by_model.items()}
    group_rows, group_families = {}, {}
    for i, row in enumerate(rows):
        group, family = row["group_id"], row["target"]
        if group in group_families and group_families[group] != family:
            raise ValueError("A condition group spans target families")
        group_families[group] = family
        group_rows.setdefault(group, []).append(i)
    groups = sorted(group_rows)
    families = sorted(set(group_families.values()))
    family_indices = {family: [i for i, group in enumerate(groups) if group_families[group] == family]
                      for family in families}
    rng = np.random.default_rng(seed)
    weights = np.zeros((resamples, len(groups)), dtype=np.int64)
    for draw in range(resamples):
        for indices in family_indices.values():
            selected = rng.choice(indices, size=len(indices), replace=True)
            weights[draw] += np.bincount(selected, minlength=len(groups))
    sizes = np.asarray([len(group_rows[group]) for group in groups])
    denominators = weights @ sizes
    labels = np.asarray([int(row["success"]) for row in rows])
    replicate_losses = {}
    eps = np.finfo(np.float64).eps
    for name, probabilities in probabilities_by_model.items():
        p = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1 - eps)
        row_losses = -(labels * np.log(p) + (1 - labels) * np.log1p(-p))
        group_sums = np.asarray([row_losses[group_rows[group]].sum() for group in groups])
        replicate_losses[name] = (weights @ group_sums) / denominators
    differences = {}
    for name in sorted(probabilities_by_model):
        if name == reference:
            continue
        draws = replicate_losses[name] - replicate_losses[reference]
        lower, upper = np.quantile(draws, [0.025, 0.975], method="linear")
        differences[name] = {"estimate": point[name]["log_loss"] - point[reference]["log_loss"],
            "lower": float(lower), "upper": float(upper), "percentile_level": 0.95,
            "descriptive_upper_bound_below_0_01": bool(upper < 0.01),
            "replicate_differences": draws.tolist()}
    return {"scope": DISCLAIMER, "metric": "log_loss", "reference": reference,
            "difference_direction": "candidate_minus_full", "seed": seed, "resamples": resamples,
            "group_order": groups, "group_target_families": [group_families[g] for g in groups],
            "family_indices": family_indices, "group_multiplicities": weights.tolist(),
            "differences": differences}


def refit_and_save(features, labels, fit_ids, score_features, route, best, directory, journal, stage):
    context = {"event": "selected_refit", "stage": stage, "model_id": route["model_id"],
               "candidate_index": best["candidate_index"], "parameters": best["parameters"]}
    started = time.perf_counter()
    try:
        model = make_pipeline(route, best["parameters"])
        model.fit([features[i] for i in fit_ids], labels[fit_ids])
        fitted_s = time.perf_counter() - started
        selection = feature_record(model)
        probabilities = success_probabilities(model, score_features)
        required = set(selection["selected_raw_features"])
        projected = [{key: value for key, value in row.items() if key in required} for row in score_features]
        reduced_input_difference = float(np.max(np.abs(
            probabilities - success_probabilities(model, projected))))
        if reduced_input_difference > 1e-12:
            raise ValueError("Claimed retained raw inputs do not reproduce model predictions")
        joblib.dump(model, directory / "model.joblib")
        artifact = (directory / "model.joblib").read_bytes()
        # Only replay the trusted artifact produced immediately above, never user-supplied pickle.
        replay = success_probabilities(joblib.load(io.BytesIO(artifact)), score_features)
        difference = float(np.max(np.abs(probabilities - replay)))
        if difference > 1e-12:
            raise ValueError("Saved artifact does not reproduce its predictions")
        result = {"status": "completed", "selection": selection, "fit_elapsed_s": fitted_s,
            "total_elapsed_s": time.perf_counter() - started,
            "producer_self_replay": {"model_sha256": sha256(artifact), "rows": len(score_features),
                "max_probability_absolute_difference": difference, "tolerance": 1e-12,
                "retained_raw_inputs_only_max_probability_difference": reduced_input_difference,
                "scope": "Producer replay only, not independent training verification"}}
        journal_event(journal, {**context, **result})
        save_json(directory / "refit.json", result)
        return probabilities, result
    except Exception as error:
        journal_event(journal, {**context, "status": "failed", "error_type": type(error).__name__,
            "error": str(error), "elapsed_s": time.perf_counter() - started})
        raise


def run_config(package, plan_path, routes):
    sources = ("run_sparse_comparison.py", "sparse_features.py", "train_lasso.py", "lasso_features.py",
               "baseline.py", "evaluate_models.py", "evaluation_submission.py", "evaluation_uncertainty.py",
               "pyproject.toml", "uv.lock")
    return {"source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in sources},
        "plan_sha256": {"sparse_rf_exploration_v2": sha256(Path(plan_path).read_bytes()),
                        "model_training_v1": BASE_PLAN_SHA256},
        "plan_path": str(Path(plan_path).resolve()), "routes": routes, "audit": package["audit"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__},
        "argv": sys.argv, "command": shlex.join([sys.executable, *sys.argv]), "cwd": str(Path.cwd()),
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "logical_cpus": os.cpu_count()},
        "thread_environment": {name: os.environ.get(name) for name in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "threadpools": threadpool_info(), "active_thread_limit": 1, "search_jobs": 1,
        "assistance": ASSISTANCE}


def _run_comparison(package, output, plan_path):
    output = new_output(output)
    plan, base, routes = load_plans(plan_path)
    train = [row for row in package["rows"] if row["split"] == "train"]
    validation = [row for row in package["rows"] if row["split"] == "validation"]
    for rows, count_key, groups_key in ((train, "fit_rows", "fit_condition_groups"),
                                       (validation, "score_rows", "score_condition_groups")):
        if len(rows) != base["data"][count_key] or len({r["group_id"] for r in rows}) != base["data"][groups_key]:
            raise ValueError("Frozen data partition counts do not match the base plan")
    outer = package["cv"]
    fold_records = validate_folds(train, outer)
    features = [feature_dict(row) for row in train]
    labels = np.asarray([int(row["success"]) for row in train])
    config = run_config(package, plan_path, routes)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "run_config.json", config)
    save_json(output / "outer_folds.json", fold_records)
    started = time.perf_counter()
    predictions = {route["model_id"]: np.full(len(train), np.nan) for route in routes}
    coverage = {route["model_id"]: np.zeros(len(train), dtype=int) for route in routes}
    outer_results = {route["model_id"]: [] for route in routes}
    candidate_searches = []
    try:
        with (output / "fit_journal.jsonl").open("x") as journal:
            journal_event(journal, {"event": "thread_configuration", "thread_limit": 1,
                                    "threadpools": threadpool_info()})
            for fold, (fit_ids, held_ids) in enumerate(outer):
                stage = f"outer_{fold}"
                directory = output / stage
                directory.mkdir()
                inner = inner_folds(train, fit_ids)
                save_json(directory / "inner_folds.json", validate_folds(train, inner, fit_ids))
                searches, selections = select_stage(features, labels, inner, routes, journal, stage, directory)
                candidate_searches.extend(searches.values())
                for route in routes:
                    model_id = route["model_id"]
                    chosen = selections[model_id]
                    record = {"outer_fold": fold, "selection": chosen}
                    model_dir = directory / model_id
                    model_dir.mkdir()
                    if chosen["candidate"] is None:
                        record["status"] = "incomplete_no_acceptable_candidate"
                    else:
                        p, refit = refit_and_save(features, labels, fit_ids, [features[i] for i in held_ids],
                            route, chosen["candidate"], model_dir, journal, stage)
                        predictions[model_id][held_ids] = p
                        coverage[model_id][held_ids] += 1
                        record.update(status="completed", refit=refit)
                        save_csv(model_dir / "oof_predictions.csv", prediction_rows([train[i] for i in held_ids], p), FIELDS)
                    outer_results[model_id].append(record)
                    save_json(model_dir / "report.json", record)
            final_dir = output / "final_train_cv"
            final_dir.mkdir()
            save_json(final_dir / "folds.json", fold_records)
            final_searches, final_selections = select_stage(features, labels, outer, routes, journal,
                                                          "final_train_cv", final_dir)
            candidate_searches.extend(final_searches.values())
            models_dir = output / "models"
            models_dir.mkdir()
            final_reports = {}
            for route in routes:
                model_id = route["model_id"]
                directory = models_dir / model_id
                directory.mkdir()
                chosen = final_selections[model_id]
                if chosen["candidate"] is None:
                    final_reports[model_id] = {"status": "incomplete_no_acceptable_candidate", "selection": chosen}
                    save_json(directory / "report.json", final_reports[model_id])
                    continue
                p, refit = refit_and_save(features, labels, list(range(len(train))),
                    [feature_dict(row) for row in validation], route, chosen["candidate"], directory, journal, "final_train_refit")
                report = {"status": "completed", "model_id": model_id,
                    "protocol": {"fit_partition": "train", "score_partition": "validation",
                        "features": list(FEATURES), "decision_threshold": 0.5, "seed": 5644,
                        "selection": route["selection"] + "; final selection uses original frozen TRAIN folds only"},
                    "audit": package["audit"], "code_sha256": config["source_sha256"]["run_sparse_comparison.py"],
                    "versions": config["versions"], "selection": chosen,
                    "training": config, "cv_results": final_searches[model_id],
                    "features": refit["selection"], "refit": refit,
                    "validation": validation_metrics(validation, p),
                    "validation_accuracy": float(accuracy_score([int(r["success"]) for r in validation], p >= 0.5)),
                    "producer_self_replay": refit["producer_self_replay"],
                    "limitations": [DISCLAIMER, ASSISTANCE, "Development validation only; historical test and private final never scored.",
                                    "Main effects only; no interactions, new simulations, causal feature-importance claim or learning curves."]}
                save_csv(directory / "validation_predictions.csv", prediction_rows(validation, p), FIELDS)
                save_json(directory / "feature_selection.json", refit["selection"])
                save_json(directory / "report.json", report)
                final_reports[model_id] = report
        oof = {}
        complete = {}
        for route in routes:
            model_id = route["model_id"]
            counts = coverage[model_id]
            outer_features = [record["refit"]["selection"] for record in outer_results[model_id] if record["status"] == "completed"]
            raw_stability = Counter(name for selection in outer_features for name in selection["selected_raw_features"])
            encoded_stability = Counter(name for selection in outer_features for name in selection["selected_names"])
            item = {"status": "completed" if np.all(counts == 1) else "incomplete",
                "covered_rows": int((counts == 1).sum()), "expected_rows": len(train),
                "coverage_by_train_local_row": counts.tolist(), "outer_fits": outer_results[model_id],
                "raw_selection_counts": dict(raw_stability), "encoded_selection_counts": dict(encoded_stability),
                "stability_scope": "Counts across overlapping outer refits, not independent repeated samples"}
            if item["status"] == "completed":
                item["metrics"] = complete_oof(train, predictions[model_id], counts)
                complete[model_id] = predictions[model_id]
                save_csv(output / f"{model_id}_oof_predictions.csv", prediction_rows(train, predictions[model_id]), FIELDS)
            oof[model_id] = item
        uncertainty = descriptive_bootstrap(train, complete)
        save_json(output / "oof_uncertainty.json", uncertainty)
        conclusions = {}
        for route in routes:
            model_id = route["model_id"]
            if model_id == FULL:
                continue
            final = final_reports[model_id]
            actual_fewer = (oof[model_id]["status"] == "completed" and final["status"] == "completed"
                and all(record["refit"]["selection"]["raw_count"] < len(FEATURES) for record in outer_results[model_id])
                and final["features"]["raw_count"] < len(FEATURES))
            difference = uncertainty["differences"].get(model_id)
            conclusions[model_id] = {"actual_outer_and_final_refits_use_fewer_raw_inputs": actual_fewer,
                "descriptive_log_loss_difference_vs_full": difference,
                "descriptive_fewer_features_within_loss_budget": bool(actual_fewer and difference is not None
                    and difference["estimate"] <= 0.01 and difference["descriptive_upper_bound_below_0_01"]),
                "scope": DISCLAIMER}
        report = {"status": "completed" if all(oof[r["model_id"]]["status"] == "completed"
                    and final_reports[r["model_id"]]["status"] == "completed" for r in routes) else "incomplete_routes",
            "protocol_id": plan["protocol_id"], "run_config": config, "outer_oof": oof,
            "final_models": final_reports, "descriptive_comparison": conclusions,
            "uncertainty_artifact": "oof_uncertainty.json", "elapsed_s": time.perf_counter() - started,
            "actual_fit_accounting": {
                "candidate_fold_attempts": sum(len(candidate["folds"]) for records in candidate_searches for candidate in records),
                "completed_candidate_folds": sum(fold["status"] == "completed" for records in candidate_searches
                    for candidate in records for fold in candidate["folds"]),
                "ineligible_zero_feature_folds": sum(fold["status"] == "ineligible_zero_features"
                    for records in candidate_searches for candidate in records for fold in candidate["folds"]),
                "outer_refits": sum(record["status"] == "completed" for records in outer_results.values() for record in records),
                "final_train_refits": sum(record["status"] == "completed" for record in final_reports.values())},
            "planned_fit_budget": plan["linear_fit_budget"], "scope": DISCLAIMER, "assistance": ASSISTANCE}
        save_json(output / "report.json", report)
        lines = ["# Exploratory nested sparse-feature comparison", "", DISCLAIMER, "", ASSISTANCE, "",
                 "TRAIN OOF scores below are development evidence, not validation or final-test scores.", "",
                 "| Route | OOF status | Raw inputs in final refit | OOF log loss | Validation accuracy |",
                 "| --- | --- | ---: | ---: | ---: |"]
        for route in routes:
            name = route["model_id"]
            final, item = final_reports[name], oof[name]
            lines.append(f"| {name} | {item['status']} | {final.get('features', {}).get('raw_count', 'not fitted')} | "
                         f"{item.get('metrics', {}).get('log_loss', 'not scored')} | {final.get('validation_accuracy', 'not scored')} |")
        lines += ["", "| Route | Actual refits all use fewer raw inputs | OOF loss difference vs full | Descriptive 95% interval | Within exploratory budget flag |",
                  "| --- | --- | ---: | --- | --- |"]
        for name, conclusion in conclusions.items():
            contrast = conclusion["descriptive_log_loss_difference_vs_full"]
            estimate = contrast["estimate"] if contrast is not None else "not scored"
            interval = f"[{contrast['lower']}, {contrast['upper']}]" if contrast is not None else "not scored"
            lines.append(f"| {name} | {conclusion['actual_outer_and_final_refits_use_fewer_raw_inputs']} | "
                         f"{estimate} | {interval} | {conclusion['descriptive_fewer_features_within_loss_budget']} |")
        lines += ["", "Only all-row OOF routes receive metrics/bootstrap contrasts. No acceptable sparse candidate means no fallback.",
                  "The 0.01 loss budget is exploratory, not an application-derived safety guarantee.",
                  "Actual outer/final raw counts, descriptive contrast flags and exact saved fold identities are in report.json.",
                  "Target dummies count as one raw input. Inner projections alone do not establish fewer-feature refits.", ""]
        with (output / "summary.md").open("x") as stream:
            stream.write("\n".join(lines))
        save_json(output / "artifact_hashes.json", {str(path.relative_to(output)): sha256(path.read_bytes())
            for path in sorted(output.rglob("*")) if path.is_file()})
        print(json.dumps({"status": report["status"], "output": str(output), "elapsed_s": report["elapsed_s"]}), flush=True)
        return report
    except Exception as error:
        save_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
            "error": str(error), "traceback": traceback.format_exc(), "elapsed_s": time.perf_counter() - started,
            "partial_outer_results": outer_results, "scope": "Partial journal/artifacts retained; not a completed experiment"})
        raise


def run_comparison(package, output, plan_path):
    """Apply the frozen numerical-failure and serial-CPU policy to the whole run."""
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.simplefilter("error", RuntimeWarning)
        return _run_comparison(package, output, plan_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/v1")
    parser.add_argument("--plan", type=Path, default=ROOT / "protocols/sparse_rf_exploration_v2.json")
    args = parser.parse_args()
    output = new_output(args.output)
    if output.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("Output cannot be inside the input data package")
    run_comparison(load_dataset(args.data_dir), output, args.plan)


if __name__ == "__main__":
    main()
