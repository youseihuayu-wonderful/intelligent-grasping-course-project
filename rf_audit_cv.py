"""Read-only consistency audit of the pinned RF producer's saved CV records.

Downloaded Python is parsed as data, never imported. This is not a training run
or proof of historical execution; artifact replay belongs to a separate audit.
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import ParameterGrid

from baseline import FEATURES, remap_cv


_RESULT = Path("published/franco/results/random_forest_rerun_v1")
_OBJECTIVES = {"random_forest": "log_loss", "random_forest_accuracy": "accuracy"}
_FIXED = {"bootstrap": True, "class_weight": None, "criterion": "gini",
          "n_estimators": 300, "n_jobs": 1, "random_state": 5644}
_GRID = {"max_depth": [8, 16, None], "max_features": ["sqrt", 1.0],
         "min_samples_leaf": [1, 5]}
_SOURCE_FILES = ("train_random_forest.py", "train_lasso.py", "lasso_features.py",
                 "baseline.py", "evaluate_models.py", "evaluation_submission.py",
                 "evaluation_uncertainty.py", "pyproject.toml", "uv.lock")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _journal(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value, label, upper=None):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
             f"Invalid finite nonnegative {label}")
    if upper is not None:
        _require(value <= upper, f"Out-of-range {label}")


def _feature_metadata(rows):
    names = sorted([*FEATURES[1:], *(f"target={name}" for name in
                                   {row["target"] for row in rows})])
    return {"raw_features": list(FEATURES), "raw_count": len(FEATURES),
            "represented_raw_features": list(FEATURES), "encoded_names": names,
            "encoded_count": len(names), "scaling": "none",
            "feature_selection": "none; all 11 allowed raw inputs"}


def _audit_folds(package, canonical, recorded):
    """Compare exact ordered identities, not just counts or set membership."""
    mapped = remap_cv(package["rows"], canonical)
    _require(mapped == package["cv"], "Canonical TRAIN-local CV mapping differs")
    train = [row for row in package["rows"] if row["split"] == "train"]
    expected, seen = [], Counter()
    for index, (fit_ids, score_ids) in enumerate(mapped):
        item = {"fold": index, "split": "train",
                "index_space": "global dataset row_index"}
        for side, ids in (("fit", fit_ids), ("score", score_ids)):
            item[f"{side}_train_local_indices"] = ids
            item[f"{side}_global_row_indices"] = [int(train[i]["row_index"]) for i in ids]
            item[f"{side}_trial_ids"] = [train[i]["trial_id"] for i in ids]
            item[f"{side}_group_ids"] = sorted({train[i]["group_id"] for i in ids})
        seen.update(score_ids)
        expected.append(item)
    _require(set(seen) == set(range(len(train))) and all(v == 1 for v in seen.values()),
             "Every TRAIN row must be held out exactly once")
    _require(recorded == expected, "Saved fold identities differ from canonical global/TRAIN-local folds")
    return train, mapped


def _audit_candidates(records, csv_records, events, grid, fold_features):
    _require(len(records) == len(grid) == 12, "Expected twelve CV candidates")
    expected_events, expected_csv = [], []
    for index, (record, parameters) in enumerate(zip(records, grid, strict=True)):
        _require(record["candidate_index"] == index and record["parameters"] == parameters,
                 "Candidate order or parameter grid differs")
        folds = record["folds"]
        _require(len(folds) == 3, "Candidate requires all three completed folds")
        row = {"candidate_index": index, **parameters}
        for fold_index, fold in enumerate(folds):
            _require(fold["fold"] == fold_index and fold["status"] == "completed",
                     "Fold index/status differs")
            _require(fold["features"] == fold_features[fold_index], "Fold feature metadata differs")
            for metric in ("log_loss", "accuracy"):
                _finite(fold[metric], f"fold {metric}", 1 if metric == "accuracy" else None)
                row[f"fold_{fold_index}_{metric}"] = fold[metric]
            for key in ("elapsed_fit_s", "elapsed_predict_and_score_s", "elapsed_s"):
                _finite(fold[key], key)
            expected_events.append({"event": "fold", "candidate_index": index,
                                    "parameters": parameters, **fold})
        for metric in ("log_loss", "accuracy"):
            key = f"mean_cv_{metric}"
            _finite(record[key], key, 1 if metric == "accuracy" else None)
            mean = float(np.mean([fold[metric] for fold in folds]))
            _require(math.isclose(record[key], mean, rel_tol=0, abs_tol=1e-15),
                     f"CV aggregate differs from its three folds: {key}")
            row[key] = record[key]
        expected_events.append({"event": "candidate", **record})
        expected_csv.append({key: "" if value is None else str(value) for key, value in row.items()})
    _require(csv_records == expected_csv, "CV CSV differs from CV JSON")
    _require(events == expected_events, "CV progress journal differs from completed CV records")


def _choose(records, objective):
    direction = 1 if objective == "log_loss" else -1
    return min(records, key=lambda record: (direction * record[f"mean_cv_{objective}"],
                                           record["candidate_index"]))


def _audit_source(source):
    """Check reviewed producer operations without executing downloaded code."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

    def contains(function, expression):
        expected = ast.dump(ast.parse(expression, mode="eval").body)
        _require(any(ast.dump(node) == expected for node in ast.walk(functions[function])),
                 f"Producer source operation differs: {function}")

    contains("make_pipeline", 'Pipeline([("vectorizer", DictVectorizer(sparse=False)), '
             '("forest", RandomForestClassifier(**route["fixed_parameters"], **parameters))])')
    contains("fit_fold", "model.fit([features[i] for i in train_ids], labels[train_ids])")
    contains("fit_fold", "success_probabilities(model, [features[i] for i in score_ids])")
    contains("fit_fold", "log_loss(labels[score_ids], probabilities, labels=[0, 1])")
    contains("fit_fold", "accuracy_score(labels[score_ids], probabilities >= 0.5)")
    contains("search_candidates", 'ParameterGrid(route["parameter_grid"])')
    contains("choose_candidate", 'min(records, key=lambda item: '
             '(direction * item[f"mean_cv_{objective}"], item["candidate_index"]))')
    contains("refit_winners", "model.fit(features, labels)")
    contains("run_training", '[row for row in package["rows"] if row["split"] == "train"]')
    contains("run_training", '[feature_dict(row) for row in train]')
    contains("run_training", 'search_candidates(features, labels, package["cv"], route, progress)')
    contains("run_training", "refit_winners(winners, features, labels, route, progress)")
    for function in ("fit_fold", "refit_winners", "run_training"):
        for warning in ("ConvergenceWarning", "RuntimeWarning"):
            contains(function, f'warnings.simplefilter("error", {warning})')
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in ("BASE_PLAN_SHA256", "PLAN_SHA256", "ROUTE_OBJECTIVES")}
    _require(constants["ROUTE_OBJECTIVES"] == _OBJECTIVES, "Producer objectives differ")
    return constants


def _audit_reports(result, records, winners, config, feature_metadata, refits, top):
    _require(set(top["routes"]) == set(_OBJECTIVES), "Summary route inventory differs")
    reports = {}
    for model_id, objective in _OBJECTIVES.items():
        report = _json(result / "models" / model_id / "report.json")
        winner = winners[model_id]
        selection = {**winner["parameters"], "candidate_index": winner["candidate_index"],
                     "objective": objective, "mean_cv_log_loss": winner["mean_cv_log_loss"],
                     "mean_cv_accuracy": winner["mean_cv_accuracy"]}
        _require(report["status"] == "completed" and report["model_id"] == model_id,
                 "Per-objective report is incomplete or misidentified")
        _require(report["method"] == config["route"]["method"], "Report RF method differs")
        _require(report["selection"] == selection, "Report selected candidate differs")
        _require(report["cv_results"] == records, "Report CV records differ")
        _require(report["run_configuration"] == config and report["audit"] == config["audit"],
                 "Report configuration or dataset audit differs")
        _require(report["versions"] == config["versions"] and
                 report["code_sha256"] == config["source_sha256"]["train_random_forest.py"],
                 "Report source/environment differs")
        _require(report["features"] == feature_metadata, "Refit feature metadata differs")
        selection_text = ("minimum mean TRAIN-CV log loss" if objective == "log_loss" else
                          "maximum mean TRAIN-CV probability-threshold accuracy")
        expected_protocol = {"fit_partition": "train", "score_partition": "validation",
                             "features": list(FEATURES), "decision_threshold": 0.5,
                             "threshold_tie_class": 1, "probability_class": 1, "seed": 5644,
                             "selection": selection_text + "; fixed 12 candidates and three frozen grouped folds; exact ties lowest candidate index"}
        _require(report["protocol"] == expected_protocol, "Report protocol differs")
        training = report["training"]
        expected_training = {"candidate_count": 12, "fold_pipeline_fit_attempts": 36,
                             "distinct_selected_pipeline_refits": 1, "shared_fit": True,
                             "shared_by_model_ids": list(_OBJECTIVES), "fit_partition": "train"}
        for key in ("source_revision", "source_sha256", "training_plan_sha256", "base_training_plan_sha256"):
            expected_training[key] = config[key]
        for key, value in expected_training.items():
            _require(training[key] == value, f"Report training record differs: {key}")
        _require(training["elapsed_refit_s"] == refits[0]["elapsed_s"], "Refit timing differs")
        for key in ("elapsed_cv_s", "elapsed_refit_s", "elapsed_validation_predict_s"):
            _finite(training[key], key)
        complexity = report["complexity"]
        _require(complexity["tree_count"] == 300, "Reported forest does not contain 300 trees")
        for key in ("nodes_per_tree", "leaves_per_tree", "depth_per_tree"):
            values = complexity[key]
            _require(len(values) == 300 and all(type(v) is int and v >= 1 for v in values),
                     "Invalid per-tree complexity record")
        depths = complexity["depth_per_tree"]
        _require(max(depths) <= winner["parameters"]["max_depth"] and
                 complexity["maximum_tree_depth"] == max(depths) and
                 complexity["mean_tree_depth"] == float(np.mean(depths)) and
                 complexity["total_nodes"] == sum(complexity["nodes_per_tree"]) and
                 complexity["total_leaves"] == sum(complexity["leaves_per_tree"]),
                 "Forest complexity aggregates differ")
        summary = {"report": f"models/{model_id}/report.json", "selection": selection,
                   "validation": report["validation"], "validation_accuracy": report["validation_accuracy"]}
        _require(top["routes"][model_id] == summary, "Summary differs from objective report")
        reports[model_id] = report
    first, second = reports.values()
    for key in ("features", "complexity", "validation", "validation_accuracy", "producer_self_replay", "training"):
        # Producer replay serialization timings can differ between the two artifacts.
        if key == "producer_self_replay":
            for field in ("model_sha256", "validation_rows", "max_probability_absolute_difference", "tolerance"):
                _require(first[key][field] == second[key][field], "Shared-refit replay records differ")
        else:
            _require(first[key] == second[key], f"Shared-refit reports disagree: {key}")


def _audit_cv(evidence_root, package):
    source, result = evidence_root / "source", evidence_root / _RESULT
    config = _json(result / "run_config.json")
    base_path = source / "protocols/model_training_v1.json"
    plan_path = source / "protocols/sparse_rf_exploration_v2.json"
    base, plan = _json(base_path), _json(plan_path)
    route = next(item for item in base["routes"] if item["model_id"] == "random_forest")
    _require(config["route"] == route and route["fixed_parameters"] == _FIXED and
             route["parameter_grid"] == _GRID and route["expected_candidates"] == 12 and
             route["estimator"] == "sklearn.ensemble.RandomForestClassifier", "RF route differs from pinned base grid")
    _require(config["source_revision"] == "7f52bc3d6c5b17fd2e73436ae02dbf95c38fc466",
             "Recorded producer revision differs")
    constants = _audit_source(source / "train_random_forest.py")
    _require((source / "train_random_forest.py").read_bytes() ==
             (evidence_root / "published/franco/train_random_forest.py").read_bytes(),
             "Published producer differs from recorded source")
    _require(set(config["source_sha256"]) == set(_SOURCE_FILES), "Source inventory differs")
    for name in _SOURCE_FILES:
        _require(config["source_sha256"][name] == _sha(source / name), f"Recorded source digest differs: {name}")
    _require(config["training_plan_sha256"] == constants["PLAN_SHA256"] == _sha(plan_path) and
             config["base_training_plan_sha256"] == constants["BASE_PLAN_SHA256"] ==
             plan["base_plan_sha256"] == _sha(base_path), "Source/config protocol hashes differ")
    _require(config["exploratory_protocol_id"] == plan["protocol_id"] == "sparse_rf_exploration_v2",
             "Exploratory protocol ID differs")
    _require(plan["fit_partition"] == "train" and plan["development_score_partition"] == "validation"
             and plan["seed"] == 5644 and plan["jobs"] == 1
             and plan["use_historical_test"] is False and plan["use_pilot"] is False
             and plan["open_private_final"] is False, "Exploratory scope differs")
    _require(config["search_jobs"] == config["estimator_jobs"] == 1, "Recorded job settings differ")
    _require(config["audit"] == package["audit"], "Recorded dataset audit differs")
    data = source / "data/v1"
    _require(_csv(data / "dataset.csv") == package["rows"], "Producer dataset rows differ")
    _require(_json(data / "manifest.json") == package["manifest"], "Producer dataset manifest differs")
    projected = [{key: row[key] for key in ("row_index", "trial_id", "group_id", "split")}
                 for row in package["rows"]]
    _require(_csv(data / "split_assignments.csv") == projected, "Producer split identities differ")
    for name, digest in package["audit"]["sha256"].items():
        _require(_sha(data / name) == digest, f"Producer frozen data digest differs: {name}")
    train, folds = _audit_folds(package, _json(data / "cv_manifest.json"), _json(result / "cv_folds.json"))
    _require(len(train) == base["data"]["fit_rows"] == 2560 and
             len({row["group_id"] for row in train}) == base["data"]["fit_condition_groups"] == 160,
             "TRAIN row/group counts differ")
    features = [_feature_metadata([train[i] for i in fit]) for fit, _ in folds]
    refit_features = _feature_metadata(train)
    _require(all(item["encoded_count"] == 15 for item in [*features, refit_features]),
             "Expected fifteen encoded RF inputs")
    records = _json(result / "cv_results.json")
    events = _journal(result / "cv_progress.jsonl")
    _audit_candidates(records, _csv(result / "cv_results.csv"), events, list(ParameterGrid(_GRID)), features)
    winners = {model: _choose(records, objective) for model, objective in _OBJECTIVES.items()}
    _require(_json(result / "selected_candidates.json") == winners, "Selected candidates violate CV objective/tie break")
    _require(all(winner["candidate_index"] == 4 for winner in winners.values()),
             "Pinned CV winner differs from candidate four")
    refits = _journal(result / "refit_progress.jsonl")
    _require(len(refits) == 2, "Expected exactly one refit plus one reuse")
    _finite(refits[0]["elapsed_s"], "refit elapsed_s")
    _require(refits == [
        {"event": "refit", "model_id": "random_forest", "candidate_index": 4,
         "status": "completed", "elapsed_s": refits[0]["elapsed_s"]},
        {"event": "refit_reused", "model_id": "random_forest_accuracy", "candidate_index": 4,
         "status": "completed"}], "Refit journal does not show one completed refit and reuse")
    top = _json(result / "report.json")
    _require(top["status"] == "completed" and top["candidate_count"] == 12 and
             top["fold_pipeline_fits"] == 36 and top["distinct_selected_pipeline_refits"] == 1
             and top["protocol_id"] == plan["protocol_id"], "Run summary differs")
    _finite(top["elapsed_s"], "run elapsed_s")
    _audit_reports(result, records, winners, config, refit_features, refits, top)
    capacities = [pool["num_threads"] for pool in config["threadpools"]]
    _require(all(type(value) is int and value >= 1 for value in capacities), "Invalid native thread capacities")
    winner = winners["random_forest"]
    return {"status": "passed", "candidate_count": 12, "fold_records": 36,
            "selected_candidate": winner["candidate_index"],
            "selected_parameters": winner["parameters"],
            "selected_mean_cv_log_loss": winner["mean_cv_log_loss"],
            "selected_mean_cv_accuracy": winner["mean_cv_accuracy"],
            "distinct_refits": 1, "refit_reuses": 1,
            "evidence": {"canonical_global_and_train_local_folds": True,
                         "train_rows_held_out_once": len(train),
                         "fit_rows": [len(fit) for fit, _ in folds],
                         "held_out_rows": [len(score) for _, score in folds],
                         "cv_journal_events": len(events), "refit_journal_events": len(refits),
                         "source_inventory_files": len(_SOURCE_FILES),
                         "source_parsed_not_executed": True,
                         "encoded_features": refit_features["encoded_names"],
                         "recorded_search_jobs": 1, "recorded_estimator_jobs": 1,
                         "recorded_native_threadpool_capacities": capacities,
                         "process_wide_single_threading_demonstrated": False,
                         "complete_console_evidence_supplied": False},
            "limits": ["Source and saved-record consistency do not prove historical training execution.",
                       "No complete stdout/stderr was supplied; structured journals cannot establish universal warning absence.",
                       "Recorded n_jobs=1 does not guarantee whole-process single threading; native pool capacities are not observed utilization.",
                       "No training, model deserialization, independent Linux run or sealed-test evaluation is performed by this CV audit."]}


def audit_cv(evidence_root: Path, package: dict) -> dict:
    """Audit pinned development evidence; reject inconsistent or malformed records."""
    try:
        return _audit_cv(Path(evidence_root), package)
    except (KeyError, TypeError, IndexError, StopIteration, OSError, SyntaxError) as error:
        raise ValueError(f"Malformed or missing RF audit evidence ({type(error).__name__})") from error
