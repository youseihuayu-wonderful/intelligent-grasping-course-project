"""Audit two pinned RF artifacts on public validation data; never fit a model."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import urllib.request
import warnings

from baseline import FEATURES, feature_dict, load_dataset, validation_metrics
from evaluate_models import new_output
from evaluation_submission import load_submission
from evaluation_uncertainty import grouped_bootstrap
from rf_audit_cv import audit_cv

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocols/rf_reproduction_audit_v1.json"
REPOSITORY = "youseihuayu-wonderful/intelligent-grasping-course-project"
ORIGINAL = "original_published_rf"
FRANCO = "franco_x86_reproduction"
RUN = "published/franco/results/random_forest_rerun_v1"
SOURCE_FILES = ("audit_rf_reproduction.py", "rf_audit_cv.py", "rf_audit_replay.py",
                "baseline.py", "evaluate_models.py", "evaluation_submission.py",
                "evaluation_uncertainty.py", "pyproject.toml", "uv.lock")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative_path(value):
    require(isinstance(value, str) and value and "\\" not in value and "\x00" not in value,
            "Evidence paths must be portable relative paths")
    path = PurePosixPath(value)
    require(not path.is_absolute() and not PureWindowsPath(value).drive
            and all(part not in {".", ".."} for part in value.split("/")),
            "Evidence paths cannot escape the cache")
    return path


def cache_path(cache, relative):
    path = cache.joinpath(*relative_path(relative).parts)
    require(path.resolve().is_relative_to(cache.resolve()) and not path.is_symlink(),
            "Evidence cache paths cannot escape through symlinks")
    return path


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    require(protocol["schema_version"] == 1 and protocol["repository"] == REPOSITORY,
            "Unsupported audit protocol")
    require(set(protocol["models"]) == {ORIGINAL, FRANCO}, "Expected the two pinned RF artifacts")
    seen = set()
    for item in protocol["files"]:
        relative_path(item["file"])
        relative_path(item["repository_path"])
        require(item["file"] not in seen, "Duplicate evidence cache path")
        seen.add(item["file"])
        require(re.fullmatch(r"[0-9a-f]{40}", item["revision"]) is not None
                and item["revision"] in protocol["commits"].values(), "Unpinned evidence revision")
        require(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is not None
                and type(item["bytes"]) is int and item["bytes"] > 0, "Invalid evidence digest/size")
        expected = (f"https://raw.githubusercontent.com/{REPOSITORY}/"
                    f"{item['revision']}/{item['repository_path']}")
        require(item["url"] == expected, "Evidence URL differs from its pinned repository path")
    require(len(seen) == 38, "Pinned evidence inventory must contain 38 files")
    return protocol


def runtime_versions(protocol):
    versions = {name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "scikit-learn", "joblib")}
    require(list(sys.version_info[:2]) == protocol["runtime"]["python_major_minor"],
            "Use the lockfile's Python 3.12 environment")
    require(all(version == protocol["runtime"][name] for name, version in versions.items()),
            "Audit dependencies differ from the lockfile; run uv sync --locked")
    return {"python": sys.version.split()[0], **versions}


def locations(cache, output):
    cache, output = Path(cache).resolve(), new_output(output).resolve()
    require(not cache.is_relative_to(output) and not output.is_relative_to(cache),
            "Evidence cache and result directory must be disjoint")
    require(not cache.is_relative_to(ROOT) and not ROOT.is_relative_to(cache),
            "Keep the dedicated evidence cache outside the repository and its ancestors")
    require(not (cache / ".git").exists(), "A repository checkout is not a dedicated evidence cache")
    return cache, output


def fetch_inputs(cache, files, *, offline):
    """Verify existing bytes, or exclusively create missing files; never overwrite."""
    checked = []
    for item in files:
        path = cache_path(cache, item["file"])
        if not path.exists():
            require(not offline, f"Offline evidence missing: {item['file']}")
            path.parent.mkdir(parents=True, exist_ok=True)
            created = False
            try:
                with path.open("xb") as destination:
                    created = True
                    request = urllib.request.Request(item["url"], headers={"User-Agent": "grasp-rf-audit/1"})
                    with urllib.request.urlopen(request, timeout=30) as source:
                        received = 0
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            received += len(block)
                            require(received <= item["bytes"], "Download exceeds the pinned byte count")
                            destination.write(block)
                require(path.stat().st_size == item["bytes"] and digest(path) == item["sha256"],
                        "Downloaded evidence does not match its pinned hash/size")
            except Exception:
                if created:
                    path.unlink()
                raise
        require(path.is_file() and path.stat().st_size == item["bytes"]
                and digest(path) == item["sha256"],
                f"Cached evidence hash/size mismatch: {item['file']}; existing file left untouched")
        checked.append({"file": item["file"], "bytes": item["bytes"],
                        "sha256": item["sha256"], "passed": True})
    return checked


def producer_hashes(cache, inventory):
    index = json.loads((cache / RUN / "artifact_hashes.json").read_text(encoding="utf-8"))
    checked, seen = [], set()
    for name, expected in index.items():
        windows = PureWindowsPath(name)
        require(not windows.drive and not windows.is_absolute(), "Invalid producer artifact path")
        relative = f"{RUN}/{windows.as_posix()}"
        relative_path(relative)
        require(relative not in seen and relative in inventory, "Unknown or duplicate indexed artifact")
        seen.add(relative)
        require(inventory[relative]["sha256"] == expected, "Producer artifact index disagrees with pinned bytes")
        checked.append({"file": relative, "sha256": expected, "passed": True})
    require(len(checked) == 14, "Expected fourteen producer-indexed artifacts")
    return checked


def bounded_submission(cache, spec, inventory, rows, package_audit):
    path = cache_path(cache, spec["manifest"])
    require(spec["manifest"] in inventory, "Submission is not a pinned input")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for entry in manifest["files"].values():
        resolved = (path.parent / entry["path"]).resolve()
        require(resolved.is_relative_to(cache), "Submission artifact escapes the evidence cache")
        relative = resolved.relative_to(cache).as_posix()
        require(relative in inventory and inventory[relative]["sha256"] == entry["sha256"],
                "Submission artifact differs from pinned evidence")
    submission = load_submission(path, rows, package_audit)
    selection = submission["source_report"]["selection"]
    require(selection["candidate_index"] == spec["candidate_index"]
            and selection["max_depth"] == spec["max_depth"], "Submission selected candidate differs")
    return submission, manifest


def compare_predictions(rows, probabilities):
    original, franco = probabilities[ORIGINAL], probabilities[FRANCO]
    differences, original_only, franco_only = [], 0, 0
    for row, old, new in zip(rows, original, franco, strict=True):
        old_label, new_label, truth = int(old >= 0.5), int(new >= 0.5), int(row["success"])
        if old_label != new_label:
            original_only += old_label == truth
            franco_only += new_label == truth
            differences.append({**{key: row[key] for key in ("row_index", "trial_id", "group_id", "success", *FEATURES)},
                                "original_p_success": old, "franco_p_success": new,
                                "original_decision": old_label, "franco_decision": new_label,
                                "correct_model": "original" if old_label == truth else "franco"})
    return differences, {
        "different_probabilities": sum(a != b for a, b in zip(original, franco, strict=True)),
        "mean_absolute_probability_difference": sum(abs(a-b) for a, b in zip(original, franco, strict=True)) / len(rows),
        "max_absolute_probability_difference": max(abs(a-b) for a, b in zip(original, franco, strict=True)),
        "different_decisions": len(differences), "original_only_correct": original_only,
        "franco_only_correct": franco_only,
    }


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def audit(cache, output, *, offline=False, replay=False):
    cache, output = locations(cache, output)
    protocol = load_protocol()
    runtime = runtime_versions(protocol)
    checked = fetch_inputs(cache, protocol["files"], offline=offline)
    inventory = {item["file"]: item for item in checked}
    indexed = producer_hashes(cache, inventory)
    package = load_dataset(ROOT / "data/v1")
    rows = [row for row in package["rows"] if row["split"] == "validation"]
    support = {"rows": len(rows), "groups": len({row["group_id"] for row in rows}),
               "successes": sum(int(row["success"]) for row in rows)}
    support["failures"] = support["rows"] - support["successes"]
    require(support == protocol["validation_support"], "Validation support differs from the fixed cohort")
    cv = audit_cv(cache, package)
    models, probabilities, replay_requests = {}, {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for name, spec in protocol["models"].items():
            submission, manifest = bounded_submission(cache, spec, inventory, rows, package["audit"])
            p = submission["probabilities"]
            metrics = validation_metrics(rows, p)
            matrix = metrics["confusion_matrix"]
            models[name] = {"declared_model_id": submission["model_id"], "strict_package_passed": True,
                            "metrics": metrics, "accuracy": (matrix[0][0]+matrix[1][1])/len(rows),
                            "selection": submission["source_report"]["selection"],
                            "declared_training_versions": submission["source_report"]["versions"],
                            "source_manifest": spec["manifest"], "files": manifest["files"]}
            probabilities[name] = p
            artifact = manifest["files"]["model_artifact"]
            replay_requests[name] = {"path": (cache / spec["manifest"]).parent / artifact["path"],
                                     "sha256": artifact["sha256"], "max_depth": spec["max_depth"]}
        uncertainty = grouped_bootstrap(rows, probabilities, **protocol["bootstrap"])
    differences, contrast = compare_predictions(rows, probabilities)
    output.mkdir(parents=True, exist_ok=False)
    replay_record = {"status": "not_requested", "models": {}}
    if replay:
        from rf_audit_replay import replay_models
        replay_record = replay_models(replay_requests, [feature_dict(row) for row in rows], output / "replay")
        for name, result in replay_record["models"].items():
            predicted = result["p_success"]
            validation_metrics(rows, predicted)
            maximum = max(abs(a-b) for a, b in zip(predicted, probabilities[name], strict=True))
            require(maximum <= 1e-12, "Saved model disagrees with its submitted probability CSV")
            result["rows"] = len(rows)
            result["max_absolute_probability_difference"] = maximum
            result["all_decisions_match"] = all((a >= .5) == (b >= .5) for a, b in zip(predicted, probabilities[name], strict=True))
            require(result["all_decisions_match"], "Saved model decisions disagree with submitted CSV")
    write_json(output / "replay_record.json", replay_record)
    write_json(output / "source_cv_review.json", cv)
    write_json(output / "input_integrity.json", {"protocol_sha256": digest(PROTOCOL), "files": checked,
                                               "producer_artifact_index": indexed,
                                               "frozen_repository_data_sha256": package["audit"]["sha256"]})
    write_json(output / "paired_uncertainty.json", uncertainty["summary"])
    with (output / "comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["model", "accuracy", "balanced_accuracy", "failure_recall", "roc_auc", "brier", "log_loss"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, model in models.items():
            writer.writerow({"model": name, "accuracy": model["accuracy"],
                             **{key: model["metrics"][key] for key in fields[2:]}})
    with (output / "disagreements.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["row_index", "trial_id", "group_id", "success", *FEATURES, "original_p_success",
                  "franco_p_success", "original_decision", "franco_decision", "correct_model"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(differences)
    conclusion = {
        "status": "accepted_as_secondary_rf_reproduction" if replay else "passed_source_cv_and_prediction_checks_replay_not_run",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(), "scope": protocol["scope"],
        "source_commits": protocol["commits"], "critical_consistency_defects_found": [],
        "collected_files_verified": len(checked), "producer_artifact_hashes_verified": len(indexed),
        "validation_support": support, "cv_candidates": cv["candidate_count"],
        "cv_fold_records": cv["fold_records"], "distinct_selected_training_refits_recorded": cv["distinct_refits"],
        "saved_models_replayed": len(replay_record["models"]),
        "max_replay_probability_error": max((item["max_absolute_probability_difference"] for item in replay_record["models"].values()), default=None),
        "models": models, "prediction_comparison": contrast,
        "paired_log_loss_difference": uncertainty["summary"]["differences"][FRANCO]["log_loss"],
        "audit_runtime": runtime, "audit_protocol_sha256": digest(PROTOCOL),
        "audit_source_sha256": {name: digest(ROOT / name) for name in SOURCE_FILES},
        "required_interpretation": [
            "These are same-development-validation classification metrics, not fresh physical grasp-success rates.",
            "A difference interval containing zero proves neither superiority nor equivalence.",
            "The two reproduced objective folders reuse one fitted forest, not two methods.",
            "Original candidate 8 remains the main RF reference; candidate 4 is secondary reproduction evidence."],
        "remaining_handoff": ["Supply original producer stdout/stderr or explicitly state they were not retained.",
                              "The physical-proxy implementation, comparisons and disagreement analysis in PR #4 remain separate work."],
        "limitations": [*cv["limits"],
            "Full original helper-source inventories were not independently matched; shared training-entry bytes are not proof of identical entire environments.",
            "Saved-model replay verifies inference for these rows, not exact historical training or platform-only causation.",
            "No independent Linux retraining evidence or new generalization assessment is supplied.",
            "Replay canaries demonstrate tested denials, not a formal sandbox security proof."],
        "audit_training_runs": 0, "audit_simulation_runs": 0, "historical_or_final_test_rows_scored": 0,
        "sealed_final_inputs_accessed": False, "training_sources_modified": False,
        "frozen_data_modified": False, "labels_or_ids_passed_to_replay_worker": False,
    }
    write_json(output / "audit_conclusion.json", conclusion)
    write_json(output / "evidence_manifest.json", {
        "schema_version": 1, "excludes_self": True,
        "files": {path.relative_to(output).as_posix(): digest(path)
                  for path in sorted(output.rglob("*")) if path.is_file()},
    })
    return conclusion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path, help="Dedicated external cache for SHA-pinned downloads")
    parser.add_argument("--output", required=True, type=Path, help="New result directory; existing outputs are refused")
    parser.add_argument("--offline", action="store_true", help="Require all pinned input files already cached")
    parser.add_argument("--replay", action="store_true", help="Also replay the two reviewed models in the macOS deny-default sandbox")
    args = parser.parse_args(argv)
    try:
        result = audit(args.cache_dir, args.output, offline=args.offline, replay=args.replay)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"RF audit failed ({type(error).__name__}): {error}\n")
    print(json.dumps({"status": result["status"], "input_files_verified": result["collected_files_verified"],
                      "cv_fold_records": result["cv_fold_records"], "validation_rows": result["validation_support"]["rows"],
                      "decision_disagreements": result["prediction_comparison"]["different_decisions"],
                      "saved_models_replayed": result["saved_models_replayed"],
                      "max_replay_probability_error": result["max_replay_probability_error"]}, indent=2))


if __name__ == "__main__":
    main()
