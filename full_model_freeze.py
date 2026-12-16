"""Maintainer-reviewed model freeze; public development only, never final collection.

Preparing a registry is an authorization act after source review, not a safe way
of accepting arbitrary pickles. Large artifacts remain in an external cache.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from baseline import DATASET_SHA256, FEATURES, load_dataset
from evaluation_submission import load_submission
from final_evaluation import (ROOT, digest, payload, predict, prepare_development,
                              public_policy, score, validate_review_roster)
from final_model_review import load_reviewed_models

MODEL_IDS = (
    "logistic", "lasso_logistic", "random_forest", "rule_proxy",
    "l1_logistic_main", "l1_logistic_interactions", "xgboost_baseline", "xgboost",
    "tabicl_v2_fixed", "tabicl_v2_tuned",
)
ROLES = {
    "logistic": "Historical three-C L2 reference; not the planned twelve-C route",
    "lasso_logistic": "Squared-loss LASSO selector followed by L2 logistic; not direct L1 logistic",
    "random_forest": "Original published candidate 8; not the Windows candidate 4 reproduction",
    "rule_proxy": "TRAIN-fitted logistic on the physical proxy; not a deterministic physics oracle",
    "l1_logistic_main": "Matt main-effects L1 route; frozen C=0.1",
    "l1_logistic_interactions": "Matt numeric-interaction L1 route; frozen C=0.3",
    "xgboost_baseline": "Diagnostic fixed baseline; not validation-selected",
    "xgboost": "TRAIN-CV-selected candidate 1",
    "tabicl_v2_fixed": "Diagnostic fixed eight-ensemble configuration",
    "tabicl_v2_tuned": "TRAIN-CV-selected candidate 9; primary TabICL route despite fixed route's lower validation loss",
}
INVENTORIES = ("handoffs/model_artifact_inventory_v1.json",
               "handoffs/tabicl_v2_artifact_inventory_v1.json")


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload(value))


def materialize_submission(model_id, locations, *, model_root, directory):
    """Rebind reviewed files to explicit roots, including aliased macOS /tmp."""
    bases = {"repository": ROOT.resolve(), "model_cache": Path(model_root).resolve()}
    files = {}
    for kind, location in locations.items():
        base = bases[location["base"]]
        relative = Path(location["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Input locations must stay within their declared root")
        target = (base / relative).resolve()
        if not target.is_relative_to(base):
            raise ValueError("Input location escapes its declared root")
        files[kind] = {"path": os.path.relpath(target, Path(directory).resolve()),
                       "sha256": location["sha256"]}
    destination = Path(directory) / f"{model_id}.json"
    new_json(destination, {"schema_version": 1, "model_id": model_id,
                          "probability_class": 1, "files": files})
    return destination


def close_models(reviewed):
    for entry in reviewed["models"]:
        close = getattr(entry["model"], "close", None)
        if callable(close):
            close()


def prepare(model_root, output, reviewed_by, core_python=None,
            xgboost_python=None, tabicl_python=None):
    """Bind reviewed exact artifacts, original evidence, roles and runtime paths."""
    model_root, output = Path(model_root), Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new freeze directory; previous evidence is never overwritten")
    if not reviewed_by.strip():
        raise ValueError("An actual maintainer review identity is required")
    _, commitment = public_policy()
    if commitment["status"] != "planned_not_collected_private_inputs_withheld":
        raise ValueError("A new model freeze must precede independent-final collection")
    package = load_dataset(ROOT / "data/v1")
    rows = [row for row in package["rows"] if row["split"] == "validation"]
    inventory = {}
    for name in INVENTORIES:
        value = json.loads((ROOT / name).read_text(encoding="utf-8"))
        for entry in value["models"]:
            if entry["model_id"] in inventory:
                raise ValueError("Duplicate inventory model")
            inventory[entry["model_id"]] = entry
    if set(inventory) != set(MODEL_IDS):
        raise ValueError("Incomplete or unexpected full-model inventory")
    locations = json.loads((ROOT / "handoffs/full_model_input_locations_v1.json").read_text())["models"]
    if set(locations) != set(MODEL_IDS):
        raise ValueError("Incomplete model input locations")
    submission_directory = output.parent / (output.name + ".validation-submissions")
    runtime_overrides = {"core": core_python, "xgboost": xgboost_python, "tabicl": tabicl_python}
    models, provenance = [], {}
    for model_id in MODEL_IDS:
        entry = inventory[model_id]
        submission = materialize_submission(
            model_id, locations[model_id], model_root=model_root, directory=submission_directory)
        accepted = load_submission(submission, rows, package["audit"])
        manifest = json.loads(submission.read_text(encoding="utf-8"))
        if accepted["model_id"] != model_id:
            raise ValueError("Submission model ID differs from reviewed inventory")
        if manifest["files"]["model_artifact"]["sha256"] != entry["artifact_sha256"]:
            raise ValueError("Prediction evidence and inference artifact differ")
        if file_hash(model_root / entry["artifact_path"]) != entry["artifact_sha256"]:
            raise ValueError("External inference artifact differs from reviewed inventory")
        for relative, expected in entry.get("archived_source_files", {}).items():
            archived = (model_root / relative).resolve()
            if not archived.is_relative_to(model_root.resolve()) or file_hash(archived) != expected:
                raise ValueError("Historical source archive differs from its reviewed hash")
        model = {key: entry[key] for key in (
            "model_id", "output_kind", "artifact_path", "artifact_sha256",
            "source_files", "environment", "python_executable", "import_paths")}
        profile = ("tabicl" if model_id.startswith("tabicl_") else
                   "xgboost" if model_id.startswith("xgboost") else "core")
        if runtime_overrides[profile] is not None:
            # Preserve the venv launcher symlink; resolving it would lose sys.prefix.
            model["python_executable"] = str(Path(runtime_overrides[profile]).absolute())
        model["artifact_format"] = entry.get("artifact_format", "joblib")
        model["worker_timeout_seconds"] = entry.get("worker_timeout_seconds", 60)
        if model["artifact_format"] == "tabicl_bundle":
            model["query_batch_size"] = 128
        models.append(model)
        report = accepted["source_report"]
        provenance[model_id] = {
            "role": ROLES[model_id], "submission_sha256": file_hash(submission),
            "original_evidence_files": manifest["files"],
            "protocol": report["protocol"], "selection": report["selection"],
            "reported_versions": report["versions"],
            "original_run_metadata": report.get("run", report.get("provenance", {})),
            "training_code_revision": {
                "kind": "exact content-addressed training entry plus preserved original run metadata",
                "sha256": manifest["files"]["training_code"]["sha256"],
                "retroactive_training_time_git_commit_claimed": False,
            },
            "inference_source_inventory_sha256": digest(payload(entry["source_files"])),
            "archived_source_files_not_imported": entry.get("archived_source_files", {}),
            "source_history_limits": entry.get("source_history_limits", {}),
        }
    amendment = {
        "schema_version": 1, "amendment_id": "full_model_freeze_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_sha256": commitment["policy_sha256"],
        "final_plan_sha256": commitment["final_plan_sha256"],
        "dataset_v1_sha256": DATASET_SHA256,
        "cv_sha256": file_hash(ROOT / "data/v1/cv_manifest.json"),
        "features": list(FEATURES), "fit_partition": "train", "fit_rows": 2560,
        "decision_threshold": 0.5, "threshold_tie_class": 1,
        "calibration": "none; no new fitting, calibration or threshold selection",
        "model_ids": list(MODEL_IDS),
        "artifact_sha256": {entry["model_id"]: entry["artifact_sha256"] for entry in models},
        "roles_and_provenance": provenance,
        "reference": "logistic", "primary_metric": "log_loss",
        "runtime_execution": {
            "tabicl_query_rows": 128,
            "tabicl_context": "Unchanged complete 2560-row frozen TRAIN context",
            "tabicl_restoration": "Cold restore per consecutive query chunk, including final partial chunk",
            "deadline_scope": "per child invocation, not the complete future 3840-row batch",
            "parameters_device_precision_caching": "unchanged from each fitted artifact",
            "rss_limit_enforced_by_this_loader": False,
        },
        "scope": "Same-domain classifier probability comparison, not a new physical-control policy or real-robot evidence",
        "provenance_amendment": [
            "Direct L1 routes do not replace the original squared-loss LASSO-plus-L2 route.",
            "Historical three-C L2 remains a disclosed reference; it is not a matched twelve-candidate search.",
            "Matt/Ben accepted objects are maintainer repair runs; retain original producer evidence separately.",
            "Content-addressed pre-fit repair snapshots identify repaired training sources; no retroactive training-time Git commit is claimed.",
            "Missing original Matt logs/full-precision CV coefficients and original Ben environment are not reconstructed.",
            "TabICL uses immutable PR8 8b4b106 source and the original source-bound bundles; unrelated uncommitted work is excluded.",
            "All model roles are fixed before independent-final collection; no validation-based switching between fixed and selected variants.",
        ],
        "new_fits": 0, "new_cv_searches": 0, "final_inputs_opened": False,
    }
    registries = {}
    for purpose in ("development", "independent_final"):
        registry = {"schema_version": 2, "purpose": purpose, "reviewed_by": reviewed_by,
                    "roster_amendment": amendment,
                    "roster_amendment_sha256": digest(payload(amendment)), "models": models}
        validate_review_roster(registry)
        registries[purpose] = registry
    # Every artifact, source and runtime must pass without any deserialization.
    # The second registry differs only in purpose, not the checked runtime entries.
    candidate = output.parent / (output.name + ".review-preflight.json")
    new_json(candidate, registries["development"])
    reviewed = load_reviewed_models(candidate, expected_sha256=file_hash(candidate),
                                    model_root=model_root, purpose="development")
    close_models(reviewed)
    output.mkdir(parents=True, exist_ok=False)
    for purpose, registry in registries.items():
        new_json(output / f"{purpose}_review.json", registry)
    new_json(output / "roster_amendment.json", amendment)
    retained = {
        "status": "reviewed_runtime_and_submission_preflight_passed_not_final_results",
        "model_ids": list(MODEL_IDS), "reviewed_by": reviewed_by,
        "development_review_sha256": file_hash(output / "development_review.json"),
        "independent_final_review_sha256": file_hash(output / "independent_final_review.json"),
        "roster_amendment_sha256": digest(payload(amendment)),
        "original_policy_sha256": commitment["policy_sha256"],
        "final_plan_sha256": commitment["final_plan_sha256"],
        "validation_submission_directory": str(submission_directory),
        "new_fits": 0, "final_inputs_opened": False,
    }
    new_json(output / "retained_review_commitments.json", retained)
    return retained


def rehearse(freeze, model_root, output, review_sha256):
    """Real ten-model inference on the unchanged public pilot; no private test."""
    freeze, output = Path(freeze), Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new rehearsal directory; retain earlier attempts")
    retained = json.loads((freeze / "retained_review_commitments.json").read_text())
    if review_sha256 != retained["development_review_sha256"]:
        raise ValueError("Externally retained review commitment differs from the freeze record")
    development_bytes = (freeze / "development_review.json").read_bytes()
    if digest(development_bytes) != review_sha256:
        raise ValueError("Reviewed registry changed before the rehearsal")
    final_registry = {**json.loads(development_bytes), "purpose": "independent_final"}
    final_sha = digest(payload(final_registry))
    if (retained["independent_final_review_sha256"] != final_sha
            or file_hash(freeze / "independent_final_review.json") != final_sha):
        raise ValueError("Final and development registry models or provenance differ")
    output.mkdir(parents=True, exist_ok=False)
    prepare_development(output / "public_export")
    label_path = output / "public_export/labels/labels.csv"
    source_label_sha256 = file_hash(label_path)
    new_json(output / "public_label_commitment_before_inference.json",
             {"labels_sha256": source_label_sha256, "purpose": "public_development_only"})
    inference = predict(output / "public_export/batch", freeze / "development_review.json",
                        review_sha256, output / "predictions",
                        model_root=model_root, reference="logistic")
    # Retain the lock outside the mutable prediction bundle before score opens labels.
    custody = {"purpose": "public_development_only", "lock_sha256": inference["lock_sha256"],
               "labels_sha256": source_label_sha256,
               "review_sha256": review_sha256}
    new_json(output / "retained_prediction_commitments.json", custody)
    result = score(output / "predictions", custody["lock_sha256"], label_path,
                   custody["labels_sha256"], output / "scores")
    expected = set(MODEL_IDS) | {"constant_train_prior"}
    if set(result["metrics"]) != expected or result["batch_summary"]["rows"] != 320:
        raise ValueError("Incomplete all-model public rehearsal")
    conclusion = {
        "status": "passed_model_freeze_and_public_rehearsal",
        "models": list(MODEL_IDS), "fitted_routes": len(MODEL_IDS),
        "scoring_routes_with_train_prior": len(expected),
        "rows_per_model": 320, "raw_model_predictions": 320 * len(MODEL_IDS),
        "review_commitments": retained, "prediction_commitments": custody,
        "models_trained": 0, "new_simulation_trials": 0,
        "independent_final_opened_or_scored": False,
        "independent_final_status": "ready_for_custodian_controlled_collection_and_prediction_not_executed",
        "limits": [
            "No claim of perfect correctness, final-test performance, or safe arbitrary-pickle loading.",
            "Public pilot labels were already available; this is not blinded generalization evidence.",
            "No teammate PR was merged or modified, and no remote push is performed by this entry.",
            "Formal collection must retain its existing plan, all attempts, nonlabels and audit evidence.",
            "Keep review and prediction commitments outside the corresponding mutable bundles.",
        ],
    }
    new_json(output / "acceptance_conclusion.json", conclusion)
    return conclusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparing = commands.add_parser("prepare")
    preparing.add_argument("--model-root", required=True, type=Path)
    preparing.add_argument("--output", required=True, type=Path)
    preparing.add_argument("--reviewed-by", required=True)
    preparing.add_argument("--core-python", type=Path)
    preparing.add_argument("--xgboost-python", type=Path)
    preparing.add_argument("--tabicl-python", type=Path)
    rehearsal = commands.add_parser("rehearse")
    rehearsal.add_argument("--freeze", required=True, type=Path)
    rehearsal.add_argument("--model-root", required=True, type=Path)
    rehearsal.add_argument("--output", required=True, type=Path)
    rehearsal.add_argument("--review-sha256", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    result = {"prepare": prepare, "rehearse": rehearse}[command](**args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
