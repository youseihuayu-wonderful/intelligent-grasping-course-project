"""Bind completed TRAIN-CV evidence for a separate, unchanged-code refit phase.

This is an integrity check for our own reviewed run outputs, not authentication
of an arbitrary producer. No model or pickle is loaded here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .config import ROOT, candidates, digest, select_candidate

_JOB_FILES = ("job.json", "result.json", "execution.json", "warnings.json", "predictions.csv", "worker.log")
_IDENTITY_KEYS = ("protocol_sha256", "environment_lock_sha256", "versions", "tabicl_source",
                  "source_hashes", "data_audit", "platform", "thread_environment")


def summarize_cv(plan: dict, records: list[dict], elapsed_seconds: float) -> dict:
    parameters = candidates(plan)
    selected, summaries = select_candidate(
        records, expected_candidates=len(parameters), folds=plan["cross_validation"]["folds"])
    for record in records:
        if (record["kind"] != "fold" or record["query_split"] != "train"
                or record["parameters"] != parameters[record["candidate_index"]]):
            raise ValueError("CV records must be TRAIN fold results for the registered configurations")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError("CV elapsed time must be finite and nonnegative")
    for summary in summaries:
        summary["parameters"] = parameters[summary["candidate_index"]]
        summary["selected"] = summary["candidate_index"] == selected
    fixed = next(route for route in plan["routes"] if route["model_id"] == "tabicl_v2_fixed")
    return {"folds": records, "candidates": summaries, "selected_candidate_index": selected,
            "fixed_candidate_index": fixed["matching_tuned_candidate_index"],
            "unique_fold_adaptations": len(records), "cv_wall_time_seconds": elapsed_seconds}


def evidence_paths(plan: dict) -> list[str]:
    jobs = ["smoke"]
    jobs.extend(f"cv/candidate_{candidate:02d}/fold_{fold}"
                for candidate in range(len(candidates(plan)))
                for fold in range(plan["cross_validation"]["folds"]))
    return ["run_config.json", "cv_results.json", *(f"{job}/{name}" for job in jobs for name in _JOB_FILES)]


def seal_cv(directory: Path, plan: dict) -> str:
    """Hash immutable CV inputs/outputs; logs/status still being written are excluded."""
    from evaluate_models import save_json
    save_json(directory / "cv_evidence.json", {
        "schema_version": 1, "sha256": {relative: digest(directory / relative) for relative in evidence_paths(plan)}})
    return digest(directory / "cv_evidence.json")


def _identity(evidence: dict) -> dict:
    return {**{key: evidence[key] for key in _IDENTITY_KEYS},
            "checkpoint_sha256": evidence["checkpoint"]["sha256"]}


def _load(path: Path):
    return json.loads(path.read_text())


def load_cv_run(directory: Path, plan: dict, evidence: dict) -> tuple[dict, dict]:
    """Reject incomplete, changed, incompatible, or already-refitted source runs."""
    directory = Path(directory).resolve()
    status = _load(directory / "status.json")
    if (status.get("status") != "completed" or status.get("mode") != "cv_only"
            or status.get("full_train_adaptations") != 0 or status.get("validation_inspections") != []
            or status.get("models") != [] or (directory / "models").exists()):
        raise ValueError("Refitting requires a completed CV-only run with no validation inspection")
    manifest_path = directory / "cv_evidence.json"
    manifest_hash = digest(manifest_path)
    if manifest_hash != status.get("cv_evidence_sha256"):
        raise ValueError("CV evidence manifest hash mismatch")
    manifest = _load(manifest_path)
    if manifest.get("schema_version") != 1 or set(manifest.get("sha256", {})) != set(evidence_paths(plan)):
        raise ValueError("CV evidence must bind every registered smoke/fold artifact")
    for relative, expected in manifest["sha256"].items():
        path = directory / relative
        if not path.resolve().is_relative_to(directory) or digest(path) != expected:
            raise ValueError(f"CV artifact identity mismatch: {relative}")
    configuration = _load(directory / "run_config.json")
    if (configuration["mode"] != "cv_only" or configuration["protocol"] != plan
            or configuration["candidates"] != candidates(plan)
            or configuration["git"]["tracked_changes"] is not False
            or _identity(configuration["evidence"]) != _identity(evidence)):
        raise ValueError("CV source, protocol, data, checkpoint, environment or hardware differs")
    recorded = _load(directory / "cv_results.json")
    recomputed = summarize_cv(plan, recorded["folds"], recorded["cv_wall_time_seconds"])
    if recorded != recomputed:
        raise ValueError("CV selection or summaries differ from the complete fold records")
    if (status["selected_candidate_index"] != recorded["selected_candidate_index"]
            or status["fixed_candidate_index"] != recorded["fixed_candidate_index"]
            or status["unique_fold_adaptations"] != recorded["unique_fold_adaptations"]):
        raise ValueError("CV completion status disagrees with the selected configuration")
    expected_jobs = ["smoke"]
    for record in recorded["folds"]:
        relative = f"cv/candidate_{record['candidate_index']:02d}/fold_{record['fold_index']}"
        expected_jobs.append(relative)
        if _load(directory / relative / "result.json") != record:
            raise ValueError(f"CV aggregate differs from worker result: {relative}")
    if status["completed_jobs"] != expected_jobs:
        raise ValueError("CV completed-job inventory differs from the registered search")
    if _load(directory / "smoke/result.json") != status["smoke_result"]:
        raise ValueError("CV smoke evidence differs from its completion status")
    for relative in expected_jobs:
        result = _load(directory / relative / "result.json")
        execution = _load(directory / relative / "execution.json")
        if result["status"] != "completed" or execution["returncode"] != 0 or "reason" in execution:
            raise ValueError(f"CV contains unsuccessful worker evidence: {relative}")
    location = str(directory.relative_to(ROOT)) if directory.is_relative_to(ROOT) else str(directory)
    return recorded, {"directory": location, "source_revision": configuration["git"]["revision"],
                      "cv_evidence_sha256": manifest_hash,
                      "cv_results_sha256": manifest["sha256"]["cv_results.json"],
                      "smoke_result": status["smoke_result"]}
