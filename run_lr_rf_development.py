"""Rehearse reviewed LR + original RF on the public pilot; never train or run final."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from final_evaluation import (ROOT, digest, locked_predictions, new_directory, payload,
                              predict, prepare_development, read_bytes, score)
from prepare_lr_rf_models import prepare_models

REVIEW = ROOT / "protocols/final_evaluation/lr_rf_development_review.json"
REVIEW_PIN = ROOT / "protocols/final_evaluation/lr_rf_development_review.sha256"
APPROVED = {
    "logistic_reference": "487a03486b52b84613015c4d2ae9aa805b808557286821485f34db1582e7300d",
    "random_forest": "9f8dfa3244a2a13dec90665f9c0c5ddd0f9284d91bdba457095926c16d5caa47",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def approved_review():
    """Use a separately committed custodian pin, not a hash supplied by a model producer."""
    expected = read_bytes(REVIEW_PIN).decode("ascii").strip()
    require(re.fullmatch(r"[0-9a-f]{64}", expected) is not None, "Invalid committed review pin")
    content = read_bytes(REVIEW)
    require(digest(content) == expected, "Committed development review changed")
    registry = json.loads(content)
    require(registry.get("purpose") == "development", "This runner authorizes development only")
    entries = registry.get("models", [])
    require(len(entries) == 2 and {item["model_id"]: item["artifact_sha256"] for item in entries} == APPROVED,
            "This rehearsal permits only the known LR reference and original candidate-8 RF")
    require(all(item["output_kind"] == "probability" for item in entries), "Expected two probability models")
    return expected


def destinations(model_cache, output, commitment):
    cache, output, commitment = Path(model_cache), Path(output), Path(commitment)
    require(not any(path.is_symlink() for path in (cache, output, commitment)),
            "Cache, output and commitment paths cannot be symlinks")
    require(not output.exists() and not output.is_symlink(), "Rehearsal output must be new")
    require(not commitment.exists() and not commitment.is_symlink(), "External commitment file must be new")
    cache, output, commitment = cache.resolve(), output.resolve(), commitment.resolve()
    require(not output.is_relative_to(cache) and not cache.is_relative_to(output),
            "Model cache and rehearsal output must be disjoint")
    require(not commitment.is_relative_to(output) and not commitment.is_relative_to(cache),
            "Retain the commitment outside the mutable prediction/output and model directories")
    require(not output.is_relative_to(commitment) and not cache.is_relative_to(commitment),
            "Commitment file cannot be an ancestor of a work directory")
    for protected in ("data", "protocols", "submissions", "results/logistic_baseline_v1"):
        directory = (ROOT / protected).resolve()
        require(not output.is_relative_to(directory) and not commitment.is_relative_to(directory),
                "Do not write inside frozen repository inputs")
    return cache, output, commitment


def write_new(path, value):
    with Path(path).open("xb") as stream:
        stream.write(payload(value))


def run(model_cache, output, commitment, *, offline=False):
    cache, output, commitment = destinations(model_cache, output, commitment)
    review_sha = approved_review()
    assets = prepare_models(cache, offline=offline)
    output = new_directory(output)
    stages = []
    prepared = prepare_development(output / "export")
    require(prepared["purpose"] == "development" and prepared["rows"] == 320,
            "Expected the complete public development pilot")
    stages.append({"stage": "prepare_public_pilot", "completed_at_utc": datetime.now(timezone.utc).isoformat()})
    predicted = predict(output / "export/batch", REVIEW, review_sha, output / "predictions",
                        model_root=cache, reference="logistic_reference")
    require(set(predicted["models"]) == set(APPROVED) and not predicted["labels_joined"],
            "Both models must predict before label joining")
    lock, _, _ = locked_predictions(output / "predictions", predicted["lock_sha256"])
    commitment_record = {
        "schema_version": 1, "purpose": "development",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "review_sha256": review_sha, "prediction_lock_sha256": predicted["lock_sha256"],
        "labels_sha256": prepared["labels_sha256"], "inputs_sha256": lock["files"]["inputs.csv"],
        "models": APPROVED, "rows": predicted["rows"], "groups": predicted["groups"],
        "retained_outside_predictions_before_score": True,
        "public_before_labels": False,
        "notice": "Already-public development labels; local lock custody rehearsal, not public preregistration or blind testing.",
    }
    commitment.parent.mkdir(parents=True, exist_ok=True)
    write_new(commitment, commitment_record)
    commitment.chmod(0o444)
    commitment_sha = digest(payload(commitment_record))
    stages.append({"stage": "predict_and_retain_external_lock", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "prediction_lock_sha256": predicted["lock_sha256"], "external_commitment_sha256": commitment_sha})
    # Use the retained values; do not calculate a replacement lock from a mutable bundle.
    retained_bytes = read_bytes(commitment)
    require(digest(retained_bytes) == commitment_sha, "External commitment changed before scoring")
    retained = json.loads(retained_bytes)
    report = score(output / "predictions", retained["prediction_lock_sha256"],
                   output / "export/labels/labels.csv", retained["labels_sha256"], output / "scored")
    stages.append({"stage": "join_labels_and_score", "completed_at_utc": datetime.now(timezone.utc).isoformat()})
    fields = ["model", "accuracy", "balanced_accuracy", "failure_recall", "roc_auc", "brier", "log_loss"]
    with (output / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, metrics in sorted(report["metrics"].items()):
            matrix = metrics["confusion_matrix"]
            writer.writerow({"model": name, "accuracy": (matrix[0][0] + matrix[1][1]) / 320,
                             **{key: metrics[key] for key in fields[2:]}})
    record = {
        "status": "completed_public_lr_rf_rehearsal", "purpose": "development",
        "rows_per_model": predicted["rows"], "groups": predicted["groups"],
        "models": list(APPROVED), "reference": "logistic_reference",
        "stages": stages, "external_commitment_sha256": commitment_sha,
        "external_commitment_filename": commitment.name, "review_sha256": review_sha,
        "model_materialization": {key: value for key, value in assets.items() if key != "model_root"},
        "prepare": {key: value for key, value in prepared.items() if key not in {"batch", "labels"}},
        "predict": {key: value for key, value in predicted.items() if key != "prediction_directory"},
        "class_support": report["class_support"], "metrics": report["metrics"],
        "entry_source_sha256": {name: digest(read_bytes(ROOT / name)) for name in
                                ("run_lr_rf_development.py", "prepare_lr_rf_models.py")},
        "models_trained": 0, "new_simulation_trials": 0, "sealed_final_inputs_accessed": False,
        "limits": ["Public 320-row development pilot, not the 640-row validation audit or a new final test.",
                   "The historical LR searched three C values; original RF searched twelve configurations. This is not an equal-budget superiority experiment.",
                   "Only development-purpose inference is approved; source/byte review does not prove historical training or universal pickle safety.",
                   "The external lock was retained locally before score, not published before already-public labels."]}
    write_new(output / "run_record.json", record)
    write_new(output / "evidence_manifest.json", {
        "schema_version": 1, "excludes_self": True,
        "files": {path.relative_to(output).as_posix(): digest(read_bytes(path))
                  for path in sorted(output.rglob("*")) if path.is_file()},
        "external_commitment_sha256": commitment_sha})
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--commitment", type=Path, required=True, help="New record outside the result/model directories")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.model_cache, args.output, args.commitment, offline=args.offline)
    print(json.dumps({key: result[key] for key in ("status", "rows_per_model", "groups", "models",
                                                  "class_support", "models_trained", "new_simulation_trials",
                                                  "sealed_final_inputs_accessed")}, indent=2))


if __name__ == "__main__":
    main()
