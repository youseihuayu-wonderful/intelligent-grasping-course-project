"""Custodian evaluation: reviewed models -> label-free inputs -> pinned predictions -> labels.

No training, simulation collection, or access to a concrete sealed plan/seed.
Development rehearsal is explicitly distinct from an independent final result.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import re

from baseline import DATASET_SHA256, FEATURES, feature_dict, load_dataset
from evaluation_statistics import binary_metrics, calibration_statistics, condition_bootstrap
from final_model_review import load_reviewed_models, predict_models, runtime_versions

ROOT = Path(__file__).resolve().parent
POLICY = ROOT / "protocols/independent_test_v1/policy.json"
COMMITMENT = ROOT / "protocols/independent_test_v1/final_commitment.json"
PILOT = ROOT / "results/development_pilot_v1/dataset.csv"
PILOT_SHA256 = "9ebd410dee2d5eaa8fcda61c9ed792a67cbf17dcfe93b32abdd6f87bfc7a1445"
PILOT_INPUT_SHA256 = "8445474ea535a31722a1ff736e28dd5231fac483d5fb71055954a975e490476d"
IDENTITY = ("row_index", "trial_id", "group_id", "split")
INPUT_FIELDS = (*IDENTITY, *FEATURES)
LABEL_FIELDS = (*IDENTITY, "success")
PREDICTION_FIELDS = (*IDENTITY, "p_success", "predicted_success")
CONSTANT = "constant_train_prior"
SHA = re.compile(r"[0-9a-f]{64}\Z")
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
BATCH_KEYS = {"schema_version", "purpose", "protocol_id", "policy_sha256", "input_file",
              "inputs_sha256", "source_dataset_sha256", "collection_plan_sha256"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def payload(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decode_json(content):
    try:
        return json.loads(content, object_pairs_hook=unique_object,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid UTF-8 JSON") from error


def read_bytes(path):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), f"Expected regular nonsymlink file: {path}")
    return path.read_bytes()


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def read_csv(content, fields):
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""), strict=True)
        require(reader.fieldnames == list(fields), f"Expected exact CSV header: {','.join(fields)}")
        rows = list(reader)
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Invalid UTF-8 CSV") from error
    require(bool(rows), "CSV must not be empty")
    require(all(set(row) == set(fields) and all(isinstance(value, str) and value != "" for value in row.values())
                for row in rows), "Missing/extra CSV cells")
    return rows


def new_directory(path):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), "Output must be a new directory")
    resolved = path.resolve()
    for protected in ("data", "protocols", "submissions", "results/logistic_baseline_v1"):
        require(not resolved.is_relative_to((ROOT / protected).resolve()), "Output is inside protected repository inputs")
    path.mkdir(parents=True, exist_ok=False)
    return path


def public_policy():
    policy_bytes, commitment_bytes = read_bytes(POLICY), read_bytes(COMMITMENT)
    policy, commitment = decode_json(policy_bytes), decode_json(commitment_bytes)
    require(digest(policy_bytes) == commitment["policy_sha256"], "Published policy no longer matches final commitment")
    return policy, commitment


def development_source():
    content = read_bytes(PILOT)
    require(digest(content) == PILOT_SHA256, "Public development pilot hash mismatch")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""))
    rows = list(reader)
    require(len(rows) == 320 and all(row.get("role") == "development_pilot_only" for row in rows),
            "Expected the complete published development pilot")
    return rows


def prepare_development(output):
    """Export only the known public pilot, with separate feature and label files."""
    policy, commitment = public_policy()
    source = development_source()
    inputs = [{name: row[name] for name in INPUT_FIELDS} for row in source]
    labels = [{name: row[name] for name in LABEL_FIELDS} for row in source]
    require(all(row["success"] in {"0", "1"} for row in labels), "Pilot has a nonlabel")
    input_content = csv_bytes(inputs, INPUT_FIELDS)
    manifest = {"schema_version": 1, "purpose": "development", "protocol_id": policy["protocol_id"],
                "policy_sha256": commitment["policy_sha256"], "input_file": "inputs.csv",
                "inputs_sha256": digest(input_content), "source_dataset_sha256": PILOT_SHA256,
                "collection_plan_sha256": commitment["pilot_plan_sha256"]}
    validate_inputs(inputs, manifest, policy)
    output = new_directory(output)
    (output / "batch").mkdir()
    (output / "labels").mkdir()
    (output / "batch/inputs.csv").write_bytes(input_content)
    (output / "batch/manifest.json").write_bytes(payload(manifest))
    label_content = csv_bytes(labels, LABEL_FIELDS)
    (output / "labels/labels.csv").write_bytes(label_content)
    return {"purpose": "development", "rows": len(inputs), "batch": str(output / "batch"),
            "labels": str(output / "labels/labels.csv"), "labels_sha256": digest(label_content),
            "final_plan_opened": False, "new_simulation_trials": 0}


def validate_inputs(rows, manifest, policy):
    purpose = manifest["purpose"]
    require(purpose in {"development", "independent_final"}, "Unknown evaluation purpose")
    role = "pilot" if purpose == "development" else "final"
    spec = policy[role]
    require(len(rows) == spec["planned_attempts"], "Incomplete or extra batch rows")
    seen_ids, seen_indices, groups = set(), set(), defaultdict(list)
    families = set(policy["family_mass_levels_kg"])
    for row in rows:
        index = int(row["row_index"])
        require(str(index) == row["row_index"] and index >= 0 and index not in seen_indices,
                "Repeated/noncanonical row_index")
        seen_indices.add(index)
        require(row["trial_id"] not in seen_ids, "Duplicate trial_id")
        seen_ids.add(row["trial_id"])
        require(row["split"] == spec["split"], "Batch purpose/split mismatch")
        features = feature_dict(row)
        family = features["target"]
        require(family in families and bool(row["group_id"].strip()), "Invalid family or group")
        expected_prefix = f"{policy['protocol_id']}.{role}.{family}_"
        require(row["trial_id"].startswith(expected_prefix), "Wrong trial namespace; development/historical data cannot become final")
        match = re.fullmatch(re.escape(expected_prefix) + r"(\d{2})\.control_([0-7])\.draw_([01])", row["trial_id"])
        require(match is not None and int(match[1]) < spec["groups_per_family"], "Malformed trial identity")
        require(features["scale"] in policy["scale_levels"]
                and features["mass_kg"] in policy["family_mass_levels_kg"][family]
                and features["sliding_friction"] in policy["sliding_friction_levels"], "Out-of-domain object properties")
        for name, levels in policy["control_levels"].items():
            require(features[name] in levels, f"Out-of-domain command: {name}")
        groups[row["group_id"]].append((row, features, match))
    require(seen_indices == set(range(len(rows))), "Batch row indices must cover its complete canonical range")
    require(len(groups) == spec["condition_groups"], "Wrong condition-group count")
    family_groups = Counter()
    family_controls = defaultdict(set)
    contexts = defaultdict(set)
    conditions = set()
    for grouped in groups.values():
        require(len(grouped) == 16, "Each condition must contain all 16 paired trials")
        row, first, _ = grouped[0]
        context = tuple(first[name] for name in ("target", "scale", "mass_kg", "sliding_friction"))
        condition = row["trial_id"].split(".control_")[0]
        require(condition not in conditions, "One condition was split across groups")
        conditions.add(condition)
        require(all(tuple(features[name] for name in ("target", "scale", "mass_kg", "sliding_friction")) == context
                    and item["trial_id"].split(".control_")[0] == condition for item, features, _ in grouped),
                "Group crosses conditions or physical contexts")
        require({(int(match[2]), int(match[3])) for _, _, match in grouped}
                == set(itertools.product(range(8), range(2))), "Missing/repeated paired command or error draw")
        distinct_commands = set()
        for control in range(8):
            commands = {tuple(features[name] for name in policy["control_levels"])
                        for _, features, match in grouped if int(match[2]) == control}
            require(len(commands) == 1, "Paired draws must share command settings")
            distinct_commands.update(commands)
        require(len(distinct_commands) == 8, "A condition requires eight distinct candidate commands")
        family_controls[first["target"]].update(distinct_commands)
        family_groups[first["target"]] += 1
        contexts[first["target"]].add(context[1:])
    require(dict(family_groups) == {family: spec["groups_per_family"] for family in families}, "Incomplete family strata")
    if purpose == "independent_final":
        for family in families:
            require(contexts[family] == set(itertools.product(policy["scale_levels"],
                    policy["family_mass_levels_kg"][family], policy["sliding_friction_levels"])),
                    "Final batch does not cover the complete declared property grid")
        pool = set(itertools.product(*policy["control_levels"].values()))
        require(all(family_controls[family] == pool for family in families),
                "Final families do not cover the full declared command pool")
    return {"rows": len(rows), "groups": len(groups), "family_groups": dict(family_groups)}


def parse_batch(manifest_bytes, input_bytes):
    manifest = decode_json(manifest_bytes)
    require(isinstance(manifest, dict) and set(manifest) == BATCH_KEYS and type(manifest["schema_version"]) is int
            and manifest["schema_version"] == 1, "Invalid batch manifest schema")
    policy, commitment = public_policy()
    require(manifest["protocol_id"] == policy["protocol_id"] and manifest["policy_sha256"] == commitment["policy_sha256"],
            "Batch policy identity mismatch")
    require(manifest["input_file"] == "inputs.csv" and SHA.fullmatch(manifest["inputs_sha256"]) is not None
            and manifest["inputs_sha256"] == digest(input_bytes), "Input byte commitment mismatch")
    purpose = manifest["purpose"]
    require(purpose in {"development", "independent_final"}, "Unknown batch purpose")
    role = "pilot" if purpose == "development" else "final"
    require(manifest["collection_plan_sha256"] == commitment[f"{role}_plan_sha256"], "Wrong public plan commitment")
    if purpose == "development":
        require(manifest["source_dataset_sha256"] == PILOT_SHA256
                and digest(input_bytes) == PILOT_INPUT_SHA256,
                "Development rehearsal must use the unchanged complete public pilot")
    else:
        require(isinstance(manifest["source_dataset_sha256"], str)
                and SHA.fullmatch(manifest["source_dataset_sha256"]) is not None
                and manifest["source_dataset_sha256"] not in {PILOT_SHA256, DATASET_SHA256},
                "Final export requires a distinct collection source identity")
    rows = read_csv(input_bytes, INPUT_FIELDS)
    summary = validate_inputs(rows, manifest, policy)
    return manifest, rows, summary


def training_prior():
    package = load_dataset(ROOT / "data/v1")
    train = [row for row in package["rows"] if row["split"] == "train"]
    return sum(int(row["success"]) for row in train) / len(train)


def implementation_identity():
    return {name: digest(read_bytes(ROOT / name)) for name in
            ("final_evaluation.py", "final_model_review.py", "final_model_worker.py",
             "evaluation_statistics.py", "baseline.py")}


def validate_review_roster(registry):
    """Bind schema-2 execution to the explicit pre-outcome model amendment."""
    if registry.get("schema_version") != 2:
        return
    amendment = registry.get("roster_amendment")
    require(isinstance(amendment, dict), "Schema-2 inference requires a reviewed roster amendment")
    require(registry.get("roster_amendment_sha256") == digest(payload(amendment)),
            "Roster amendment identity mismatch")
    _, commitment = public_policy()
    entries = registry["models"]
    require(amendment.get("policy_sha256") == commitment["policy_sha256"]
            and amendment.get("dataset_v1_sha256") == DATASET_SHA256
            and amendment.get("cv_sha256") == digest(read_bytes(ROOT / "data/v1/cv_manifest.json")),
            "Roster amendment dataset, CV or original policy mismatch")
    require(amendment.get("model_ids") == [entry["model_id"] for entry in entries]
            and amendment.get("artifact_sha256") == {
                entry["model_id"]: entry["artifact_sha256"] for entry in entries},
            "Reviewed model set differs from the frozen roster")
    require(amendment.get("features") == list(FEATURES)
            and amendment.get("fit_partition") == "train"
            and amendment.get("decision_threshold") == 0.5
            and amendment.get("threshold_tie_class") == 1,
            "Roster amendment prediction contract mismatch")


def predict(batch, review, review_sha256, output, *, model_root=ROOT, reference=CONSTANT):
    """No labels argument and no new-label file reads in this stage."""
    batch = Path(batch)
    manifest_bytes, inputs_bytes = read_bytes(batch / "manifest.json"), read_bytes(batch / "inputs.csv")
    manifest, rows, summary = parse_batch(manifest_bytes, inputs_bytes)
    reviewed = load_reviewed_models(review, expected_sha256=review_sha256,
                                    model_root=model_root, purpose=manifest["purpose"])
    entries = reviewed["registry"]["models"]
    try:
        ids = [entry["model_id"] for entry in entries]
        require(all(MODEL_ID.fullmatch(name) for name in ids) and CONSTANT not in ids, "Invalid/reserved model ID")
        validate_review_roster(reviewed["registry"])
        if manifest["purpose"] == "independent_final":
            policy, _ = public_policy()
            require(set(policy["evaluation"]["model_ids"]).issubset(ids),
                    "Final review is missing a preregistered primary model; review a protocol amendment rather than substituting")
            require(reviewed["registry"].get("schema_version") == 2,
                    "Independent-final inference requires the explicit frozen model roster")
        require(reference == CONSTANT or reference in ids, "Reference must be declared before labels are joined")
        probabilities = predict_models(reviewed, rows)
        require(set(probabilities) == set(ids), "Every reviewed model must produce predictions")
    finally:
        for entry in reviewed["models"]:
            close = getattr(entry["model"], "close", None)
            if callable(close):
                close()
    prior = training_prior()
    output = new_directory(output)
    snapshots = {"batch.json": manifest_bytes, "inputs.csv": inputs_bytes,
                 "review.json": payload(reviewed["registry"])}
    # Preserve the exact reviewed bytes, not a reserialized approximation of its pinned identity.
    review_bytes = read_bytes(review)
    require(digest(review_bytes) == review_sha256, "Review changed during inference")
    snapshots["review.json"] = review_bytes
    locked_models = []
    for index, entry in enumerate(entries):
        model_id = entry["model_id"]
        values = probabilities[model_id]
        require(len(values) == len(rows), "Incomplete model predictions")
        predictions = []
        for row, value in zip(rows, values, strict=True):
            value = float(value)
            require(math.isfinite(value) and 0 <= value <= 1, "Invalid model probability")
            predictions.append({**{name: row[name] for name in IDENTITY}, "p_success": value,
                                "predicted_success": int(value >= 0.5)})
        filename = f"predictions_{index:03d}.csv"
        content = csv_bytes(predictions, PREDICTION_FIELDS)
        snapshots[filename] = content
        locked_models.append({"model_id": model_id, "output_kind": entry["output_kind"],
                              "artifact_sha256": entry["artifact_sha256"], "file": filename,
                              "sha256": digest(content)})
    lock = {"schema_version": 1, "purpose": manifest["purpose"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "probability_class": 1, "decision_threshold": 0.5, "reference": reference,
            "train_prior": prior, "train_dataset_sha256": DATASET_SHA256, "batch_summary": summary,
            "files": {name: digest(content) for name, content in snapshots.items()}, "models": locked_models,
            "review_sha256": review_sha256, "implementation_sha256": implementation_identity(),
            "metric_runtime": runtime_versions()}
    for filename, content in snapshots.items():
        with (output / filename).open("xb") as stream:
            stream.write(content)
    lock_bytes = payload(lock)
    with (output / "prediction_lock.json").open("xb") as stream:
        stream.write(lock_bytes)
    for path in output.iterdir():
        path.chmod(0o444)
    return {"purpose": manifest["purpose"], **summary, "models": ids, "prediction_directory": str(output),
            "lock_sha256": digest(lock_bytes), "labels_joined": False, "models_trained": 0,
            "final_plan_opened": False, "new_simulation_trials": 0}


def locked_predictions(directory, expected_sha256):
    require(isinstance(expected_sha256, str) and SHA.fullmatch(expected_sha256), "An externally retained lock SHA-256 is required")
    directory = Path(directory)
    lock_bytes = read_bytes(directory / "prediction_lock.json")
    require(digest(lock_bytes) == expected_sha256, "Prediction lock commitment mismatch")
    lock = decode_json(lock_bytes)
    require(lock.get("schema_version") == 1 and lock.get("probability_class") == 1
            and lock.get("decision_threshold") == 0.5, "Invalid prediction lock contract")
    require(lock.get("implementation_sha256") == implementation_identity(),
            "Implementation changed after predictions were locked")
    require(lock.get("metric_runtime") == runtime_versions(), "Metric runtime changed after prediction lock")
    model_entries = lock["models"]
    require(isinstance(model_entries, list) and bool(model_entries), "No locked models")
    expected_files = {"batch.json", "inputs.csv", "review.json"} | {f"predictions_{i:03d}.csv" for i in range(len(model_entries))}
    require(set(lock["files"]) == expected_files, "Lock has missing/extra prediction snapshots")
    snapshots = {}
    for name in sorted(expected_files):
        content = read_bytes(directory / name)
        require(digest(content) == lock["files"][name], f"Locked file changed: {name}")
        snapshots[name] = content
    manifest, rows, summary = parse_batch(snapshots["batch.json"], snapshots["inputs.csv"])
    require(lock["purpose"] == manifest["purpose"] and lock["batch_summary"] == summary, "Lock/batch purpose or support mismatch")
    require(lock["review_sha256"] == digest(snapshots["review.json"]), "Locked review identity mismatch")
    registry = decode_json(snapshots["review.json"])
    require(registry["purpose"] == manifest["purpose"], "Review purpose mismatch")
    validate_review_roster(registry)
    reviewed = {entry["model_id"]: entry for entry in registry["models"]}
    ids = [entry["model_id"] for entry in model_entries]
    require(len(ids) == len(set(ids)) and set(ids) == set(reviewed) and CONSTANT not in ids, "Locked model set mismatch")
    require(lock["train_dataset_sha256"] == DATASET_SHA256 and lock["train_prior"] == training_prior(), "Training-prior baseline mismatch")
    require(lock["reference"] == CONSTANT or lock["reference"] in ids, "Unknown locked reference")
    by_model = {CONSTANT: [lock["train_prior"]] * len(rows)}
    identity_by_id = {row["trial_id"]: tuple(row[name] for name in IDENTITY) for row in rows}
    for index, entry in enumerate(model_entries):
        model_id = entry["model_id"]
        filename = f"predictions_{index:03d}.csv"
        require(entry["file"] == filename and entry["sha256"] == lock["files"][filename]
                and entry["artifact_sha256"] == reviewed[model_id]["artifact_sha256"]
                and entry["output_kind"] == reviewed[model_id]["output_kind"], "Locked model provenance mismatch")
        predictions = read_csv(snapshots[filename], PREDICTION_FIELDS)
        mapped = {}
        for row in predictions:
            trial = row["trial_id"]
            require(trial in identity_by_id and trial not in mapped and tuple(row[name] for name in IDENTITY) == identity_by_id[trial],
                    "Prediction row identity mismatch")
            value = float(row["p_success"])
            require(math.isfinite(value) and 0 <= value <= 1 and row["predicted_success"] == str(int(value >= 0.5)),
                    "Invalid probability or threshold decision")
            if entry["output_kind"] == "deterministic":
                require(value in (0, 1), "Deterministic prediction is not binary")
            mapped[trial] = value
        require(set(mapped) == set(identity_by_id), "Missing/extra locked predictions")
        by_model[model_id] = [mapped[row["trial_id"]] for row in rows]
    return lock, rows, by_model


def score(predictions, lock_sha256, labels, labels_sha256, output):
    # Deliberately authenticate every prediction snapshot BEFORE reading any new labels.
    lock, rows, probabilities = locked_predictions(predictions, lock_sha256)
    require(isinstance(labels_sha256, str) and SHA.fullmatch(labels_sha256), "Approved label-file SHA-256 is required")
    label_content = read_bytes(labels)
    require(digest(label_content) == labels_sha256, "Label-file commitment mismatch")
    label_rows = read_csv(label_content, LABEL_FIELDS)
    identities = {row["trial_id"]: tuple(row[name] for name in IDENTITY) for row in rows}
    joined = {}
    for row in label_rows:
        trial = row["trial_id"]
        require(trial in identities and trial not in joined and tuple(row[name] for name in IDENTITY) == identities[trial],
                "Label row identity mismatch")
        require(row["success"] in {"0", "1"}, "Invalid/nonlabel attempt blocks complete evaluation")
        joined[trial] = row["success"]
    require(set(joined) == set(identities), "Missing/extra labels block complete evaluation")
    truth = [{**row, "success": joined[row["trial_id"]]} for row in rows]
    metrics = {name: binary_metrics([row["success"] for row in truth], values) for name, values in probabilities.items()}
    uncertainty = condition_bootstrap(truth, probabilities, reference=lock["reference"],
                                      resamples=2000, seed=5644, partition=lock["purpose"])
    kinds = {entry["model_id"]: entry["output_kind"] for entry in lock["models"]}
    kinds[CONSTANT] = "probability"
    calibration = {name: calibration_statistics([row["success"] for row in truth], values)
                   for name, values in probabilities.items() if kinds[name] == "probability"}
    errors = []
    for model_id, values in probabilities.items():
        for row, value in zip(truth, values, strict=True):
            if int(value >= 0.5) != int(row["success"]):
                errors.append({"model_id": model_id, **row, "p_success": value,
                               "predicted_success": int(value >= 0.5),
                               "error_type": "missed_failure" if row["success"] == "0" else "missed_success"})
    output = new_directory(output)
    report = {"schema_version": 1, "purpose": lock["purpose"], "status": "completed_locked_prediction_evaluation",
              "scope": "Public development rehearsal, NOT independent final evidence" if lock["purpose"] == "development"
                       else "Scoring of a custodian-exported collected batch; not certification of collection or training history",
              "lock_sha256": lock_sha256, "labels_sha256": labels_sha256, "labels_joined_after_lock_verification": True,
              "batch_summary": lock["batch_summary"], "class_support": dict(Counter(row["success"] for row in truth)),
              "model_output_kinds": kinds, "metrics": metrics, "reference": lock["reference"],
              "probability_ranking_models": sorted(name for name in metrics if kinds[name] == "probability"),
              "models_trained": 0, "new_simulation_trials": 0, "concrete_final_plan_opened": False,
              "limits": ["Hashes bind reviewed bytes, not honesty, model safety, or a human review.",
                         "External custody of the expected review/lock/label commitments is required.",
                         "Deterministic 0/1 outputs are not calibrated probabilities; their probability losses are descriptive only.",
                         "Development labels are already public; this rehearsal proves plumbing, not blinded generalization.",
                         "No model selection, parameter update, threshold tuning, or retries are performed during scoring."]}
    (output / "report.json").write_bytes(payload(report))
    (output / "uncertainty.json").write_bytes(payload(uncertainty))
    (output / "calibration.json").write_bytes(payload(calibration))
    error_fields = ("model_id", *INPUT_FIELDS, "success", "p_success", "predicted_success", "error_type")
    (output / "errors.csv").write_bytes(csv_bytes(errors, error_fields))
    lines = ["# Locked-prediction evaluation", "", f"Purpose: **{lock['purpose']}**", "", report["scope"], "",
             "| Model | Output | Log loss | Brier | ROC-AUC | Balanced accuracy | Failure recall |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name in sorted(metrics):
        values = ["null" if metrics[name][key] is None else f"{metrics[name][key]:.6f}"
                  for key in ("log_loss", "brier", "roc_auc", "balanced_accuracy", "failure_recall")]
        lines.append(f"| {name} | {kinds[name]} | " + " | ".join(values) + " |")
    lines += ["", "Deterministic outputs are not included in probability-model rankings.",
              "The 2,000 paired family-stratified whole-group bootstrap draws are descriptive.",
              "No training, new physics trials, private plan reads, or final-test tuning occurred.", ""]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-development", help="Export only the pinned public 320-row pilot")
    prepare.add_argument("--output", required=True, type=Path)
    infer = commands.add_parser("predict", help="Infer approved models without new labels and lock all outputs")
    infer.add_argument("--batch", required=True, type=Path)
    infer.add_argument("--review", required=True, type=Path)
    infer.add_argument("--review-sha256", required=True)
    infer.add_argument("--model-root", type=Path, default=ROOT)
    infer.add_argument("--reference", default=CONSTANT)
    infer.add_argument("--output", required=True, type=Path)
    scoring = commands.add_parser("score", help="Verify externally retained commitments, then join labels")
    scoring.add_argument("--predictions", required=True, type=Path)
    scoring.add_argument("--lock-sha256", required=True)
    scoring.add_argument("--labels", required=True, type=Path)
    scoring.add_argument("--labels-sha256", required=True)
    scoring.add_argument("--output", required=True, type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    function = {"prepare-development": prepare_development, "predict": predict, "score": score}[command]
    result = function(**args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
