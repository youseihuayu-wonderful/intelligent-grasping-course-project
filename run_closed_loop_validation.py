"""Prepare, freeze and execute the separate 200-opportunity closed-loop study."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import platform
import random
import secrets
import subprocess
import sys
import time

from closed_loop_policy import CONTROL_LEVELS, MODEL_SHA256, POLICIES, PROBABILITY_THRESHOLD


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "results/random_forest_v1/models/random_forest/model.joblib"
MODEL_REPORT = MODEL.with_name("report.json")
DATA_SHA256 = "d218aca702d21fcd0bfe55d60b8022939e732a33c5cb81e42cf07f319716064a"
CODE_FILES = (
    "closed_loop_policy.py", "closed_loop_physics.py", "closed_loop_analysis.py",
    "run_closed_loop_validation.py", "pilot_evidence_audit.py", "uv.lock", "pyproject.toml",
)
RUNTIME_VERSIONS = {
    "mujoco": "3.3.7", "numpy": "2.5.0", "scikit-learn": "1.9.1", "joblib": "1.6.0",
    "pillow": "12.3.0", "python-dotenv": "1.2.4",
}
FAMILY_MASSES = {
    "bowl": (0.06, 0.18, 0.30, 0.45), "bottle": (0.06, 0.18, 0.30, 0.45),
    "spoon": (0.015, 0.025, 0.040, 0.060), "glass": (0.080, 0.150, 0.250, 0.350),
    "pen": (0.005, 0.010, 0.020, 0.030),
}
PROPERTY_STRATA = (
    {"scale": 0.8, "mass_level": 0, "friction": 0.2},
    {"scale": 1.0, "mass_level": 1, "friction": 0.8},
    {"scale": 1.2, "mass_level": 2, "friction": 1.2},
    {"scale": 1.0, "mass_level": 3, "friction": 0.4},
)
POSE_BOUNDS = {"x_m": (0.475, 0.525), "y_m": (-0.100, -0.060), "yaw_rad": (-0.15, 0.15)}


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def native_source_hashes(source: Path) -> dict:
    expected = load(ROOT / "data/v1/source_environment.json")["input_sha256"]
    actual = {name: sha_file(source / name) for name in expected}
    mismatch = [name for name in expected if expected[name] != actual[name]]
    if mismatch:
        raise ValueError(f"Native inputs differ from frozen dataset environment: {mismatch}")
    # This pre-action extraction helper was not part of the native collector's manifest.
    actual["grasp_classifier_data.py"] = sha_file(source / "grasp_classifier_data.py")
    return actual


def runtime_fingerprint(source: Path) -> dict:
    versions = {name: importlib.metadata.version(name) for name in RUNTIME_VERSIONS}
    if versions != RUNTIME_VERSIONS:
        raise ValueError(f"Runtime does not match the frozen supplemental environment: {versions}")
    if sys.version_info[:2] != (3, 12):
        raise ValueError("The physical study requires Python 3.12")
    return {"python": sys.version, "platform": platform.platform(), "packages": versions,
            "native_input_sha256": native_source_hashes(source),
            "course_input_sha256": {name: sha_file(ROOT / name) for name in CODE_FILES}}


def historical_inputs(source: Path) -> tuple[set, set]:
    """Read only public input plans, never outcomes or the sealed final plan."""
    plans = [load(source / "results/grasp_classifier_five_objects_20261121/protocol.json"),
             load(ROOT / "protocols/independent_test_v1/pilot_plan.json")]
    poses, nuisance_seeds = set(), set()
    for plan in plans:
        for _, settings, metadata in plan["trials"]:
            poses.add(tuple(settings[key] for key in
                            ("target", "scale", "mass_kg", "sliding_friction", "x_m", "y_m", "yaw_rad")))
            nuisance_seeds.add(metadata["nuisance_seed"])
    return poses, nuisance_seeds


def sample_plan(seed_hex: str, historical_poses: set, used_seeds: set) -> dict:
    rng = random.Random(int(seed_hex, 16))
    conditions, pairs = [], []
    used_seeds = set(used_seeds)
    for target, mass_levels in FAMILY_MASSES.items():
        pose_values = {}
        for name, (low, high) in POSE_BOUNDS.items():
            bins = list(range(4))
            rng.shuffle(bins)
            pose_values[name] = [low + (index + rng.random()) * (high - low) / 4 for index in bins]
        for index, stratum in enumerate(PROPERTY_STRATA):
            condition_id = f"closed_loop_policy_v1.{target}_{index:02d}"
            settings = {"target": target, "scale": stratum["scale"],
                        "mass_kg": mass_levels[stratum["mass_level"]],
                        "sliding_friction": stratum["friction"],
                        **{name: values[index] for name, values in pose_values.items()}}
            pose = tuple(settings[key] for key in
                         ("target", "scale", "mass_kg", "sliding_friction", "x_m", "y_m", "yaw_rad"))
            if pose in historical_poses:
                # Never adapt or retry an input design after a collision.
                raise ValueError("New design exactly repeats a public historical condition")
            historical_poses.add(pose)
            conditions.append({"condition_id": condition_id, "target": target,
                               "stratum_index": index, "nominal_settings": settings})
            for draw in range(2):
                nuisance_seed = rng.randrange(2**32)
                if nuisance_seed in used_seeds:
                    raise ValueError("New design repeats a public nuisance seed")
                used_seeds.add(nuisance_seed)
                error_rng = random.Random(nuisance_seed)
                biases = {f"bias_{axis}_m": error_rng.uniform(-0.004, 0.004) for axis in "xyz"}
                pairs.append({"pair_id": f"{condition_id}.draw_{draw}",
                              "condition_id": condition_id, "target": target, "draw_index": draw,
                              "settings": settings | biases | {
                                  "descent_speed_m_s": 0.10, "opening_m": 0.08,
                                  "closing_force_n": 8.0, "close_trigger_m": 0.0},
                              "nuisance_seed": nuisance_seed, "model_sha256": MODEL_SHA256})
    return {"schema_version": 1, "protocol_id": "closed_loop_policy_v1", "seed_hex": seed_hex,
            "conditions": conditions, "pairs": pairs, "policy_names": list(POLICIES),
            "model_sha256": MODEL_SHA256, "bootstrap_replicates": 2000, "bootstrap_seed": 5644}


def prepare(source: Path, private_plan: Path, protocol_dir: Path) -> None:
    if private_plan.is_relative_to(ROOT):
        raise ValueError("The pre-collection concrete plan must be outside the shared repository")
    outputs = (private_plan, protocol_dir / "policy.json", protocol_dir / "commitment.json")
    if any(path.exists() for path in outputs):
        raise FileExistsError("A frozen plan/commitment already exists; never overwrite it")
    if sha_file(MODEL) != MODEL_SHA256 or sha_file(ROOT / "data/v1/dataset.csv") != DATA_SHA256:
        raise ValueError("Frozen predictor or data digest differs")
    environment = runtime_fingerprint(source)
    with (ROOT / "results/sparse_rf_validation_v2/comparison.csv").open(newline="") as stream:
        comparison = {row["model_id"]: row for row in csv.DictReader(stream)}
    eligible = ("logistic_full_v2", "random_forest")
    selected = min(eligible, key=lambda name: (float(comparison[name]["log_loss"]), eligible.index(name)))
    if selected != "random_forest":
        raise ValueError("Predeclared executed-full-feature model selection no longer selects RF")
    public_policy = {
        "protocol_id": "closed_loop_policy_v1", "schema_version": 1,
        "status": "frozen_before_physical_collection", "prepared_at_utc": utc_now(),
        "separate_from": "sealed independent_test_v1 classification-final study",
        "model_sha256": MODEL_SHA256, "model_path": str(MODEL.relative_to(ROOT)),
        "model_report_sha256": sha_file(MODEL_REPORT), "training_data_sha256": DATA_SHA256,
        "model_selection": {"objective": "minimum existing development-validation log loss",
                            "eligible_in_tie_order": list(eligible), "selected": selected,
                            "validation_log_loss": {name: float(comparison[name]["log_loss"]) for name in eligible},
                            "scope": "Currently executed full-feature primary pipelines; XGBoost is not trained. Sparse/ablation/accuracy-search duplicate routes are not additional primary pipelines."},
        "condition_count": 20, "conditions_per_family": 4, "draws_per_condition": 2,
        "policy_names": list(POLICIES), "planned_opportunities": 200,
        "property_strata": list(PROPERTY_STRATA), "family_mass_levels_kg": FAMILY_MASSES,
        "pose_bounds": POSE_BOUNDS, "pose_design": "Four-bin Latin hypercube independently per family and pose coordinate; one pose per property stratum. No outcome conditioning or class balancing.",
        "latent_error": {"axes": "xyz", "independent_uniform_bounds_m": [-0.004, 0.004],
                         "observability": "Excluded from every model input; identical draw across all five policies."},
        "candidate_levels_in_iteration_order": CONTROL_LEVELS, "candidate_count": 54,
        "fixed_controls": {"opening_m": 0.08, "closing_force_n": 8.0, "close_trigger_m": 0.0},
        "success_first": "Maximum predicted success probability, then lowest candidate index.",
        "speed_aware": {"minimum_probability_inclusive": PROBABILITY_THRESHOLD,
                        "order": ["maximum descent speed", "maximum probability", "lowest candidate index"],
                        "no_qualifier": "abstain; not a physical failure or success; retain the opportunity denominator"},
        "label_rule": "Original controller succeeded plus uninterrupted 2s bilateral force-qualified grip, clear of table, lift>=0.10m, relative position displacement<0.01m; dense 2ms reconstruction.",
        "pairing": "One settled scene per condition/draw; save and bit-exactly restore full mjSTATE_INTEGRATION before each attempted policy; one pre-action context for all scores.",
        "faults": "No retry or replacement; initialization/software/numerical faults are nonlabels and block a complete matched comparison.",
        "bootstrap": {"replicates": 2000, "seed": 5644, "unit": "whole condition group, family-stratified, both draws and all policies paired", "interpretation": "descriptive intervals only"},
        "runtime": environment,
        "runtime_difference": "NumPy 2.5.0 follows the frozen course predictor environment; original collector used NumPy 2.2.6. Native controller/assets and MuJoCo 3.3.7 are unchanged. Claims are limited to this recorded runtime.",
        "assistance": "Assistant-produced reproducible reference experiment, not an independently authored student submission.",
    }
    old_poses, old_seeds = historical_inputs(source)
    plan = sample_plan(secrets.token_hex(32), old_poses, old_seeds)
    save_json(protocol_dir / "policy.json", public_policy)
    protocol_sha = sha_file(protocol_dir / "policy.json")
    plan["protocol_sha256"] = protocol_sha
    for pair in plan["pairs"]:
        pair["protocol_sha256"] = protocol_sha
    save_json(private_plan, plan)
    commitment = {"protocol_id": plan["protocol_id"], "policy_sha256": protocol_sha,
                  "concrete_plan_sha256": sha_file(private_plan), "model_sha256": MODEL_SHA256,
                  "planned_conditions": 20, "planned_pairs": 40, "planned_opportunities": 200,
                  "concrete_plan_release": "Only after all recommendations and physical outcomes are locked.",
                  "historical_input_sources": "Public v1 and development-pilot input plans only; sealed final plan not opened."}
    save_json(protocol_dir / "commitment.json", commitment)
    print(json.dumps(commitment, indent=2), flush=True)


def verify_preflight(source: Path, private_plan: Path, protocol_dir: Path) -> tuple[dict, dict]:
    commitment = load(protocol_dir / "commitment.json")
    if sha_file(private_plan) != commitment["concrete_plan_sha256"]:
        raise ValueError("Concrete plan differs from the pre-action commitment")
    if sha_file(protocol_dir / "policy.json") != commitment["policy_sha256"]:
        raise ValueError("Policy differs from the pre-action commitment")
    policy, plan = load(protocol_dir / "policy.json"), load(private_plan)
    if (sha_file(MODEL) != commitment["model_sha256"] or commitment["model_sha256"] != MODEL_SHA256
            or sha_file(MODEL_REPORT) != policy["model_report_sha256"]
            or sha_file(ROOT / "data/v1/dataset.csv") != DATA_SHA256):
        raise ValueError("Frozen model, model report, or data changed")
    runtime = runtime_fingerprint(source)
    if runtime != policy["runtime"]:
        raise ValueError("Runtime or source changed after protocol freeze")
    if (plan["protocol_sha256"] != commitment["policy_sha256"]
            or len(plan["conditions"]) != 20 or len(plan["pairs"]) != 40
            or plan["policy_names"] != list(POLICIES)):
        raise ValueError("Plan is inconsistent with the 200-opportunity frozen design")
    return plan, runtime


def replay_predictions(evidence: Path, plan: dict) -> dict:
    import joblib
    from closed_loop_policy import candidate_predictions

    model = joblib.load(MODEL)
    maximum_difference = 0.0
    skipped = []
    for pair in plan["pairs"]:
        record = load(evidence / "pairs" / pair["pair_id"] / "pair.json")
        if record.get("predictions_path") is None:
            skipped.append({"pair_id": pair["pair_id"], "reason": "Audited nonlabel before scoring"})
            continue
        saved = load(evidence / record["predictions_path"])
        features = saved["context_features"]
        replay = candidate_predictions(model, features)
        if replay["decisions"] != saved["decisions"]:
            raise ValueError(f"Frozen predictor decisions did not replay: {pair['pair_id']}")
        for actual, expected in zip(replay["candidates"], saved["candidates"], strict=True):
            difference = abs(actual["p_success"] - expected["p_success"])
            maximum_difference = max(maximum_difference, difference)
            if actual != expected:
                raise ValueError(f"Frozen predictor probabilities did not replay: {pair['pair_id']}")
    result = {"pairs_replayed": len(plan["pairs"]) - len(skipped), "model_sha256": sha_file(MODEL),
              "skipped_nonlabel_pairs": skipped,
              "maximum_absolute_probability_difference": maximum_difference,
              "all_recorded_candidate_scores_and_decisions_equal": True}
    save_json(evidence / "model_replay.json", result)
    return result


def collect(source: Path, private_plan: Path, protocol_dir: Path, evidence: Path, workers: int) -> None:
    from closed_loop_analysis import audit_and_summarize
    from closed_loop_physics import run_pair

    if evidence.is_relative_to(ROOT) or evidence.exists():
        raise ValueError("Use a new external evidence directory; no overwrites or hidden resumes")
    if workers < 1:
        raise ValueError("workers must be positive")
    plan, runtime_before = verify_preflight(source, private_plan, protocol_dir)
    started = time.monotonic()
    evidence.mkdir(parents=True)
    course_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    save_json(evidence / "execution_start.json", {
        "at_utc": utc_now(), "course_source_commit": course_commit, "workers": workers,
        "plan_sha256": sha_file(private_plan), "protocol_sha256": plan["protocol_sha256"],
        "model_sha256": MODEL_SHA256, "runtime_before": runtime_before,
    })
    print("[closed-loop] batch: 40 paired scenes, 200 policy opportunities; no retries", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_pair, pair, str(source), str(MODEL), str(evidence)): pair for pair in plan["pairs"]}
        completed = 0
        for future in as_completed(futures):
            pair = futures[future]
            try:
                result = future.result()
            except Exception as error:
                save_json(evidence / "worker_faults" / f"{pair['pair_id']}.json", {
                    "pair_id": pair["pair_id"], "error_type": type(error).__name__, "error": str(error),
                    "policy_opportunities_not_silently_replaced": list(POLICIES)})
                print(f"[closed-loop] fault: {pair['pair_id']}: {type(error).__name__}: {error}", flush=True)
                continue
            completed += 1
            successes = sum(item.get("success") is True for item in result["opportunities"])
            print(f"PAIR {completed}/40 {pair['pair_id']}: {successes} successful policy opportunities", flush=True)
    physics_finished = time.monotonic()
    runtime_after = runtime_fingerprint(source)
    save_json(evidence / "execution_end.json", {
        "at_utc": utc_now(), "physical_collection_wall_s": physics_finished - started,
        "runtime_after": runtime_after, "runtime_unchanged": runtime_before == runtime_after,
    })
    if runtime_before != runtime_after:
        raise ValueError("Source or runtime changed during physical collection; evidence retained, comparison blocked")
    print("[closed-loop] all: physical jobs finished; reconstructing dense contact evidence", flush=True)
    summary = audit_and_summarize(evidence, plan)
    replay_predictions(evidence, plan)
    save_json(evidence / "released_plan.json", plan)
    save_json(evidence / "completion_receipt.json", {
        "at_utc": utc_now(), "total_wall_s": time.monotonic() - started,
        "physical_collection_wall_s": physics_finished - started, "summary_sha256": sha_file(evidence / "summary.json"),
        "plan_sha256": sha_file(private_plan), "course_source_commit": course_commit,
    })
    print("[closed-loop] complete: evidence and audit saved", flush=True)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--private-plan", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, default=ROOT / "protocols/closed_loop_policy_v1")
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    source, private, protocol = (path.resolve() for path in (args.source_repo, args.private_plan, args.protocol_dir))
    if args.action == "prepare":
        prepare(source, private, protocol)
    else:
        if args.evidence_dir is None:
            parser.error("collect requires --evidence-dir")
        collect(source, private, protocol, args.evidence_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
