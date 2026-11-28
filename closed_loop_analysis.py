"""Strict paired closed-loop evidence audit and condition-stratified uncertainty."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from pilot_evidence_audit import audit_physics_steps
from closed_loop_policy import select_policies

POLICIES = ("fixed_slow", "fixed_medium", "fixed_fast", "success_first", "speed_aware")
FAMILIES = ("bowl", "bottle", "spoon", "glass", "pen")
CONTROLS = ("descent_speed_m_s", "opening_m", "closing_force_n", "close_trigger_m")
INVALID = {"invalid_initial_state", "internal_error", "numerical_error"}
METRICS = ("success_per_attempt", "completion_per_opportunity", "coverage",
           "mean_successful_execution_sim_s", "mean_failed_execution_sim_s",
           "total_attempt_sim_s_per_success", "total_execution_sim_s")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
             f"{name}: expected finite nonnegative number")
    return value


def _load(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file(root, relative, digest=None):
    _require(isinstance(relative, str), "Missing evidence path")
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()) and path.is_file(), f"Missing/unsafe evidence: {relative}")
    if digest is not None:
        _require(_sha(path) == digest, f"Evidence SHA256 mismatch: {relative}")
    return path


def _records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            _require(bool(line.strip()), f"Blank evidence line: {path}")
            yield json.loads(line)


def _decisions(candidates):
    return select_policies(candidates)


def _validate_plan(plan):
    _require(tuple(plan["policy_names"]) == POLICIES, "Frozen five-policy order differs")
    _require(plan["bootstrap_replicates"] == 2000 and plan["bootstrap_seed"] == 5644,
             "Frozen bootstrap requires 2000 replicates and seed 5644")
    conditions = {c["condition_id"]: c for c in plan["conditions"]}
    _require(len(conditions) == len(plan["conditions"]) == 20, "Expected 20 unique conditions")
    _require(Counter(c["target"] for c in conditions.values()) == Counter(dict.fromkeys(FAMILIES, 4)),
             "Expected four conditions per family")
    pairs = plan["pairs"]
    _require(len(pairs) == len({p["pair_id"] for p in pairs}) == 40, "Expected 40 unique pairs")
    grouped = Counter()
    draws = {}
    for pair in pairs:
        cid = pair["condition_id"]
        _require(cid in conditions and pair["target"] == conditions[cid]["target"], "Pair condition mismatch")
        grouped[cid] += 1
        draws.setdefault(cid, set()).add(pair["draw_index"])
        _require(pair["model_sha256"] == plan["model_sha256"], "Planned model SHA mismatch")
    _require(all(grouped[cid] == 2 and len(draws[cid]) == 2 for cid in conditions), "Missing/duplicated paired draws")
    return conditions


def _ratio(a, b):
    return a / b if b else None


def _metrics(rows):
    valid = [r for r in rows if r["status"] == "completed"]
    successes = [r for r in valid if r["success"]]
    failures = [r for r in valid if not r["success"]]
    total = sum(r["execution_sim_s"] for r in valid)
    invalids = sum(r["status"] in INVALID for r in rows)
    return {"opportunities": len(rows), "attempted": sum(r["attempted"] for r in rows),
            "completed_valid_attempts": len(valid), "invalids": invalids,
            "invalid_status_counts": dict(Counter(r["status"] for r in rows if r["status"] in INVALID)),
            "abstentions": sum(r["status"] == "abstained" for r in rows),
            "successes": len(successes), "failures": len(failures),
            "success_per_attempt": _ratio(len(successes), len(valid)),
            "completion_per_opportunity": _ratio(len(successes), len(rows)),
            "coverage": _ratio(sum(r["attempted"] for r in rows), len(rows)),
            "mean_successful_execution_sim_s": _ratio(sum(r["execution_sim_s"] for r in successes), len(successes)),
            "mean_failed_execution_sim_s": _ratio(sum(r["execution_sim_s"] for r in failures), len(failures)),
            "total_attempt_sim_s_per_success": None if invalids else _ratio(total, len(successes)),
            "total_execution_sim_s": total,
            "time_is_complete": not invalids,
            "configuration_selection_counts": dict(Counter(str(r["candidate_index"]) for r in rows))}


def _interval(values):
    defined = [v for v in values if v is not None]
    return {"lower": float(np.percentile(defined, 2.5)) if defined else None,
            "upper": float(np.percentile(defined, 97.5)) if defined else None,
            "valid_replicates": len(defined), "undefined_replicates": len(values) - len(defined)}


def _bootstrap(rows, conditions, seed=5644, replicates=2000):
    rng = np.random.default_rng(seed)
    family_ids = {f: sorted(cid for cid, c in conditions.items() if c["target"] == f) for f in FAMILIES}
    indices = rng.integers(0, 4, size=(replicates, 5, 4))
    grouped = {(cid, p): [r for r in rows if r["condition_id"] == cid and r["policy"] == p]
               for cid in conditions for p in POLICIES}
    marginal = {p: {m: [] for m in METRICS} for p in POLICIES}
    differences = {f"{p}-minus-{base}": {m: [] for m in ("completion_per_opportunity", "total_attempt_sim_s_per_success")}
                   for p in POLICIES for base in POLICIES[:3] if p != base}
    denominators = {p: [] for p in POLICIES}
    for draw in indices:
        ids = [family_ids[f][int(i)] for f, slots in zip(FAMILIES, draw) for i in slots]
        estimates = {}
        for p in POLICIES:
            metric = _metrics([r for cid in ids for r in grouped[cid, p]])
            estimates[p] = metric
            denominators[p].append({k: metric[k] for k in ("opportunities", "completed_valid_attempts", "successes", "invalids")})
            for m in METRICS:
                marginal[p][m].append(None if metric["invalids"] else metric[m])
        for key, metrics in differences.items():
            p, base = key.split("-minus-")
            for m in metrics:
                a, b = estimates[p][m], estimates[base][m]
                metrics[m].append(None if a is None or b is None or estimates[p]["invalids"] or estimates[base]["invalids"] else a - b)
    return ({"seed": seed, "replicates": replicates, "family_order": list(FAMILIES),
             "family_condition_ids": family_ids, "condition_indices": indices.tolist(), "denominators": denominators},
            {"method": "Whole-condition within-family percentile bootstrap; both draws and all policies retained together",
             "interpretation": "Descriptive intervals, not guaranteed significance or population coverage",
             "policies": {p: {m: _interval(v) for m, v in metrics.items()} for p, metrics in marginal.items()},
             "paired_differences": {p: {m: _interval(v) for m, v in metrics.items()} for p, metrics in differences.items()}})


def audit_and_summarize(evidence_root: Path, plan: dict) -> dict:
    """Audit every planned opportunity; contradictions raise, nonlabels block comparison."""
    root = Path(evidence_root)
    conditions = _validate_plan(plan)
    expected = {p["pair_id"] for p in plan["pairs"]}
    actual = {p.parent.name for p in (root / "pairs").glob("*/pair.json")}
    _require(expected == actual, f"Missing/extra pair evidence: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    audits, rows, errors, inference = [], [], [], {}
    for work in plan["pairs"]:
        try:
            pair_rows, pair_audits, elapsed = _audit_pair(root, plan, work)
            rows.extend(pair_rows)
            audits.extend(pair_audits)
            inference[work["pair_id"]] = elapsed
        except (ValueError, KeyError, TypeError, OSError, StopIteration, EOFError) as error:
            errors.append({"pair_id": work["pair_id"], "error": f"{type(error).__name__}: {error}"})
    _save(root / "audits.json", {"protocol_id": plan["protocol_id"], "audits": audits, "errors": errors})
    _require(not errors, f"Contradictory/incomplete evidence in {len(errors)} pairs; see audits.json")
    _require(len(rows) == 200, "Expected all 200 opportunities")
    invalids = [r for r in rows if r["status"] in INVALID]
    weights, uncertainty = _bootstrap(rows, conditions)
    summary = {"protocol_id": plan["protocol_id"], "opportunities": len(rows),
               "complete_matched_comparison": not invalids,
               "nonlabel_invalid_opportunities": invalids,
               "policies": {p: _metrics([r for r in rows if r["policy"] == p]) for p in POLICIES},
               "families": {f: {p: _metrics([r for r in rows if r["policy"] == p and r["target"] == f])
                                 for p in POLICIES} for f in FAMILIES},
               "inference_wall_s": {"total": sum(inference.values()), "per_pair": inference,
                                    "accounting": "One shared 54-candidate inference per pair, not charged five times"},
               "uncertainty": uncertainty,
               "limitations": ["Nonlabels are not failures and are never removed from opportunity denominators.",
                               "Execution simulation seconds exclude shared settling; inference uses wall seconds.",
                               "Partial valid-attempt metrics are descriptive only when comparison is blocked."]}
    _save(root / "bootstrap_weights.json", weights)
    _save(root / "summary.json", summary)
    return summary


def _audit_pair(root, plan, work):
    pair = _load(root / "pairs" / work["pair_id"] / "pair.json")
    for key in ("pair_id", "condition_id", "target", "draw_index"):
        _require(pair[key] == work[key], f"Pair {key} mismatch")
    opportunities = pair["opportunities"]
    _require(len(opportunities) == 5 and [o["policy"] for o in opportunities] == list(POLICIES), "Missing/extra/reordered policy opportunities")
    # Initialization faults may precede creation of a shared physical snapshot.
    if pair.get("snapshot_path") is None:
        _require(all(o["status"] in INVALID and o["success"] is None and o["execution_sim_s"] is None for o in opportunities),
                 "Missing snapshot for labeled/abstained opportunity")
        _require(all(not o["attempted"] for o in opportunities), "Attempt without shared initial state")
        for o in opportunities:
            _identity(o, work)
        return opportunities, [{"pair_id": work["pair_id"], "nonlabel_initialization_fault": True}], 0.0
    frozen_source = _load(Path(__file__).parent / "data/v1/source_environment.json")["input_sha256"]
    _require(pair["source_verified"] is True and pair["source_sha256"] == frozen_source,
             "Native source hash guard differs from frozen environment")
    snapshot = _file(root, pair["snapshot_path"], pair["snapshot_file_sha256"])
    with np.load(snapshot, allow_pickle=False) as archive:
        state = archive["state"]
        _require(float(archive["time_s"]) == 1.0 or math.isclose(float(archive["time_s"]), 1.0, abs_tol=1e-10),
                 "Snapshot time differs from settled time")
        from mujoco import mjtState
        _require(int(archive["state_spec"]) == int(mjtState.mjSTATE_INTEGRATION),
                 "Snapshot must contain full mjSTATE_INTEGRATION")
        _require(state.ndim == 1 and state.dtype.kind == "f" and np.isfinite(state).all(), "Invalid integration state")
        digest = hashlib.sha256(state.dtype.str.encode() + json.dumps(list(state.shape), separators=(",", ":")).encode() + state.tobytes(order="C")).hexdigest()
    _require(digest == pair["snapshot_sha256"], "Snapshot integration state SHA mismatch")
    shared = _file(root, pair["shared_settle_path"], pair["shared_settle_sha256"])
    last = None
    for count, step in enumerate(_records(shared), 1):
        _require(step["record_type"] == "step" and step["step_index"] == count and step["phase"] == "idle", "Invalid shared settling prefix")
        _require(math.isclose(step["time_s"], count * .002, rel_tol=0, abs_tol=1e-8)
                 and step["read_only_state_unchanged"] is True, "Invalid shared settling tick/guard")
        last = step
    _require(last is not None and count == 500, "Expected exactly 500 shared settling ticks")
    if pair.get("predictions_path") is None:
        _require(all(o["status"] in INVALID and not o["attempted"]
                     and o["success"] is None and o["execution_sim_s"] is None
                     for o in opportunities), "Missing predictions for a physical attempt or abstention")
        for opportunity in opportunities:
            _identity(opportunity, work)
        return opportunities, [{"pair_id": work["pair_id"], "nonlabel_before_prediction": True}], 0.0
    prediction_path = _file(root, pair["predictions_path"], pair["predictions_sha256"])
    predictions = _load(prediction_path)
    _require(predictions["model_sha256"] == plan["model_sha256"], "Frozen prediction model SHA mismatch")
    _require(predictions["pair_id"] == work["pair_id"] and predictions["protocol_sha256"] == work["protocol_sha256"],
             "Prediction pair/protocol mismatch")
    _require(predictions["snapshot_sha256"] == digest, "Predictions identify a different settled snapshot")
    decisions = _decisions(predictions["candidates"])
    _require(predictions["decisions"] == decisions, "Frozen policy decisions contradict candidates")
    context = predictions["context_features"]
    expected_features = {"target", "scale", "mass_kg", "sliding_friction", "x_m", "y_m", "yaw_rad", *CONTROLS}
    _require(set(context) == expected_features, "Expected exactly eleven raw model predictors")
    _require(all(type(value) in (int, float) and math.isfinite(value)
                 for key, value in context.items() if key != "target"), "Nonfinite/nonnumeric predictor")
    _require(context["target"] == work["target"] and not any(k.startswith("bias_") for k in context), "Invalid predictor context")
    for key, value in zip(("x_m", "y_m"), last["target_position_m"][:2]):
        _require(math.isclose(context[key], value, rel_tol=0, abs_tol=1e-12), "Prediction context differs from settled pose")
    w, x, y, z = last["target_quaternion_wxyz"]
    yaw = math.atan2(2 * (w*z+x*y), 1 - 2*(y*y+z*z))
    _require(math.isclose(context["yaw_rad"], yaw, rel_tol=0, abs_tol=1e-10), "Prediction yaw differs from settled pose")
    for key in ("scale", "mass_kg", "sliding_friction"):
        _require(context[key] == work["settings"][key], "Prediction context differs from planned condition")
    elapsed = _number(pair["inference_wall_s"], "inference_wall_s")
    _require(predictions["inference_wall_s"] == elapsed, "Prediction inference timing mismatch")
    audits = []
    initial_fingerprints = set()
    for opportunity, decision in zip(opportunities, decisions):
        _identity(opportunity, work)
        for key in ("candidate_index", "controls", "p_success"):
            _require(opportunity[key] == decision[key], f"Executed selection {key} differs from frozen prediction")
        status = opportunity["status"]
        _require(status in INVALID | {"completed", "abstained"}, "Unknown opportunity status")
        _require(type(opportunity["attempted"]) is bool, "Attempted must be Boolean")
        if status != "completed":
            _require(opportunity["success"] is None and opportunity["execution_sim_s"] is None, "Nonlabel has fabricated outcome/time")
        if status == "abstained":
            _require(decision["candidate_index"] is None and not opportunity["attempted"], "Invalid abstention")
            _require(opportunity.get("raw_path") is None and opportunity.get("dense_path") is None, "Abstention has physical execution")
            continue
        if opportunity["attempted"]:
            _require(decision["candidate_index"] is not None, "Attempted abstaining policy")
            _require(opportunity["restored_state_sha256"] == digest, "Attempt started from different integration state")
        if status in INVALID:
            for kind in ("raw", "dense"):
                if opportunity.get(f"{kind}_path") is not None:
                    _file(root, opportunity[f"{kind}_path"], opportunity[f"{kind}_sha256"])
            audits.append({"trial_id": opportunity["trial_id"], "nonlabel_status": status})
            continue
        _require(opportunity["attempted"] and type(opportunity["success"]) is bool, "Completed opportunity lacks valid attempt/label")
        raw = _load(_file(root, opportunity["raw_path"], opportunity["raw_sha256"]))
        _require(raw["snapshot_sha256"] == digest, "Raw snapshot integration SHA mismatch")
        fingerprint = raw["initial_state_fingerprint"]
        _require(isinstance(fingerprint, str) and len(fingerprint) == 64, "Missing raw initial state fingerprint")
        initial_fingerprints.add(fingerprint)
        _require(len(initial_fingerprints) == 1, "Initial qpos/qvel/ctrl differ across policies")
        dense = _file(root, opportunity["dense_path"], opportunity["dense_sha256"])
        _require(raw["trial_id"] == opportunity["trial_id"] and raw["success"] == opportunity["success"], "Raw row outcome/identity mismatch")
        _require(raw["execution_sim_s"] == opportunity["execution_sim_s"], "Raw execution duration mismatch")
        _number(raw["execution_sim_s"], "execution_sim_s")
        _require(not raw.get("warnings"), "Numerical/Python warnings cannot yield valid labels")
        for key, value in decision["controls"].items():
            _require(raw["settings"][key] == value, "Raw row controls differ from selection")
        for key, value in work["settings"].items():
            if key not in CONTROLS:
                _require(raw["settings"][key] == value, f"Raw condition/latent error changed: {key}")
        _require(raw["initial_pose"]["position_m"] == last["target_position_m"] and
                 raw["initial_pose"]["quaternion_wxyz"] == last["target_quaternion_wxyz"], "Raw initial pose differs from shared settled state")
        stream = _records(dense)
        header = next(stream)
        for key in ("shared_settle_path", "shared_settle_sha256", "snapshot_sha256"):
            _require(header[key] == pair[key], f"Dense {key} mismatch")
        audits.append(audit_physics_steps(raw, itertools.chain([header], _records(shared), stream)))
    return opportunities, audits, elapsed


def _identity(opportunity, work):
    for key in ("pair_id", "condition_id", "target", "draw_index"):
        _require(opportunity[key] == work[key], f"Opportunity {key} mismatch")
    _require(opportunity["trial_id"] == f"{work['pair_id']}.{opportunity['policy']}", "Trial identity mismatch")
