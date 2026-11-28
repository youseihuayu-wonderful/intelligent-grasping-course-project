"""Paired native MuJoCo execution with one shared, read-only settling prefix."""

from contextlib import contextmanager
from copy import deepcopy
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
import warnings


_DT = 0.002
_SETTLE_STEPS = 500
_PHYSICAL = ("bilateral_grip", "clear_of_table", "target_lifted", "relative_pose_stable")
_MODELS = {}


class _NumericalError(RuntimeError):
    pass


class _InvalidInitialState(RuntimeError):
    pass


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


def _state_sha256(state):
    """Hash the state content, independent of NPZ ZIP metadata."""
    digest = hashlib.sha256(state.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(state.shape), separators=(",", ":")).encode("ascii"))
    digest.update(state.tobytes(order="C"))
    return digest.hexdigest()


def _verified_source(source):
    manifest = Path(__file__).resolve().parent / "data/v1/source_environment.json"
    expected = json.loads(manifest.read_text(encoding="utf-8"))["input_sha256"]
    actual = {name: _sha_file(source / name) for name in expected}
    mismatches = [name for name in expected if expected[name] != actual[name]]
    if mismatches:
        raise RuntimeError(f"Frozen native source digest mismatch: {mismatches}")
    return actual


@contextmanager
def _native_runtime(source):
    original_path = sys.path[:]
    local_modules = {path.stem: path.resolve() for path in source.glob("*.py")}

    def check_modules():
        for name, expected in local_modules.items():
            module = sys.modules.get(name)
            if module is not None:
                actual = getattr(module, "__file__", None)
                if actual is None or Path(actual).resolve() != expected:
                    raise RuntimeError(f"Native module {name!r} is loaded from outside source_repo")

    try:
        check_modules()
        sys.path.insert(0, str(source))
        np = importlib.import_module("numpy")
        mujoco = importlib.import_module("mujoco")
        physics = importlib.import_module("grasp_study_physics")
        features = importlib.import_module("grasp_classifier_data")
        check_modules()
        if Path(physics.__file__).resolve() != source / "grasp_study_physics.py":
            raise RuntimeError("Imported physics module is not from source_repo")
        yield np, mujoco, physics, features.features_from_row
    finally:
        sys.path[:] = original_path


def _load_model(path, expected_sha):
    from closed_loop_policy import MODEL_SHA256
    if expected_sha != MODEL_SHA256 or _sha_file(path) != MODEL_SHA256:
        raise RuntimeError("Frozen model SHA256 mismatch")
    key = (str(Path(path).resolve()), MODEL_SHA256)
    if key not in _MODELS:
        import joblib
        _MODELS[key] = joblib.load(path)
    return _MODELS[key]


def _error(exc):
    return {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}


def _warning_rows(captured):
    return [{"category": item.category.__name__, "message": str(item.message),
             "filename": item.filename, "lineno": item.lineno} for item in captured]


def _check_numerical(sim, np, captured):
    reason = sim.numerical_error()
    numeric = [item for item in captured if issubclass(item.category, RuntimeWarning)]
    if reason or numeric or not all(np.isfinite(getattr(sim.data, name)).all()
                                    for name in ("qpos", "qvel", "qacc", "ctrl")):
        raise _NumericalError(reason or "Python numeric warning or nonfinite MuJoCo state")


def _restore(sim, np, mujoco, state, state_spec, expected_pose):
    """Restore native integration and reset only Python execution bookkeeping."""
    mujoco.mj_setState(sim.model, sim.data, state, state_spec)
    mujoco.mj_forward(sim.model, sim.data)
    restored = np.empty_like(state)
    mujoco.mj_getState(sim.model, sim.data, restored, state_spec)
    if restored.tobytes() != state.tobytes():
        raise _InvalidInitialState("Full integration state is not bit-exact after restore/forward")
    sim.skill.reset()
    sim.collisions.reset()
    sim._numerical_failure = None
    # Warnings are diagnostic counters, not part of mjSTATE_INTEGRATION. Every
    # accepted snapshot has zero warnings; preserve faults in the previous row.
    for warning in sim.data.warning:
        warning.number = 0
        warning.lastinfo = 0
    pose = sim.get_object_pose(f"{sim.settings['target']}_object")
    if pose != expected_pose:
        raise _InvalidInitialState("Restored observed pose differs from the shared settled pose")
    mujoco.mj_getState(sim.model, sim.data, restored, state_spec)
    if restored.tobytes() != state.tobytes():
        raise _InvalidInitialState("Controller reset changed native integration state")
    return _state_sha256(restored)


class _DenseObserver:
    """Read original contact/predicate evidence without intercepting the controller."""

    def __init__(self, sim, np, mujoco):
        self.sim, self.np, self.mujoco = sim, np, mujoco
        self.snapshots = [(getattr(sim.data, name), np.empty_like(getattr(sim.data, name)))
                          for name in ("qpos", "qvel", "ctrl")]
        self.force = np.empty(6)
        self.read_only_checks_passed = True

    def header(self, trial_id, **extra):
        skill = self.sim.skill
        return {"record_type": "header", "schema_version": 1, "trial_id": trial_id,
                "physics_step_s": _DT, "target_body_id": int(skill.target_body),
                "finger_body_ids": sorted(int(body) for body in skill.fingers),
                "table_body_id": int(skill.table),
                "contact_row_columns": ["target_geom_id", "other_geom_id", "other_body_id",
                                        "efc_address", "normal_force_n"],
                "finger_normal_force_threshold_n": 0.01, "minimum_lift_m": 0.10,
                "relative_position_tolerance_m": 0.01, **extra}

    def step(self, stream, index):
        sim = self.sim
        before = float(sim.data.time)
        sim.step(_DT)
        if not math.isclose(float(sim.data.time) - before, _DT, rel_tol=0, abs_tol=1e-12):
            raise RuntimeError("Original step did not advance exactly one physics tick")
        now = float(sim.data.time)
        for current, snapshot in self.snapshots:
            self.np.copyto(snapshot, current)
        try:
            skill = sim.skill
            contacts = []
            for number, contact in enumerate(sim.data.contact):
                geom_a, geom_b = int(contact.geom1), int(contact.geom2)
                body_a, body_b = int(sim.model.geom_bodyid[geom_a]), int(sim.model.geom_bodyid[geom_b])
                if skill.target_body == body_a:
                    target_geom, other_geom, other_body = geom_a, geom_b, body_b
                elif skill.target_body == body_b:
                    target_geom, other_geom, other_body = geom_b, geom_a, body_a
                else:
                    continue
                address = int(contact.efc_address)
                normal_force = None
                if address >= 0:
                    self.mujoco.mj_contactForce(sim.model, sim.data, number, self.force)
                    normal_force = float(self.force[0])
                contacts.append([target_geom, other_geom, other_body, address, normal_force])
            record = {"record_type": "step", "step_index": index, "time_s": now,
                      "phase": skill.phase, "status": skill.status,
                      "target_position_m": sim.data.xpos[skill.target_body].tolist(),
                      "target_quaternion_wxyz": sim.data.xquat[skill.target_body].tolist(),
                      "tcp_position_m": sim.data.site_xpos[skill.tcp].tolist(),
                      "reference_z_m": None if skill.reference_z is None else float(skill.reference_z),
                      "hold_relative_m": None if skill.hold_relative is None else skill.hold_relative.tolist(),
                      "target_contacts": contacts, "controller_predicates": skill.grasp_postconditions(),
                      "read_only_state_unchanged": True}
            encoded = json.dumps(record, allow_nan=False) + "\n"
        finally:
            unchanged = float(sim.data.time) == now and all(
                current.tobytes() == snapshot.tobytes() for current, snapshot in self.snapshots)
            if not unchanged:
                self.read_only_checks_passed = False
                raise RuntimeError("Dense observer changed qpos, qvel, ctrl, or time")
        stream.write(encoded)
        return record


def _execute(sim, observer, physics, stream, raw, np, captured):
    """Follow run_one's original termination and independent retention clock."""
    settings = raw["settings"]
    parameters = physics.GraspParameters(initial_opening_m=settings["opening_m"],
                                         descent_speed_m_s=settings["descent_speed_m_s"],
                                         close_trigger_height_m=settings["close_trigger_m"])
    start = float(sim.data.time)
    hold_started = None
    hold_s = 0.0
    frictions, dimensions = set(), set()
    sim.start_task("grasp", parameters)
    raw["phase_order"].append(sim.skill.phase)
    raw["phase_first_sim_s"][sim.skill.phase] = 0.0
    index = _SETTLE_STEPS
    while True:
        now = float(sim.data.time)
        phase = sim.skill.phase
        if phase not in raw["phase_order"]:
            raw["phase_order"].append(phase)
            raw["phase_first_sim_s"][phase] = now - start
        if phase not in ("idle", "done", "failed"):
            raw["last_active_phase"] = phase
        for contact in sim.data.contact:
            bodies = {int(sim.model.geom_bodyid[contact.geom1]), int(sim.model.geom_bodyid[contact.geom2])}
            if sim.skill.target_body in bodies and bodies.intersection(sim.skill.fingers):
                frictions.add(round(float(contact.friction[0]), 6))
                dimensions.add(int(contact.dim))
        predicates = sim.skill.grasp_postconditions()
        eligible = (sim.skill.status in ("running", "succeeded") and phase in ("hold", "done")
                    and all(predicates[key] for key in _PHYSICAL))
        if eligible:
            if hold_started is None:
                hold_started = now
            hold_s = now - hold_started
        else:
            hold_started, hold_s = None, 0.0
        raw["verified_hold_s"] = hold_s
        raw["observed_execution_sim_s"] = now - start
        _check_numerical(sim, np, captured)
        if sim.skill.status == "failed" or (sim.skill.status == "succeeded" and hold_s >= 2.0):
            break
        if now - start > 22.1:
            raise RuntimeError("Independent observer watchdog exceeded")
        index += 1
        observer.step(stream, index)
    success = sim.skill.status == "succeeded" and hold_s >= 2.0
    collisions = sim.collisions.state()
    if success:
        failure_kind = None
    elif collisions["episodes"]:
        failure_kind = "unplanned_contact"
    elif raw["last_active_phase"] in ("close", "lift", "hold"):
        failure_kind = "grasp_contact_or_retention"
    else:
        failure_kind = "motion_or_preparation"
    raw.update(trial_status="completed", success=success, failure_kind=failure_kind,
               failure_reason=sim.skill.failure_reason, execution_sim_s=now - start,
               actual_finger_target_sliding_frictions=sorted(frictions),
               actual_finger_target_contact_dimensions=sorted(dimensions))


def _opportunity(work, policy):
    return {key: work[key] for key in ("pair_id", "condition_id", "target", "draw_index")} | {
        "policy": policy, "trial_id": f"{work['pair_id']}.{policy}",
        "candidate_index": None, "p_success": None, "controls": None,
        "status": "internal_error", "attempted": False, "success": None,
        "execution_sim_s": None, "raw_path": None, "dense_path": None,
        "raw_sha256": None, "dense_sha256": None, "restored_state_sha256": None}


def _attempt(work, decision, result, sim, observer, physics, np, mujoco,
             state, state_spec, initial_pose, root):
    opportunity = result["opportunities"][-1]
    opportunity.update({key: deepcopy(decision[key]) for key in
                        ("candidate_index", "p_success", "controls")})
    if decision["candidate_index"] is None:
        opportunity["status"] = "abstained"
        return
    started = time.monotonic()
    settings = deepcopy(work["settings"])
    settings.update(decision["controls"])
    raw = {"trial_id": opportunity["trial_id"], "settings": settings,
           "metadata": {key: work[key] for key in ("pair_id", "condition_id", "draw_index",
                                                    "nuisance_seed", "protocol_sha256", "model_sha256")},
           "variant_features": deepcopy(sim.variant_features), "trial_status": "error",
           "success": None, "failure_kind": None, "failure_reason": None,
           "last_active_phase": None, "phase_order": ["idle"], "phase_first_sim_s": {"idle": None},
           "execution_sim_s": None, "verified_hold_s": 0.0,
           "initial_state_fingerprint": None, "initial_pose": deepcopy(initial_pose),
           "final_pose": None, "postconditions": None, "collisions": None,
           "warnings": [], "wall_s": None, "snapshot_sha256": result["snapshot_sha256"]}
    raw_path = root / "trials" / f"{opportunity['trial_id']}.json"
    dense_path = root / "physics_steps" / f"{opportunity['trial_id']}.jsonl.gz"
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            opportunity["restored_state_sha256"] = _restore(
                sim, np, mujoco, state, state_spec, initial_pose)
            sim.settings = settings
            _check_numerical(sim, np, captured)
            raw["initial_state_fingerprint"] = physics.initial_state_fingerprint(sim)
            dense_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(dense_path, "xt", encoding="utf-8") as stream:
                stream.write(json.dumps(observer.header(
                    opportunity["trial_id"], shared_settle_path=result["shared_settle_path"],
                    shared_settle_sha256=result["shared_settle_sha256"],
                    snapshot_sha256=result["snapshot_sha256"]), allow_nan=False) + "\n")
                opportunity["dense_path"] = dense_path.relative_to(root).as_posix()
                # A precondition refusal is not a physical attempt.
                reason = sim.skill.precondition_error("grasp_and_hold")
                if reason is not None:
                    raise _InvalidInitialState(reason)
                opportunity["attempted"] = True
                _execute(sim, observer, physics, stream, raw, np, captured)
            _check_numerical(sim, np, captured)
            opportunity.update(status="completed", success=raw["success"],
                               execution_sim_s=raw["execution_sim_s"])
        except Exception as exc:
            numerical = isinstance(exc, _NumericalError)
            if not numerical:
                numerical = bool(sim.numerical_error()) or any(
                    issubclass(item.category, RuntimeWarning) for item in captured)
            status = ("numerical_error" if numerical else "invalid_initial_state"
                      if isinstance(exc, _InvalidInitialState) else "internal_error")
            opportunity.update(status=status, success=None, execution_sim_s=None, error=_error(exc))
            raw.update(trial_status="error", success=None, execution_sim_s=None,
                       failure_kind=status, failure_reason=str(exc), error=opportunity["error"])
        finally:
            probes = {
                "warnings": sim.warning_names,
                "final_pose": lambda: sim.get_object_pose(f"{settings['target']}_object"),
                "postconditions": sim.skill.grasp_postconditions,
                "collisions": sim.collisions.state,
            }
            for key, probe in probes.items():
                try:
                    raw[key] = probe()
                except Exception as exc:
                    diagnostic_error = _error(exc)
                    raw.setdefault("diagnostic_errors", {})[key] = diagnostic_error
                    opportunity.update(status="internal_error", success=None,
                                       execution_sim_s=None, error=diagnostic_error)
                    raw.update(trial_status="error", success=None, execution_sim_s=None,
                               failure_kind="internal_error", failure_reason=str(exc),
                               error=diagnostic_error)
            try:
                _check_numerical(sim, np, captured)
            except _NumericalError as exc:
                diagnostic_error = _error(exc)
                opportunity.update(status="numerical_error", success=None,
                                   execution_sim_s=None, error=diagnostic_error)
                raw.update(trial_status="error", success=None, execution_sim_s=None,
                           failure_kind="numerical_error", failure_reason=str(exc),
                           error=diagnostic_error)
            raw["python_warnings"] = _warning_rows(captured)
            raw["python_numeric_warning_count"] = sum(
                issubclass(item.category, RuntimeWarning) for item in captured)
            raw["wall_s"] = time.monotonic() - started
            raw["read_only_checks_passed"] = observer.read_only_checks_passed
            # NaN/Infinity must never become a valid label; retain a JSON-safe
            # diagnostic representation if a native numerical fault produced it.
            raw = _json_safe(raw)
            _save_json(raw_path, raw)
            opportunity["raw_path"] = raw_path.relative_to(root).as_posix()
            opportunity["raw_sha256"] = _sha_file(raw_path)
            if opportunity["dense_path"] is not None:
                opportunity["dense_sha256"] = _sha_file(dense_path)


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def run_pair(work: dict, source_repo: str, model_path: str, output_dir: str) -> dict:
    """Settle once, freeze predictions, then restore before every selected action.

    Every policy remains represented after an initialization or execution fault.
    Files are exclusive-create: a failed run cannot silently replace evidence.
    """
    from closed_loop_policy import POLICIES, candidate_predictions

    root = Path(output_dir).resolve()
    pair_dir = root / "pairs" / work["pair_id"]
    pair_dir.mkdir(parents=True, exist_ok=True)
    result = {key: work[key] for key in ("pair_id", "condition_id", "target", "draw_index")}
    result.update(snapshot_sha256=None, snapshot_path=None, snapshot_file_sha256=None,
                  shared_settle_path=None, shared_settle_sha256=None, predictions_path=None,
                  predictions_sha256=None, inference_wall_s=None, opportunities=[],
                  source_verified=False, source_sha256={}, model_sha256=work["model_sha256"],
                  protocol_sha256=work["protocol_sha256"])
    sim = None
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            source = Path(source_repo).resolve()
            result["source_sha256"] = _verified_source(source)
            result["source_verified"] = True
            with _native_runtime(source) as (np, mujoco, physics, features_from_row):
                model = _load_model(model_path, work["model_sha256"])
                import joblib
                import sklearn
                result["runtime"] = {"numpy": np.__version__, "mujoco": mujoco.__version__,
                                     "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
                result["runtime"]["original_numpy"] = "2.2.6"
                sim = physics.ExplorationSimulation(deepcopy(work["settings"]))
                if float(sim.model.opt.timestep) != _DT or float(sim.data.time) != 0.0:
                    raise RuntimeError("Native constructor must start at time zero with 2ms ticks")
                observer = _DenseObserver(sim, np, mujoco)
                settle_path = pair_dir / "settling.jsonl.gz"
                result["shared_settle_path"] = settle_path.relative_to(root).as_posix()
                with gzip.open(settle_path, "xt", encoding="utf-8") as stream:
                    for index in range(1, _SETTLE_STEPS + 1):
                        observer.step(stream, index)
                        _check_numerical(sim, np, captured)
                result["shared_settle_sha256"] = _sha_file(settle_path)
                initial_pose = sim.get_object_pose(f"{work['target']}_object")
                state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
                state = np.empty(mujoco.mj_stateSize(sim.model, state_spec))
                mujoco.mj_getState(sim.model, sim.data, state, state_spec)
                if not np.isfinite(state).all():
                    raise _NumericalError("Shared integration snapshot is nonfinite")
                result["snapshot_sha256"] = _state_sha256(state)
                snapshot_path = pair_dir / "snapshot.npz"
                with snapshot_path.open("xb") as stream:
                    np.savez(stream, state=state, state_spec=int(state_spec), time_s=float(sim.data.time))
                result["snapshot_path"] = snapshot_path.relative_to(root).as_posix()
                result["snapshot_file_sha256"] = _sha_file(snapshot_path)
                result["initial_pose"] = initial_pose
                context = features_from_row({"settings": work["settings"],
                                             "variant_features": sim.variant_features,
                                             "initial_pose": initial_pose})
                predictions = candidate_predictions(model, context)
                if len(predictions["candidates"]) != 54 or [item["policy"] for item in
                        predictions["decisions"]] != list(POLICIES):
                    raise RuntimeError("Frozen scorer did not return 54 candidates and five ordered policies")
                predictions.update(pair_id=work["pair_id"], context_features=context,
                                   model_sha256=work["model_sha256"],
                                   snapshot_sha256=result["snapshot_sha256"],
                                   protocol_sha256=work["protocol_sha256"])
                predictions_path = pair_dir / "predictions.json"
                _save_json(predictions_path, predictions)
                result["predictions_path"] = predictions_path.relative_to(root).as_posix()
                result["predictions_sha256"] = _sha_file(predictions_path)
                result["inference_wall_s"] = predictions["inference_wall_s"]
                result["context_features"] = context
                for decision in predictions["decisions"]:
                    result["opportunities"].append(_opportunity(work, decision["policy"]))
                    _attempt(work, decision, result, sim, observer, physics, np, mujoco,
                             state, state_spec, initial_pose, root)
        except Exception as exc:
            result["error"] = _error(exc)
            numeric = isinstance(exc, _NumericalError) or any(
                issubclass(item.category, RuntimeWarning) for item in captured)
            # A fault while finalizing an opportunity must not leave its default
            # status looking completed or remove any of the five opportunities.
            for opportunity in result["opportunities"]:
                if opportunity["status"] != "abstained" and (
                        opportunity["raw_sha256"] is None or (
                            opportunity["dense_path"] is not None and
                            opportunity["dense_sha256"] is None)):
                    opportunity.update(status="numerical_error" if numeric else "internal_error",
                                       success=None, execution_sim_s=None, error=result["error"])
            represented = {item["policy"] for item in result["opportunities"]}
            for policy in POLICIES:
                if policy not in represented:
                    opportunity = _opportunity(work, policy)
                    opportunity.update(status="numerical_error" if numeric else "internal_error",
                                       error=result["error"])
                    result["opportunities"].append(opportunity)
        finally:
            if sim is not None:
                try:
                    sim.close()
                except Exception as exc:
                    result["close_error"] = _error(exc)
                    result["error"] = result["close_error"]
                    for opportunity in result["opportunities"]:
                        if opportunity["status"] == "completed":
                            opportunity.update(status="internal_error", success=None,
                                               execution_sim_s=None, error=result["close_error"])
            result["python_warnings"] = _warning_rows(captured)
    _save_json(pair_dir / "pair.json", _json_safe(result))
    return _json_safe(result)
