"""Consumer-level regressions for paired state, frozen decisions and nonlabels."""

from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

import closed_loop_physics as runner
import closed_loop_policy as policy


POLICIES = ("fixed_slow", "fixed_medium", "fixed_fast", "success_first", "speed_aware")
CONTROLS = {"descent_speed_m_s": 0.10, "opening_m": 0.08,
            "closing_force_n": 8.0, "close_trigger_m": 0.0}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_dense(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class _FakeSkill:
    target_body, fingers, table, tcp = 1, {2, 3}, 4, 0

    def __init__(self, sim):
        self.sim = sim
        self.reset()

    def reset(self):
        self.status, self.phase = "idle", "idle"
        self.reference_z = self.hold_relative = self.failure_reason = None

    def precondition_error(self, name):
        return self.sim.fixture.get("precondition_error")

    def grasp_postconditions(self):
        return {"bilateral_grip": False, "clear_of_table": False,
                "target_lifted": False, "relative_pose_stable": False, "verified_hold": False}


class _FakeSimulation:
    def __init__(self, settings, fixture):
        self.fixture = fixture
        fixture["sim"] = self
        self.settings = settings
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002),
                                     geom_bodyid=np.array([1, 4]))
        self.data = SimpleNamespace(
            time=0.0, qpos=np.array([0.01, 0.02]), qvel=np.zeros(2),
            ctrl=np.zeros(2), qacc=np.zeros(2), qacc_warmstart=np.array([0.125, 0.25]),
            xpos=np.zeros((5, 3)), xquat=np.tile([1.0, 0.0, 0.0, 0.0], (5, 1)),
            site_xpos=np.array([[0.5, -0.08, 1.1]]),
            warning=[SimpleNamespace(number=0, lastinfo=0)],
            contact=[SimpleNamespace(geom1=0, geom2=1, efc_address=0,
                                     friction=[0.8], dim=3)])
        self.variant_features = {"actual_mass_kg": 0.06}
        self._numerical_failure = None
        self.skill = _FakeSkill(self)
        self.collisions = SimpleNamespace(reset=lambda: None,
                                          state=lambda: {"episodes": 0})
        self.total_steps = self.execution_ticks = self.starts = 0
        self.started_states = []
        self.closed = False
        _FakeMujoco.mj_forward(self.model, self.data)

    def get_object_pose(self, name):
        return {"name": name, "position_m": self.data.xpos[1].tolist(),
                "quaternion_wxyz": self.data.xquat[1].tolist()}

    def warning_names(self):
        return ["mjWARN_BADQPOS"] if self.data.warning[0].number else []

    def numerical_error(self):
        return self._numerical_failure or ("native numerical warning" if self.warning_names() else None)

    def start_task(self, name, parameters):
        prediction_path = self.fixture["root"] / "pairs/pair-0/predictions.json"
        # Consumer-observable guard: the actual saved predictions must already
        # exist, and their bytes remain frozen across all subsequent actions.
        prediction_bytes = prediction_path.read_bytes()
        if self.fixture.get("prediction_bytes") is None:
            self.fixture["prediction_bytes"] = prediction_bytes
        assert prediction_bytes == self.fixture["prediction_bytes"]
        assert self.total_steps >= 500
        self.started_states.append(_FakeMujoco.state(self.data).copy())
        self.starts += 1
        self.execution_ticks = 0
        self.skill.phase, self.skill.status = "prepare", "running"
        self.skill.reference_z = float(self.data.xpos[1, 2])

    def step(self, dt):
        self.total_steps += 1
        self.data.time += dt
        if self.skill.status == "running":
            self.execution_ticks += 1
            self.data.qpos += 0.001
            self.data.ctrl[:] = self.starts
            self.data.qacc_warmstart[:] = self.starts + 10
            fault = self.fixture.get("fault_first") if self.starts == 1 else None
            if fault == "software":
                raise RuntimeError("controller exception")
            if fault == "numeric":
                self.data.warning[0].number = 1
                self._numerical_failure = "native numerical warning"
                warnings.warn("invalid value in native observation", RuntimeWarning)
            if self.execution_ticks == 2:
                self.skill.phase, self.skill.status = "failed", "failed"
                self.skill.failure_reason = "ordinary physical retention failure"
        _FakeMujoco.mj_forward(self.model, self.data)

    def close(self):
        self.closed = True


class _FakeMujoco:
    __version__ = "3.3.7"
    mjtState = SimpleNamespace(mjSTATE_INTEGRATION=8191)

    @staticmethod
    def state(data):
        return np.concatenate(([data.time], data.qpos, data.qvel, data.ctrl,
                               data.qacc_warmstart))

    @staticmethod
    def mj_stateSize(model, spec):
        return 9

    @staticmethod
    def mj_getState(model, data, state, spec):
        state[:] = _FakeMujoco.state(data)

    @staticmethod
    def mj_setState(model, data, state, spec):
        data.time = float(state[0])
        data.qpos[:] = state[1:3]
        data.qvel[:] = state[3:5]
        data.ctrl[:] = state[5:7]
        data.qacc_warmstart[:] = state[7:9]

    @staticmethod
    def mj_forward(model, data):
        data.xpos[1] = [0.5 + data.qpos[0], -0.08, 0.8]

    @staticmethod
    def mj_contactForce(model, data, index, force):
        force[:] = [1.0, 0, 0, 0, 0, 0]


class PairedExecutionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.fixture = {"root": self.root}
        self.work = {"pair_id": "pair-0", "condition_id": "condition-0", "target": "bottle",
                     "draw_index": 0, "nuisance_seed": 123, "model_sha256": "model-hash",
                     "protocol_sha256": "protocol-hash", "settings": {
                         "target": "bottle", "scale": 1.0, "mass_kg": 0.06,
                         "sliding_friction": 0.8, "x_m": 0.5, "y_m": -0.08,
                         "yaw_rad": 0.0, "bias_x_m": 0.003, "bias_y_m": -0.002,
                         "bias_z_m": 0.001, **CONTROLS}}

    def run_pair(self, abstain=False, restore_failure=False, prediction_error=False):
        fixture = self.fixture

        @contextmanager
        def native(source):
            def features(row):
                self.assertEqual(row["initial_pose"]["position_m"][0], 0.51)
                features = {key: value for key, value in row["settings"].items()
                            if not key.startswith("bias_")}
                features["x_m"], features["y_m"] = row["initial_pose"]["position_m"][:2]
                return features

            physics = SimpleNamespace(
                ExplorationSimulation=lambda settings: _FakeSimulation(settings, fixture),
                GraspParameters=lambda **kwargs: kwargs,
                initial_state_fingerprint=lambda sim: hashlib.sha256(
                    _FakeMujoco.state(sim.data).tobytes()).hexdigest())
            yield np, _FakeMujoco, physics, features

        def predict(model, context):
            sim = fixture["sim"]
            self.assertEqual(sim.total_steps, 500)
            self.assertEqual(sim.starts, 0)
            self.assertEqual(set(context), {"target", "scale", "mass_kg", "sliding_friction",
                                           "x_m", "y_m", "yaw_rad", *CONTROLS})
            self.assertEqual(context["x_m"], 0.51)
            if prediction_error:
                raise RuntimeError("frozen model inference failed")
            return {"candidates": [{"candidate_index": index, "controls": dict(CONTROLS),
                                     "p_success": 0.5} for index in range(54)],
                    "decisions": [{"policy": name, "candidate_index": None if
                                   abstain and name == "speed_aware" else index,
                                   "controls": None if abstain and name == "speed_aware"
                                   else dict(CONTROLS), "p_success": None if abstain and
                                   name == "speed_aware" else 0.5}
                                  for index, name in enumerate(POLICIES)],
                    "inference_wall_s": 0.012}

        original_restore = runner._restore
        restore_count = 0

        def restore(*args):
            nonlocal restore_count
            restore_count += 1
            if restore_failure and restore_count == 2:
                # Fail the full-state comparison, not just the visible pose.
                original_forward = _FakeMujoco.mj_forward

                def corrupt(model, data):
                    original_forward(model, data)
                    data.qacc_warmstart[0] += 1.0

                with patch.object(_FakeMujoco, "mj_forward", corrupt):
                    return original_restore(*args)
            return original_restore(*args)

        with patch.object(runner, "_verified_source", return_value={"scene.xml": "sha"}), \
                patch.object(runner, "_native_runtime", native), \
                patch.object(runner, "_load_model", return_value=object()), \
                patch.object(runner, "_restore", restore), \
                patch.object(policy, "candidate_predictions", predict):
            result = runner.run_pair(self.work, str(self.root), "unused-model", str(self.root))
        self.assertEqual(_read_json(self.root / "pairs/pair-0/pair.json"), result)
        return result

    def test_one_settling_prefix_and_bit_exact_restarts_before_every_action(self):
        result = self.run_pair()
        sim = self.fixture["sim"]
        self.assertEqual(sim.total_steps, 500 + 5 * 2)
        self.assertEqual(sim.starts, 5)
        self.assertTrue(sim.closed)
        with np.load(self.root / result["snapshot_path"], allow_pickle=False) as snapshot:
            state = snapshot["state"]
            expected_hash = hashlib.sha256(
                state.dtype.str.encode("ascii") + json.dumps(list(state.shape),
                separators=(",", ":")).encode("ascii") + state.tobytes(order="C")).hexdigest()
            self.assertEqual(result["snapshot_sha256"], expected_hash)
            for actual in sim.started_states:
                self.assertEqual(actual.tobytes(), state.tobytes())
        prefix = _read_dense(self.root / result["shared_settle_path"])
        self.assertEqual(len(prefix), 500)
        self.assertEqual(prefix[-1]["step_index"], 500)
        for opportunity in result["opportunities"]:
            self.assertEqual(opportunity["status"], "completed")
            self.assertIs(opportunity["success"], False)
            self.assertEqual(opportunity["restored_state_sha256"], expected_hash)
            self.assertAlmostEqual(opportunity["execution_sim_s"], 0.004)
            dense = _read_dense(self.root / opportunity["dense_path"])
            self.assertEqual(len(dense), 3)
            self.assertEqual(dense[0]["shared_settle_sha256"], result["shared_settle_sha256"])
            self.assertEqual([row["step_index"] for row in dense[1:]], [501, 502])
            self.assertAlmostEqual(dense[1]["time_s"], 1.002)
            raw = _read_json(self.root / opportunity["raw_path"])
            self.assertEqual(raw["trial_status"], "completed")
            self.assertEqual(raw["phase_order"], ["idle", "prepare", "failed"])
            self.assertIsNone(raw["phase_first_sim_s"]["idle"])
            self.assertEqual(raw["phase_first_sim_s"]["prepare"], 0.0)
            self.assertEqual(opportunity["raw_sha256"], hashlib.sha256(
                (self.root / opportunity["raw_path"]).read_bytes()).hexdigest())

    def test_predictions_persist_before_actions_and_abstention_is_an_opportunity(self):
        result = self.run_pair(abstain=True)
        self.assertEqual(len(result["opportunities"]), 5)
        self.assertEqual(self.fixture["sim"].starts, 4)
        self.assertEqual(self.fixture["sim"].total_steps, 508)
        prediction_bytes = (self.root / result["predictions_path"]).read_bytes()
        self.assertEqual(prediction_bytes, self.fixture["prediction_bytes"])
        self.assertEqual(hashlib.sha256(prediction_bytes).hexdigest(), result["predictions_sha256"])
        abstention = result["opportunities"][-1]
        self.assertEqual(abstention["status"], "abstained")
        self.assertFalse(abstention["attempted"])
        for key in ("success", "execution_sim_s", "raw_path", "dense_path",
                    "restored_state_sha256"):
            self.assertIsNone(abstention[key])

    def test_full_state_restore_mismatch_refuses_action_and_later_restore_can_recover(self):
        result = self.run_pair(restore_failure=True)
        self.assertEqual(self.fixture["sim"].starts, 4)
        refused = result["opportunities"][1]
        self.assertEqual(refused["status"], "invalid_initial_state")
        self.assertFalse(refused["attempted"])
        self.assertIsNone(refused["success"])
        self.assertIn("bit-exact", refused["error"]["message"])
        self.assertEqual(result["opportunities"][2]["status"], "completed")

    def test_software_fault_is_nonlabel_and_restored_later_actions_still_run(self):
        self.fixture["fault_first"] = "software"
        result = self.run_pair()
        failed = result["opportunities"][0]
        self.assertEqual(failed["status"], "internal_error")
        self.assertTrue(failed["attempted"])
        self.assertIsNone(failed["success"])
        self.assertIsNone(failed["execution_sim_s"])
        raw = _read_json(self.root / failed["raw_path"])
        self.assertEqual(raw["trial_status"], "error")
        self.assertIn("controller exception", raw["error"]["traceback"])
        self.assertTrue(all(row["status"] == "completed" for row in result["opportunities"][1:]))

    def test_python_numeric_and_native_warning_are_not_physical_failures(self):
        self.fixture["fault_first"] = "numeric"
        result = self.run_pair()
        failed = result["opportunities"][0]
        self.assertEqual(failed["status"], "numerical_error")
        self.assertIsNone(failed["success"])
        raw = _read_json(self.root / failed["raw_path"])
        self.assertEqual(raw["python_numeric_warning_count"], 1)
        self.assertEqual(raw["warnings"], ["mjWARN_BADQPOS"])
        self.assertEqual(result["opportunities"][1]["status"], "completed")
        for actual in self.fixture["sim"].started_states[1:]:
            self.assertEqual(actual.tobytes(), self.fixture["sim"].started_states[0].tobytes())

    def test_invalid_preconditions_are_nonattempts_not_negative_labels(self):
        self.fixture["precondition_error"] = "target is not table supported"
        result = self.run_pair()
        self.assertEqual(self.fixture["sim"].starts, 0)
        self.assertEqual(self.fixture["sim"].total_steps, 500)
        self.assertEqual(len(result["opportunities"]), 5)
        for item in result["opportunities"]:
            self.assertEqual(item["status"], "invalid_initial_state")
            self.assertFalse(item["attempted"])
            self.assertIsNone(item["success"])
            self.assertIsNotNone(item["raw_path"])

    def test_initialization_fault_preserves_all_five_opportunities(self):
        with patch.object(runner, "_verified_source", side_effect=RuntimeError("source changed")):
            result = runner.run_pair(self.work, str(self.root), "unused", str(self.root))
        self.assertEqual([row["policy"] for row in result["opportunities"]], list(POLICIES))
        self.assertFalse(result["source_verified"])
        self.assertTrue(all(row["status"] == "internal_error" and row["success"] is None
                            and not row["attempted"] for row in result["opportunities"]))
        self.assertIn("source changed", result["error"]["traceback"])

    def test_inference_fault_leaves_shared_evidence_but_never_invokes_any_action(self):
        result = self.run_pair(prediction_error=True)
        self.assertEqual(self.fixture["sim"].starts, 0)
        self.assertEqual(self.fixture["sim"].total_steps, 500)
        self.assertIsNotNone(result["snapshot_sha256"])
        self.assertIsNone(result["predictions_path"])
        self.assertEqual(len(result["opportunities"]), 5)
        self.assertTrue(all(row["status"] == "internal_error" and not row["attempted"]
                            and row["success"] is None for row in result["opportunities"]))

    def test_wrong_cached_simulator_module_is_refused_without_changing_import_path(self):
        import sys

        (self.root / "grasp_study_physics.py").touch()
        wrong_module = SimpleNamespace(__file__=str(self.root / "elsewhere/physics.py"))
        original_path = sys.path[:]
        with patch.dict(sys.modules, {"grasp_study_physics": wrong_module}):
            with self.assertRaisesRegex(RuntimeError, "outside source_repo"):
                with runner._native_runtime(self.root):
                    self.fail("A wrong native module must never be yielded")
        self.assertEqual(sys.path, original_path)

    def test_observer_detects_predicate_mutation_instead_of_labelling_a_failure(self):
        sim = _FakeSimulation(dict(self.work["settings"]), self.fixture)
        observer = runner._DenseObserver(sim, np, _FakeMujoco)
        original = sim.skill.grasp_postconditions

        def mutating_predicate():
            sim.data.ctrl[0] += 1.0
            return original()

        sim.skill.grasp_postconditions = mutating_predicate
        import io
        with self.assertRaisesRegex(RuntimeError, "Dense observer changed"):
            observer.step(io.StringIO(), 1)
        self.assertFalse(observer.read_only_checks_passed)


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "native MuJoCo not installed")
class NativeSnapshotTests(unittest.TestCase):
    def test_restores_real_integration_state_and_pose_without_stepping_or_resetting_world(self):
        import mujoco

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep=".002"/><worldbody><body name="object">'
            '<joint name="slide" type="slide" axis="0 0 1"/>'
            '<geom type="sphere" size=".02" mass=".1"/></body></worldbody>'
            '<actuator><motor joint="slide"/></actuator></mujoco>')
        data = mujoco.MjData(model)
        for _ in range(5):
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, state, spec)
        resets = []
        sim = SimpleNamespace(model=model, data=data, settings={"target": "object"},
                              skill=SimpleNamespace(reset=lambda: resets.append("skill")),
                              collisions=SimpleNamespace(reset=lambda: resets.append("collisions")),
                              _numerical_failure="previous attempt failed")
        sim.get_object_pose = lambda name: {"name": name, "position_m": data.xpos[1].tolist(),
                                            "quaternion_wxyz": data.xquat[1].tolist()}
        pose = sim.get_object_pose("object_object")
        data.qpos[:] = 0.4
        data.qvel[:] = 2.0
        data.ctrl[:] = 0.7
        data.qacc_warmstart[:] = 123.0
        data.time = 10.0
        restored = runner._restore(sim, np, mujoco, state, spec, pose)
        actual = np.empty_like(state)
        mujoco.mj_getState(model, data, actual, spec)
        self.assertEqual(actual.tobytes(), state.tobytes())
        self.assertEqual(restored, runner._state_sha256(state))
        self.assertEqual(resets, ["skill", "collisions"])
        self.assertIsNone(sim._numerical_failure)


if __name__ == "__main__":
    unittest.main()
