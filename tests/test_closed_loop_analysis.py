"""Deterministic closed-loop denominator, pairing, and dense-evidence checks."""
import gzip
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from closed_loop_analysis import (
    CONTROLS, FAMILIES, POLICIES, _audit_pair, _bootstrap, _decisions,
    _metrics, _sha, _validate_plan, audit_and_summarize,
)


def plan_fixture():
    conditions = [{"condition_id": f"{family}-{i}", "target": family}
                  for family in FAMILIES for i in range(4)]
    pairs = [{"pair_id": f"{c['condition_id']}-{draw}", **c, "draw_index": draw,
              "model_sha256": "frozen-model", "protocol_sha256": "frozen-protocol",
              "settings": {"target": c["target"], "scale": 1., "mass_kg": .05,
                           "sliding_friction": 1., "bias_x_m": .001}}
             for c in conditions for draw in range(2)]
    return {"protocol_id": "closed-loop", "conditions": conditions, "pairs": pairs,
            "policy_names": list(POLICIES), "model_sha256": "frozen-model",
            "bootstrap_replicates": 2000, "bootstrap_seed": 5644}


def row_fixture(policy, condition="bowl-0", draw=0, status="completed", success=False):
    pair = f"{condition}-{draw}"
    return {"policy": policy, "condition_id": condition, "draw_index": draw,
            "pair_id": pair, "trial_id": f"{pair}.{policy}", "target": condition.split("-")[0],
            "candidate_index": 0, "p_success": .5, "controls": {}, "status": status,
            "attempted": status == "completed", "success": success if status == "completed" else None,
            "execution_sim_s": 2. if status == "completed" else None,
            "raw_path": None, "dense_path": None, "restored_state_sha256": None}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def save_gzip(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


def pair_fixture(root, plan):
    from mujoco import mjtState

    work = plan["pairs"][0]
    directory = root / "pairs" / work["pair_id"]
    directory.mkdir(parents=True)
    state = np.array([1., .2, .3], dtype=np.float64)
    np.savez(directory / "state.npz", state=state, state_spec=int(mjtState.mjSTATE_INTEGRATION), time_s=1.)
    digest = hashlib.sha256(state.dtype.str.encode() + json.dumps(list(state.shape), separators=(",", ":")).encode() + state.tobytes()).hexdigest()
    prefix = str(directory.relative_to(root))
    pair = {key: work[key] for key in ("pair_id", "condition_id", "target", "draw_index")}
    pair.update(snapshot_path=f"{prefix}/state.npz", snapshot_sha256=digest,
                snapshot_file_sha256=_sha(directory / "state.npz"),
                shared_settle_path=f"{prefix}/settling.jsonl.gz", predictions_path=f"{prefix}/predictions.json",
                inference_wall_s=.01, source_verified=True)
    source = Path(__file__).resolve().parents[1] / "data/v1/source_environment.json"
    pair["source_sha256"] = json.loads(source.read_text())["input_sha256"]
    predicates = dict.fromkeys(("bilateral_grip", "clear_of_table", "target_lifted", "relative_pose_stable", "verified_hold"), False)
    steps = []
    for i in range(1, 503):
        phase = "idle" if i <= 500 else "prepare" if i == 501 else "failed"
        steps.append({"record_type": "step", "step_index": i, "time_s": i*.002,
                      "phase": phase, "status": {"idle": "idle", "prepare": "running", "failed": "failed"}[phase],
                      "target_position_m": [.5, -.08, .75], "target_quaternion_wxyz": [1., 0., 0., 0.],
                      "tcp_position_m": [.5, -.08, .85], "reference_z_m": None, "hold_relative_m": None,
                      "target_contacts": [[10, 13, 4, -1, None]], "controller_predicates": predicates,
                      "read_only_state_unchanged": True})
    save_gzip(root / pair["shared_settle_path"], steps[:500])
    pair["shared_settle_sha256"] = _sha(root / pair["shared_settle_path"])
    candidates = [{"candidate_index": i, "controls": dict(zip(CONTROLS, values)), "p_success": .5}
                  for i, values in enumerate(itertools.product((.04, .10, .20), (.04, .08), (2, 4, 8), (0, .01, .02)))]
    decisions = _decisions(candidates)
    predictions = {"model_sha256": plan["model_sha256"], "protocol_sha256": work["protocol_sha256"],
                   "pair_id": work["pair_id"], "inference_wall_s": .01,
                   "snapshot_sha256": digest,
                   "context_features": {"target": "bowl", "scale": 1., "mass_kg": .05, "sliding_friction": 1.,
                                        "x_m": .5, "y_m": -.08, "yaw_rad": 0.,
                                        "opening_m": .08, "closing_force_n": 8, "close_trigger_m": 0, "descent_speed_m_s": .1},
                   "candidates": candidates, "decisions": decisions}
    save(root / pair["predictions_path"], predictions)
    pair["predictions_sha256"] = _sha(root / pair["predictions_path"])
    pair["opportunities"] = []
    for decision in decisions:
        p = decision["policy"]
        opportunity = row_fixture(p, status="abstained" if decision["candidate_index"] is None else "completed")
        opportunity.update(decision)
        if opportunity["attempted"]:
            opportunity.update(execution_sim_s=steps[-1]["time_s"] - 1., restored_state_sha256=digest,
                               raw_path=f"{prefix}/{p}.json", dense_path=f"{prefix}/{p}.jsonl.gz")
            pose = {"name": "bowl", "position_m": [.5, -.08, .75], "quaternion_wxyz": [1., 0., 0., 0.]}
            raw = {"trial_id": opportunity["trial_id"], "trial_status": "completed", "success": False,
                   "settings": {**work["settings"], **decision["controls"]}, "initial_pose": pose, "final_pose": pose,
                   "verified_hold_s": 0., "execution_sim_s": opportunity["execution_sim_s"], "warnings": [],
                   "postconditions": predicates, "phase_order": ["idle", "prepare", "failed"],
                   "phase_first_sim_s": {"idle": None, "prepare": 0., "failed": steps[-1]["time_s"] - 1.}}
            header = {"record_type": "header", "schema_version": 1, "trial_id": opportunity["trial_id"],
                      "physics_step_s": .002, "target_body_id": 1, "finger_body_ids": [2, 3], "table_body_id": 4,
                      "contact_row_columns": ["target_geom_id", "other_geom_id", "other_body_id", "efc_address", "normal_force_n"],
                      "finger_normal_force_threshold_n": .01, "minimum_lift_m": .10, "relative_position_tolerance_m": .01,
                      **{k: pair[k] for k in ("shared_settle_path", "shared_settle_sha256", "snapshot_sha256")}}
            raw.update(snapshot_sha256=digest, initial_state_fingerprint="a" * 64)
            save(root / opportunity["raw_path"], raw)
            save_gzip(root / opportunity["dense_path"], [header, *steps[500:]])
            opportunity["raw_sha256"] = _sha(root / opportunity["raw_path"])
            opportunity["dense_sha256"] = _sha(root / opportunity["dense_path"])
        pair["opportunities"].append(opportunity)
    save(directory / "pair.json", pair)
    return work, pair


class DenominatorTests(unittest.TestCase):
    def test_abstentions_are_opportunities_not_failures(self):
        rows = [row_fixture("speed_aware", success=True), row_fixture("speed_aware", draw=1),
                row_fixture("speed_aware", "bowl-1", status="abstained")]
        metrics = _metrics(rows)
        self.assertEqual(metrics["opportunities"], 3)
        self.assertEqual(metrics["failures"], 1)
        self.assertEqual(metrics["success_per_attempt"], .5)
        self.assertEqual(metrics["completion_per_opportunity"], 1/3)
        self.assertEqual(metrics["coverage"], 2/3)
        self.assertEqual(metrics["total_attempt_sim_s_per_success"], 4.)

    def test_no_success_time_ratio_is_undefined(self):
        metrics = _metrics([row_fixture("fixed_slow")])
        self.assertIsNone(metrics["total_attempt_sim_s_per_success"])
        self.assertIsNone(metrics["mean_successful_execution_sim_s"])
        self.assertEqual(metrics["mean_failed_execution_sim_s"], 2.)

    def test_nonlabels_block_complete_time_accounting(self):
        rows = [row_fixture("fixed_slow", success=True), row_fixture("fixed_slow", draw=1, status="numerical_error")]
        metrics = _metrics(rows)
        self.assertEqual(metrics["invalids"], 1)
        self.assertEqual(metrics["opportunities"], 2)
        self.assertIsNone(metrics["total_attempt_sim_s_per_success"])
        self.assertFalse(metrics["time_is_complete"])

    def test_plan_rejects_duplicate_draw_and_missing_family(self):
        plan = plan_fixture()
        plan["pairs"][1]["draw_index"] = 0
        with self.assertRaisesRegex(ValueError, "draws"):
            _validate_plan(plan)
        plan = plan_fixture()
        plan["conditions"][0]["target"] = "pen"
        with self.assertRaisesRegex(ValueError, "family"):
            _validate_plan(plan)


class EvidenceTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional physical-study runtime not installed")
    def test_real_dense_shared_prefix_is_reconstructed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_fixture()
            work, pair = pair_fixture(root, plan)
            rows, audits, elapsed = _audit_pair(root, plan, work)
            self.assertEqual(len(rows), 5)
            self.assertEqual(len(audits), 4)
            self.assertEqual(audits[0]["step_count"], 502)
            self.assertEqual(audits[0]["settling_step_count"], 500)
            self.assertEqual(elapsed, .01)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional physical-study runtime not installed")
    def test_rejects_different_restored_state_and_frozen_decision(self):
        for field, value in (("restored_state_sha256", "different"), ("candidate_index", 0)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = plan_fixture()
                work, pair = pair_fixture(root, plan)
                pair["opportunities"][0][field] = value
                save(root / "pairs" / work["pair_id"] / "pair.json", pair)
                with self.assertRaises(ValueError):
                    _audit_pair(root, plan, work)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional physical-study runtime not installed")
    def test_missing_dense_evidence_is_not_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_fixture()
            work, pair = pair_fixture(root, plan)
            (root / pair["opportunities"][0]["dense_path"]).unlink()
            with self.assertRaisesRegex(ValueError, "Missing/unsafe"):
                _audit_pair(root, plan, work)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional physical-study runtime not installed")
    def test_mutated_prediction_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_fixture()
            work, pair = pair_fixture(root, plan)
            path = root / pair["predictions_path"]
            path.write_text(path.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                _audit_pair(root, plan, work)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional physical-study runtime not installed")
    def test_inference_fault_after_settling_is_a_nonlabel_not_missing_trial_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_fixture()
            work, pair = pair_fixture(root, plan)
            for opportunity in pair["opportunities"]:
                for key in ("raw_path", "dense_path"):
                    if opportunity[key] is not None:
                        (root / opportunity[key]).unlink()
            (root / pair["predictions_path"]).unlink()
            pair.update(predictions_path=None, predictions_sha256=None, inference_wall_s=None,
                        opportunities=[row_fixture(p, work["condition_id"], work["draw_index"], "internal_error")
                                       for p in POLICIES])
            save(root / "pairs" / work["pair_id"] / "pair.json", pair)
            rows, audits, elapsed = _audit_pair(root, plan, work)
            self.assertEqual(sum(row["attempted"] for row in rows), 0)
            self.assertTrue(all(row["success"] is None for row in rows))
            self.assertTrue(audits[0]["nonlabel_before_prediction"])
            self.assertEqual(elapsed, 0.0)

    def test_absent_pairs_block_full_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Missing/extra pair"):
                audit_and_summarize(Path(tmp), plan_fixture())

    def test_initialization_faults_preserve_all_200_nonlabels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_fixture()
            for work in plan["pairs"]:
                pair = {k: work[k] for k in ("pair_id", "condition_id", "target", "draw_index")}
                pair["opportunities"] = [row_fixture(p, work["condition_id"], work["draw_index"], "internal_error") for p in POLICIES]
                save(root / "pairs" / work["pair_id"] / "pair.json", pair)
            summary = audit_and_summarize(root, plan)
            self.assertFalse(summary["complete_matched_comparison"])
            self.assertEqual(len(summary["nonlabel_invalid_opportunities"]), 200)
            self.assertEqual(summary["policies"]["fixed_slow"]["opportunities"], 40)
            interval = summary["uncertainty"]["policies"]["fixed_slow"]["completion_per_opportunity"]
            self.assertEqual(interval["undefined_replicates"], 2000)
            self.assertTrue((root / "bootstrap_weights.json").is_file())


class BootstrapTests(unittest.TestCase):
    def test_paired_family_sampling_and_undefined_ratios(self):
        plan = plan_fixture()
        rows = [row_fixture(p, c["condition_id"], draw, success=(i == 0))
                for i, c in enumerate(plan["conditions"]) for draw in range(2) for p in POLICIES]
        weights, intervals = _bootstrap(rows, _validate_plan(plan))
        expected = np.random.default_rng(5644).integers(0, 4, size=(2000, 5, 4)).tolist()
        self.assertEqual(weights["condition_indices"], expected)
        self.assertTrue(all(d["opportunities"] == 40 for d in weights["denominators"]["fixed_slow"]))
        paired = intervals["paired_differences"]["success_first-minus-fixed_slow"]
        self.assertEqual(paired["completion_per_opportunity"]["lower"], 0.)
        self.assertEqual(paired["completion_per_opportunity"]["upper"], 0.)
        undefined = sum(0 not in draw[0] for draw in expected)
        ratio = paired["total_attempt_sim_s_per_success"]
        self.assertEqual(ratio["undefined_replicates"], undefined)
        self.assertEqual(ratio["valid_replicates"] + undefined, 2000)
        self.assertEqual(ratio["lower"], 0.)
        self.assertEqual(ratio["upper"], 0.)


if __name__ == "__main__":
    unittest.main()
