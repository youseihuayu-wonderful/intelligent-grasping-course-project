"""Public-data rehearsal and integrity boundaries; never open the sealed final plan."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from final_evaluation import (CONSTANT, INPUT_FIELDS, LABEL_FIELDS, ROOT,
                              csv_bytes, digest, locked_predictions, parse_batch, payload,
                              predict, prepare_development, public_policy, read_csv, score,
                              validate_inputs)
from final_model_review import runtime_versions


@unittest.skipUnless(hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "Trusted inference requires POSIX directory-descriptor support")
class FinalEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory()
        cls.root = Path(cls.workspace.name)
        cls.export = cls.root / "public_export"
        cls.prepared = prepare_development(cls.export)
        cls.review = cls.root / "review.json"
        cls.review.write_bytes(payload({
            "schema_version": 1, "purpose": "development", "reviewed_by": "isolated reference regression test",
            "models": [{"model_id": "logistic_reference", "output_kind": "probability",
                        "artifact_path": "results/logistic_baseline_v1/model.joblib",
                        "artifact_sha256": "487a03486b52b84613015c4d2ae9aa805b808557286821485f34db1582e7300d",
                        "source_files": {"baseline.py": digest((ROOT / "baseline.py").read_bytes())},
                        "environment": runtime_versions()}]}))
        cls.locked = cls.root / "locked"
        cls.prediction = predict(cls.export / "batch", cls.review, digest(cls.review.read_bytes()), cls.locked)

    @classmethod
    def tearDownClass(cls):
        # Generated snapshots are intentionally read-only; make only these disposable files writable.
        for path in cls.root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                path.chmod(0o600)
        cls.workspace.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def labels(self):
        return read_csv((self.export / "labels/labels.csv").read_bytes(), LABEL_FIELDS)

    def write_labels(self, rows):
        path = self.work / "labels.csv"
        content = csv_bytes(rows, LABEL_FIELDS)
        path.write_bytes(content)
        return path, digest(content)

    def test_reordered_labels_score_by_identity_not_position(self):
        original = self.labels()
        path, sha = self.write_labels(list(reversed(original)))
        result = score(self.locked, self.prediction["lock_sha256"], path, sha, self.work / "score")
        self.assertEqual(result["purpose"], "development")
        self.assertEqual(result["class_support"], {"0": 180, "1": 140})
        self.assertEqual(result["new_simulation_trials"], 0)
        lock, rows, predictions = locked_predictions(self.locked, self.prediction["lock_sha256"])
        truth = {row["trial_id"]: int(row["success"]) for row in original}
        expected = [[0, 0], [0, 0]]
        for row, probability in zip(rows, predictions["logistic_reference"], strict=True):
            expected[truth[row["trial_id"]]][int(probability >= 0.5)] += 1
        self.assertEqual(result["metrics"]["logistic_reference"]["confusion_matrix"], expected)
        self.assertEqual(lock["reference"], CONSTANT)

    def test_tampered_prediction_is_rejected_before_labels_are_read(self):
        target = self.work / "locked"
        shutil.copytree(self.locked, target)
        prediction = target / "predictions_000.csv"
        prediction.chmod(0o600)
        prediction.write_bytes(prediction.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Locked file changed"):
            score(target, self.prediction["lock_sha256"], self.work / "absent_labels.csv", "0" * 64, self.work / "out")

    def test_rewritten_manifest_cannot_replace_external_lock_commitment(self):
        target = self.work / "locked"
        shutil.copytree(self.locked, target)
        path = target / "prediction_lock.json"
        lock = json.loads(path.read_bytes())
        lock["train_prior"] = 0.99
        path.chmod(0o600)
        path.write_bytes(payload(lock))
        with self.assertRaisesRegex(ValueError, "lock commitment mismatch"):
            locked_predictions(target, self.prediction["lock_sha256"])

    def test_implementation_drift_is_rejected_before_label_access(self):
        runtime = self.work / "changed_runtime"
        runtime.mkdir()
        lock = json.loads((self.locked / "prediction_lock.json").read_bytes())
        for name in lock["implementation_sha256"]:
            content = (ROOT / name).read_bytes()
            if name == "evaluation_statistics.py":
                content += b"\n# changed after prediction freeze\n"
            (runtime / name).write_bytes(content)
        with mock.patch("final_evaluation.ROOT", runtime):
            with self.assertRaisesRegex(ValueError, "Implementation changed"):
                score(self.locked, self.prediction["lock_sha256"], self.work / "absent.csv",
                      "0" * 64, self.work / "out")

    def test_metric_runtime_drift_is_rejected_before_label_access(self):
        changed = {**runtime_versions(), "numpy": "different"}
        with mock.patch("final_evaluation.runtime_versions", return_value=changed):
            with self.assertRaisesRegex(ValueError, "Metric runtime changed"):
                score(self.locked, self.prediction["lock_sha256"], self.work / "absent.csv",
                      "0" * 64, self.work / "out")

    def test_wrong_label_commitment_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Label-file commitment mismatch"):
            score(self.locked, self.prediction["lock_sha256"], self.export / "labels/labels.csv", "0" * 64, self.work / "out")

    def test_missing_duplicate_nonlabel_and_mismatched_labels_block_scoring(self):
        original = self.labels()
        variants = {
            "missing": original[:-1],
            "duplicate": original[:-1] + [original[0]],
            "nonlabel": [{**original[0], "success": "invalid"}, *original[1:]],
            "wrong_group": [{**original[0], "group_id": "another_group"}, *original[1:]],
        }
        for name, rows in variants.items():
            with self.subTest(case=name):
                path, sha = self.write_labels(rows)
                with self.assertRaises(ValueError):
                    score(self.locked, self.prediction["lock_sha256"], path, sha, self.work / name)
                self.assertFalse((self.work / name).exists())

    def test_predict_rejects_label_columns(self):
        content = (self.export / "batch/inputs.csv").read_bytes()
        rows = read_csv(content, INPUT_FIELDS)
        leaked = csv_bytes([{**row, "success": "1"} for row in rows], (*INPUT_FIELDS, "success"))
        with self.assertRaisesRegex(ValueError, "exact CSV header"):
            read_csv(leaked, INPUT_FIELDS)

    def test_prediction_does_not_reopen_labeled_pilot_source(self):
        with mock.patch("final_evaluation.PILOT", self.work / "unavailable_labeled_source.csv"):
            result = predict(self.export / "batch", self.review, digest(self.review.read_bytes()),
                             self.work / "new_lock")
        self.assertFalse(result["labels_joined"])
        self.assertEqual(result["rows"], 320)

    def test_paired_draws_cannot_use_different_commands(self):
        manifest = json.loads((self.export / "batch/manifest.json").read_bytes())
        rows = read_csv((self.export / "batch/inputs.csv").read_bytes(), INPUT_FIELDS)
        changed = next(row for row in rows if row["trial_id"].endswith(".control_0.draw_1"))
        changed["opening_m"] = "0.04" if changed["opening_m"] == "0.08" else "0.08"
        policy, _ = public_policy()
        with self.assertRaisesRegex(ValueError, "Paired draws must share command"):
            validate_inputs(rows, manifest, policy)

    def test_distinct_candidate_ids_cannot_hide_duplicate_commands(self):
        manifest = json.loads((self.export / "batch/manifest.json").read_bytes())
        rows = read_csv((self.export / "batch/inputs.csv").read_bytes(), INPUT_FIELDS)
        baseline = rows[0]
        condition = baseline["trial_id"].split(".control_")[0]
        policy, _ = public_policy()
        for row in rows:
            if row["trial_id"].startswith(condition + ".control_1."):
                for name in policy["control_levels"]:
                    row[name] = baseline[name]
        with self.assertRaisesRegex(ValueError, "eight distinct candidate commands"):
            validate_inputs(rows, manifest, policy)

    def test_settled_observations_are_not_assumed_identical_to_nominal_pose(self):
        manifest = json.loads((self.export / "batch/manifest.json").read_bytes())
        rows = read_csv((self.export / "batch/inputs.csv").read_bytes(), INPUT_FIELDS)
        rows[0]["x_m"] = str(float(rows[0]["x_m"]) + 1e-9)
        policy, _ = public_policy()
        self.assertEqual(validate_inputs(rows, manifest, policy)["groups"], 20)

    def test_public_development_cannot_be_relabelled_as_final(self):
        manifest = json.loads((self.export / "batch/manifest.json").read_bytes())
        _, commitment = public_policy()
        manifest.update(purpose="independent_final", collection_plan_sha256=commitment["final_plan_sha256"],
                        source_dataset_sha256=digest(b"not a real new collection"))
        with self.assertRaises(ValueError):
            parse_batch(payload(manifest), (self.export / "batch/inputs.csv").read_bytes())

    def test_development_subset_or_rewritten_features_are_rejected(self):
        manifest = json.loads((self.export / "batch/manifest.json").read_bytes())
        rows = read_csv((self.export / "batch/inputs.csv").read_bytes(), INPUT_FIELDS)
        changed = [{**rows[0], "mass_kg": "0.45"}, *rows[1:]]
        for variant in (rows[:-1], changed):
            with self.subTest(rows=len(variant)):
                content = csv_bytes(variant, INPUT_FIELDS)
                altered = {**manifest, "inputs_sha256": digest(content)}
                with self.assertRaisesRegex(ValueError, "unchanged complete public pilot"):
                    parse_batch(payload(altered), content)

    def test_existing_output_and_protected_destinations_are_not_overwritten(self):
        before = (self.export / "batch/inputs.csv").read_bytes()
        with self.assertRaises(ValueError):
            prepare_development(self.export)
        self.assertEqual((self.export / "batch/inputs.csv").read_bytes(), before)
        with self.assertRaises(ValueError):
            prepare_development(ROOT / "data/forbidden_final_demo")


if __name__ == "__main__":
    unittest.main()
