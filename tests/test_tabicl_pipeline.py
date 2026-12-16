"""Consumer-visible probability, identity, leakage and trusted-bundle edge cases."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from baseline import FEATURES
from data_access import make_preprocessor
from evaluation_submission import FIELDS
from models.tabicl_v2.config import digest, load_plan
from models.tabicl_v2.pipeline import (
    RawFeatureGuard, build_pipeline, fit_pipeline, load_bundle,
    predict_success, save_bundle, success_probabilities, write_predictions,
)

ROOT = Path(__file__).resolve().parents[1]


def feature_row(index, target="bowl"):
    row = {key: float(index + offset + 1) for offset, key in enumerate(FEATURES[1:])}
    row["target"] = target
    return row


def partition():
    return {
        "X": [feature_row(0), feature_row(1), feature_row(2)],
        "y": np.array([0, 1, 0]),
        "groups": np.array(["g8", "g3", "g8"]),
        "metadata": [
            {"row_index": 23, "trial_id": "trial-23", "group_id": "g8", "split": "train"},
            {"row_index": 4, "trial_id": "trial-4", "group_id": "g3", "split": "train"},
            {"row_index": 29, "trial_id": "trial-29", "group_id": "g8", "split": "train"},
        ],
    }


class ProbabilityTests(unittest.TestCase):
    def test_selects_positive_class_by_identity_not_position(self):
        matrix = np.array([[0.25, 0.75], [0.9, 0.1], [0.5, 0.5]], dtype=np.float64)
        actual = success_probabilities([1, 0], matrix, expected_rows=3)
        np.testing.assert_array_equal(actual, matrix[:, 0])
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_array_equal(matrix, [[0.25, 0.75], [0.9, 0.1], [0.5, 0.5]])

    def test_rejects_ambiguous_or_nonbinary_class_sets(self):
        for classes in ([1], [0], [0, 0], [1, 1], [0, 2], [1, 2], [0, 1, 2],
                        ["0", "1"], [0, np.nan], [[0, 1]]):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                success_probabilities(classes, [[0.4, 0.6]], expected_rows=1)

    def test_rejects_invalid_shape_domain_and_row_mass(self):
        invalid = ([0.4, 0.6], [[1]], [[0.2, 0.3, 0.5]], [[0.2, 0.8], [0.3, 0.7]],
                   [[-0.01, 1.01]], [[np.nan, 0.5]], [[np.inf, 0]], [[0.4, 0.4]],
                   [["0.4", "0.6"]], [[0.5 + 0j, 0.5 + 0j]])
        for matrix in invalid:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                success_probabilities([0, 1], matrix, expected_rows=1)
        for count in (-1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                success_probabilities([0, 1], [[0.4, 0.6]], expected_rows=count)

    def test_float32_roundoff_is_not_renormalized(self):
        matrix = np.array([[0.3, 0.7], [0.1, 0.9]], dtype=np.float32)
        actual = success_probabilities([0, 1], matrix, expected_rows=2)
        np.testing.assert_array_equal(actual, matrix[:, 1].astype(np.float64))
        self.assertEqual(success_probabilities([0, 1], np.empty((0, 2)), expected_rows=0).shape, (0,))


class GuardAndBatchTests(unittest.TestCase):
    def test_encoder_learns_only_context_categories_without_scaling_or_row_copies(self):
        rows = [feature_row(1), feature_row(3)]
        guard = RawFeatureGuard()
        self.assertIs(guard.fit_transform(rows), rows)
        self.assertIs(guard.transform(rows), rows)
        preprocessing = Pipeline([("guard", guard), ("preprocessor", make_preprocessor(scale=False))])
        preprocessing.fit(rows)
        held = preprocessing.transform([feature_row(100, "unseen-target")])
        names = preprocessing.named_steps["preprocessor"].get_feature_names_out().tolist()
        self.assertNotIn("target=unseen-target", names)
        self.assertEqual(held[0, names.index("mass_kg")], feature_row(100)["mass_kg"])
        self.assertEqual(held[0, names.index("target=bowl")], 0)

    def test_guard_rejects_extra_missing_and_non_numeric_predictors(self):
        valid = feature_row(1)
        invalid = []
        for key in ("success", "row_index", "trial_id", "group_id", "split"):
            invalid.append({**valid, key: 1})
        missing = dict(valid)
        del missing["mass_kg"]
        invalid.append(missing)
        for value in ("3.0", np.nan, np.inf, True, [1.0]):
            invalid.append({**valid, "mass_kg": value})
        invalid.extend(({**valid, "target": 3}, {**valid, "target": ""}))
        guard = RawFeatureGuard().fit([valid])
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                guard.transform([row])
            with self.subTest(fit_row=row), self.assertRaises(ValueError):
                RawFeatureGuard().fit([row])

    def test_real_estimator_chunking_preserves_order_and_final_partial_chunk(self):
        rows = [feature_row(index) for index in range(12)]
        pipeline = Pipeline([
            ("guard", RawFeatureGuard()), ("preprocessor", make_preprocessor(scale=False)),
            ("classifier", LogisticRegression(random_state=7)),
        ]).fit(rows, [0] * 6 + [1] * 6)
        queries = [rows[index] for index in (11, 0, 8, 2, 7)]
        expected = pipeline.predict_proba(queries)[:, list(pipeline.classes_).index(1)]
        for size in (1, 2, 3, 128):
            with self.subTest(batch_size=size):
                np.testing.assert_allclose(predict_success(pipeline, queries, batch_size=size),
                                           expected, atol=1e-14, rtol=1e-14)
        with self.assertRaises(ValueError):
            predict_success(pipeline, [queries[0], {**queries[1], "success": 1}], batch_size=1)

    def test_empty_query_never_needs_a_fitted_estimator(self):
        pipeline = Pipeline([("classifier", LogisticRegression())])
        result = predict_success(pipeline, [], batch_size=128)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.dtype, np.float64)
        for size in (0, -1, True, 2.5):
            with self.subTest(batch_size=size), self.assertRaises(ValueError):
                predict_success(pipeline, [], batch_size=size)

    def test_invalid_context_labels_fail_before_optional_model_loading(self):
        rows = [feature_row(0), feature_row(1)]
        for labels in ([0, 0], [1, 1], [0, 2], [0], [[0], [1]], [np.nan, 1], ["0", "1"]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                fit_pipeline({}, {}, rows, labels, root=ROOT)

    def test_missing_checkpoint_and_download_override_are_rejected(self):
        plan = json.loads((ROOT / "protocols/tabicl_v2_comparison_v1.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                build_pipeline(plan, {}, root=Path(directory))
            with self.assertRaises(ValueError):
                build_pipeline(plan, {"allow_auto_download": True}, root=Path(directory))


class PredictionExportTests(unittest.TestCase):
    def test_export_retains_nonmonotonic_original_identities_train_split_and_ties(self):
        part = partition()
        values = np.array([np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            write_predictions(path, part, values)
            original = path.read_bytes()
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                self.assertEqual(reader.fieldnames, FIELDS)
            for index, row in enumerate(rows):
                for field, value in part["metadata"][index].items():
                    self.assertEqual(row[field], str(value))
                self.assertEqual(row["success"], str(part["y"][index]))
                self.assertEqual(row["p_success"], repr(float(values[index])))
            self.assertEqual([row["predicted_success"] for row in rows], ["0", "1", "1"])
            with self.assertRaises(FileExistsError):
                write_predictions(path, part, values)
            self.assertEqual(path.read_bytes(), original)

    def test_invalid_partition_or_probability_never_creates_partial_csv(self):
        cases = []
        for probabilities in ([0.5], [0.5, np.nan, 0.5], [-0.1, 0.5, 0.5], [0.5, 1.1, 0.5]):
            cases.append((partition(), probabilities))
        for key in ("X", "y", "groups", "metadata"):
            part = partition()
            part[key] = part[key][:-1]
            cases.append((part, [0.5] * 3))
        for field, value in (("trial_id", "trial-23"), ("row_index", 23), ("row_index", -1),
                             ("row_index", "4"), ("group_id", "wrong-group"),
                             ("split", "historical_test"), ("trial_id", "")):
            part = partition()
            part["metadata"][1][field] = value
            cases.append((part, [0.5] * 3))
        part = partition()
        part["y"][1] = 2
        cases.append((part, [0.5] * 3))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            for part, probabilities in cases:
                with self.subTest(part=part, probabilities=probabilities), self.assertRaises(ValueError):
                    write_predictions(path, part, probabilities)
                self.assertFalse(path.exists())


class BundleIntegrityTests(unittest.TestCase):
    @staticmethod
    def archive(path, *, changes=None, extra=None, manifest_change=None):
        # These deliberately non-pickle bytes must be rejected before loading.
        contents = {"preprocessing.pkl": b"not preprocessing", "classifier.pkl": b"not a classifier"}
        manifest = {
            "schema_version": 1, "format": "trusted-tabicl-v2-bundle",
            "persistence": {"save_model_weights": True, "save_training_data": True, "save_kv_cache": False},
            "components": {name: {"sha256": hashlib.sha256(value).hexdigest(), "size_bytes": len(value)}
                           for name, value in contents.items()},
        }
        if manifest_change:
            manifest_change(manifest)
        contents.update(changes or {})
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as archive:
            for name, content in contents.items():
                archive.writestr(name, content)
            archive.writestr("manifest.json", json.dumps(manifest))
            if extra:
                archive.writestr(*extra)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_outer_hash_mismatch_rejected_without_deserializing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.zip"
            self.archive(path)
            with self.assertRaisesRegex(ValueError, "Bundle SHA-256 mismatch"):
                load_bundle(path, expected_sha256="0" * 64)
            for digest in ("", "A" * 64, None):
                with self.subTest(digest=digest), self.assertRaises(ValueError):
                    load_bundle(path, expected_sha256=digest)

    def test_all_component_hashes_are_checked_before_either_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.zip"
            digest = self.archive(path, changes={"classifier.pkl": b"bad a classifier"})
            with self.assertRaisesRegex(ValueError, "component SHA-256 mismatch: classifier.pkl"):
                load_bundle(path, expected_sha256=digest)

    def test_missing_or_extra_archive_members_and_bad_sizes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, extra in enumerate((("../outside.pkl", b"x"), ("unexpected.txt", b"x"))):
                path = Path(directory) / f"extra-{index}.zip"
                digest = self.archive(path, extra=extra)
                with self.assertRaisesRegex(ValueError, "exactly the three"):
                    load_bundle(path, expected_sha256=digest)
            path = Path(directory) / "bad-size.zip"
            digest = self.archive(path, manifest_change=lambda manifest:
                                  manifest["components"]["classifier.pkl"].update(size_bytes=999))
            with self.assertRaisesRegex(ValueError, "component size mismatch"):
                load_bundle(path, expected_sha256=digest)
            path = Path(directory) / "missing.zip"
            with zipfile.ZipFile(path, "x") as archive:
                archive.writestr("manifest.json", "{}")
            with self.assertRaisesRegex(ValueError, "exactly the three"):
                load_bundle(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _exercise_real_checkpoint_bundle(directory):
    """Run in a separate process so Torch thread settings cannot leak into tests."""
    plan = json.loads((ROOT / "protocols/tabicl_v2_comparison_v1.json").read_text())
    temporary = Path(directory)
    parameters = plan["future_smoke"]["configuration"]
    rows = [feature_row(index, "bowl" if index % 2 else "glass") for index in range(32)]
    labels = np.array([index % 2 for index in range(32)])
    pipeline, details = fit_pipeline(plan, parameters, rows, labels, root=ROOT)
    case = unittest.TestCase()
    case.assertEqual(details["context_rows"], len(rows))
    case.assertEqual(details["classes"], [0, 1])
    case.assertGreaterEqual(details["fit_seconds"], details["checkpoint_load_seconds"])
    classifier = pipeline.named_steps["classifier"]
    before = {key: prep.standard_scaler_.mean_.copy()
              for key, prep in classifier.ensemble_generator_.preprocessors_.items()}
    other_rows = [feature_row(index, "plate") for index in range(8)]
    other, other_details = fit_pipeline(plan, parameters, other_rows, 1 - labels[:8], root=ROOT)
    case.assertEqual(other_details["context_rows"], 8)
    case.assertIn("target=plate", other_details["encoded_feature_names"])
    case.assertNotIn("target=bowl", other_details["encoded_feature_names"])
    case.assertNotIn("target=plate", details["encoded_feature_names"])
    case.assertEqual(classifier.n_samples_in_, 32)
    np.testing.assert_array_equal(classifier.ensemble_generator_.y_, labels)
    del other
    queries = [feature_row(index, "unseen-target") for index in (100, 3, 25)]
    expected = predict_success(pipeline, queries, batch_size=128)
    for key, mean in before.items():
        np.testing.assert_array_equal(classifier.ensemble_generator_.preprocessors_[key].standard_scaler_.mean_, mean)
    case.assertNotIn("target=unseen-target", details["encoded_feature_names"])
    # Embedded weights must suffice with an unavailable serialized source path
    # and an empty, offline Hub cache. Never move the real checkpoint.
    pipeline.named_steps["classifier"].model_path = str(temporary / "absent.ckpt")
    path = temporary / "trusted.zip"
    result = save_bundle(pipeline, path, plan=plan, provenance={"purpose": "offline-checkpoint-test"})
    with case.assertRaises(FileExistsError):
        save_bundle(pipeline, path, plan=plan, provenance={})
    restored = load_bundle(path, expected_sha256=result["sha256"])
    np.testing.assert_allclose(predict_success(restored, queries, batch_size=2), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(predict_success(restored, queries[::-1], batch_size=1)[::-1],
                               expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(predict_success(restored, queries, batch_size=128) >= 0.5, expected >= 0.5)
    with case.assertRaises(ValueError):
        predict_success(restored, [{**queries[0], "success": 1}], batch_size=128)


@unittest.skipUnless(os.environ.get("TABICL_REAL_CHECKPOINT_TESTS") == "1",
                     "Set TABICL_REAL_CHECKPOINT_TESTS=1 in the pinned offline environment")
class RealCheckpointTests(unittest.TestCase):
    def test_real_offline_bundle_replay_and_query_independence(self):
        self.assertIsNotNone(importlib.util.find_spec("tabicl"),
                             "The requested real-checkpoint test requires the pinned TabICL package")
        plan = load_plan()
        foundation = plan["foundation_model"]
        checkpoint = ROOT / foundation["local_checkpoint"]
        self.assertTrue(checkpoint.is_file(),
                        "The requested real-checkpoint test requires the pinned checkpoint")
        self.assertEqual(checkpoint.stat().st_size, foundation["checkpoint_size_bytes"],
                         "The requested real-checkpoint test requires the pinned checkpoint size")
        self.assertEqual(digest(checkpoint), foundation["checkpoint_sha256"],
                         "The requested real-checkpoint test requires the pinned checkpoint SHA-256")
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ, **plan["common_training"]["thread_environment"],
                               HF_HUB_OFFLINE="1", HF_HOME=str(Path(directory) / "empty-hub-cache"),
                               PYTHONPATH=str(ROOT))
            code = (f"import runpy; runpy.run_path({str(Path(__file__).resolve())!r})"
                    f"['_exercise_real_checkpoint_bundle']({directory!r})")
            result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment,
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class CheckpointGateTests(unittest.TestCase):
    def test_wrong_checkpoint_is_rejected_before_launching_replay(self):
        expected = b"good"
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "wrong.ckpt"
            plan = {"foundation_model": {
                "local_checkpoint": str(checkpoint),
                "checkpoint_size_bytes": len(expected),
                "checkpoint_sha256": hashlib.sha256(expected).hexdigest(),
            }}
            case = RealCheckpointTests("test_real_offline_bundle_replay_and_query_independence")
            for content, message in ((b"bad", "checkpoint size"), (b"evil", "checkpoint SHA-256")):
                checkpoint.write_bytes(content)
                with (self.subTest(content=content),
                      mock.patch.dict(globals(), {"load_plan": lambda: plan}),
                      mock.patch.object(importlib.util, "find_spec", return_value=object()),
                      mock.patch.object(subprocess, "run") as launch):
                    with self.assertRaisesRegex(AssertionError, message):
                        case.test_real_offline_bundle_replay_and_query_independence()
                    launch.assert_not_called()

    def test_requested_replay_fails_instead_of_skipping_missing_prerequisites(self):
        code = """
import importlib.util, json, os, runpy, sys, unittest
from unittest import mock
requested, dependency = json.loads(sys.argv[2])
if requested is None:
    os.environ.pop("TABICL_REAL_CHECKPOINT_TESTS", None)
else:
    os.environ["TABICL_REAL_CHECKPOINT_TESTS"] = requested
original_find_spec = importlib.util.find_spec
def find_spec(name, *args, **kwargs):
    if name == "tabicl":
        return object() if dependency else None
    return original_find_spec(name, *args, **kwargs)
with mock.patch("importlib.util.find_spec", side_effect=find_spec):
    namespace = runpy.run_path(sys.argv[1])
    case = namespace["RealCheckpointTests"]("test_real_offline_bundle_replay_and_query_independence")
    result = unittest.TestResult()
    with mock.patch("pathlib.Path.is_file", return_value=False):
        case.run(result)
print(json.dumps({"ran": result.testsRun, "skipped": len(result.skipped),
                  "failures": [message for _, message in result.failures],
                  "errors": [message for _, message in result.errors]}))
"""
        for requested, dependency, message in (
                (None, False, None),
                ("0", True, None),
                ("1", False, "requires the pinned TabICL package"),
                ("1", True, "requires the pinned checkpoint")):
            with self.subTest(requested=requested, dependency=dependency):
                process = subprocess.run(
                    [sys.executable, "-c", code, str(Path(__file__).resolve()),
                     json.dumps([requested, dependency])],
                    cwd=ROOT, capture_output=True, text=True, check=True, timeout=30)
                result = json.loads(process.stdout)
                self.assertEqual(result["ran"], 1)
                self.assertEqual(result["errors"], [])
                self.assertEqual(result["skipped"], 0 if requested == "1" else 1)
                if requested == "1":
                    self.assertEqual(len(result["failures"]), 1)
                    self.assertIn(message, result["failures"][0])
                else:
                    self.assertEqual(result["failures"], [])


if __name__ == "__main__":
    unittest.main()
