"""Isolated review/inference regressions; never read project artifacts or datasets."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline import FEATURES, feature_dict
from final_model_review import load_reviewed_models, predict_models, runtime_versions


def digest(content):
    return hashlib.sha256(content).hexdigest()


def feature_row(index=0):
    return {"row_index": str(index), "trial_id": f"trial-{index}",
            "group_id": "condition-1", "split": "train", "target": "bowl",
            **{name: 0.1 for name in FEATURES[1:]}}


class ProbabilityFixture:
    def __init__(self, output=None, classes=(0, 1), mutate=False, error=None):
        self.classes_ = np.asarray(classes)
        self.output = np.asarray([[0.8, 0.2], [0.1, 0.9]] if output is None else output)
        self.mutate = mutate
        self.error = error
        self.calls = 0
        self.received = None

    def predict_proba(self, rows):
        self.calls += 1
        self.received = copy.deepcopy(rows)
        if self.error:
            raise RuntimeError(self.error)
        if self.mutate:
            rows[0]["mass_kg"] = 999
        return self.output


class DeterministicFixture:
    def __init__(self, output=(0, 1), classes=None):
        self.output = np.asarray(output)
        if classes is not None:
            self.classes_ = np.asarray(classes)

    def predict(self, rows):
        return self.output


def reviewed(*models):
    return {"models": [{"model_id": name, "output_kind": kind, "model": model}
                       for name, kind, model in models]}


@unittest.skipUnless(hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "Trusted loading requires POSIX directory-descriptor support")
class ReviewedLoaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "producer.py"
        self.source.write_bytes(b"# Custodian-reviewed isolated toy producer.\n")
        self.artifact = self.root / "toy.joblib"
        # Identical observations and balanced labels produce a valid zero-coefficient LR.
        model = Pipeline([("vectorizer", DictVectorizer(sparse=False)),
                          ("scaler", StandardScaler()),
                          ("logistic", LogisticRegression(random_state=1, max_iter=100))])
        model.fit([feature_dict(feature_row()) for _ in range(4)], [0, 1, 0, 1])
        joblib.dump(model, self.artifact)
        self.registry = {
            "schema_version": 1, "purpose": "development", "reviewed_by": "Test custodian",
            "models": [{"model_id": "logistic", "artifact_path": "toy.joblib",
                        "artifact_sha256": digest(self.artifact.read_bytes()),
                        "output_kind": "probability",
                        "source_files": {"producer.py": digest(self.source.read_bytes())},
                        "environment": runtime_versions()}],
        }
        self.review_path = self.root / "review.json"
        self.write_registry(self.registry)

    def write_registry(self, registry):
        content = json.dumps(registry, sort_keys=True).encode("utf-8")
        self.review_path.write_bytes(content)
        self.expected = digest(content)

    def load(self, **changes):
        arguments = {"expected_sha256": self.expected, "model_root": self.root,
                     "purpose": "development"}
        arguments.update(changes)
        return load_reviewed_models(self.review_path, **arguments)

    def assert_preflight_rejected(self, registry):
        self.write_registry(registry)
        with patch("final_model_review.joblib.load") as deserialize:
            with self.assertRaises(ValueError):
                self.load()
            deserialize.assert_not_called()

    def test_exact_runtime_versions_include_python_and_all_required_libraries(self):
        versions = runtime_versions()
        self.assertEqual(versions["python"], f"{sys.version_info.major}.{sys.version_info.minor}")
        for name in ("numpy", "scipy", "scikit-learn", "joblib"):
            self.assertIsInstance(versions[name], str)
            self.assertTrue(versions[name])

    def test_trusted_zero_coefficient_model_loads_and_predicts_without_fallback(self):
        result = self.load()
        self.assertEqual(result["registry"], self.registry)
        self.assertEqual(result["review_sha256"], self.expected)
        self.assertEqual(result["models"][0]["artifact_sha256"], self.registry["models"][0]["artifact_sha256"])
        self.assertTrue((result["models"][0]["model"].named_steps["logistic"].coef_ == 0).all())
        self.assertEqual(predict_models(result, [feature_row(0), feature_row(1)]),
                         {"logistic": [0.5, 0.5]})

    def test_external_registry_hash_is_required_and_identifies_exact_bytes(self):
        for expected in (None, "", "A" * 64, "0" * 63, "0" * 64):
            with self.subTest(expected=expected), patch("final_model_review.joblib.load") as deserialize:
                with self.assertRaises(ValueError):
                    self.load(expected_sha256=expected)
                deserialize.assert_not_called()
        old_expected = self.expected
        changed = copy.deepcopy(self.registry)
        changed["models"][0]["model_id"] = "unknown-submission"
        self.write_registry(changed)
        with patch("final_model_review.joblib.load") as deserialize:
            with self.assertRaisesRegex(ValueError, "registry SHA256 mismatch"):
                self.load(expected_sha256=old_expected)
            deserialize.assert_not_called()

    def test_purpose_mismatch_and_invalid_requested_purpose_block_loading(self):
        for purpose in ("independent_final", "validation", None):
            with self.subTest(purpose=purpose), patch("final_model_review.joblib.load") as deserialize:
                with self.assertRaises(ValueError):
                    self.load(purpose=purpose)
                deserialize.assert_not_called()

    def test_tampered_source_and_artifact_are_rejected_before_deserialization(self):
        for path in (self.source, self.artifact):
            original = path.read_bytes()
            with self.subTest(path=path.name), patch("final_model_review.joblib.load") as deserialize:
                path.write_bytes(original + b"tampered")
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    self.load()
                deserialize.assert_not_called()
                path.write_bytes(original)

    def test_every_model_is_preflight_checked_before_loading_the_first(self):
        changed = copy.deepcopy(self.registry)
        second = copy.deepcopy(changed["models"][0])
        second["model_id"] = "second"
        second["artifact_sha256"] = "0" * 64
        changed["models"].append(second)
        self.assert_preflight_rejected(changed)

    def test_missing_mismatched_and_malformed_environment_pins_are_rejected(self):
        original = self.registry["models"][0]["environment"]
        variants = [{}, {key: value for key, value in original.items() if key != "scipy"},
                    {**original, "numpy": "0.0.0"}, {**original, "python": "3.12.0"},
                    {**original, "joblib": 123}, {**original, "joblib": "not-a-version"},
                    {**original, "joblib": original["joblib"] + " "},
                    {**original, "uninstalled-final-review-test-package": "1.0.0"},
                    {**original, "scikit_learn": original["scikit-learn"]}]
        for environment in variants:
            with self.subTest(environment=environment):
                changed = copy.deepcopy(self.registry)
                changed["models"][0]["environment"] = environment
                self.assert_preflight_rejected(changed)

    def test_additional_environment_distributions_are_checked_exactly(self):
        changed = copy.deepcopy(self.registry)
        changed["models"][0]["environment"]["extra-library"] = "1.2.3"
        self.write_registry(changed)
        with patch("final_model_review.metadata.version", return_value="1.2.3"):
            with patch("final_model_review.runtime_versions",
                       return_value=self.registry["models"][0]["environment"]):
                self.load()
        with patch("final_model_review.runtime_versions", return_value=self.registry["models"][0]["environment"]):
            with patch("final_model_review.metadata.version", return_value="1.2.4"):
                with patch("final_model_review.joblib.load") as deserialize:
                    with self.assertRaisesRegex(ValueError, "environment mismatch"):
                        self.load()
                    deserialize.assert_not_called()

    def test_malformed_registry_metadata_and_duplicate_model_ids_are_rejected(self):
        variants = []
        for key, value in (("schema_version", True), ("schema_version", 2),
                           ("reviewed_by", " "), ("models", []), ("models", {})):
            changed = copy.deepcopy(self.registry)
            changed[key] = value
            variants.append(changed)
        for key, value in (("model_id", ""), ("artifact_sha256", "A" * 64),
                           ("output_kind", "regression"), ("source_files", {}),
                           ("source_files", {"producer.py": "bad"})):
            changed = copy.deepcopy(self.registry)
            changed["models"][0][key] = value
            variants.append(changed)
        duplicate = copy.deepcopy(self.registry)
        duplicate["models"].append(copy.deepcopy(duplicate["models"][0]))
        variants.append(duplicate)
        for changed in variants:
            with self.subTest(registry=changed):
                self.assert_preflight_rejected(changed)

    def test_duplicate_json_keys_and_nonfinite_json_constants_are_rejected(self):
        for content in (b'{"schema_version":1,"schema_version":1}',
                        b'{"schema_version":NaN}', b'[]', b'\xff'):
            with self.subTest(content=content), patch("final_model_review.joblib.load") as deserialize:
                self.review_path.write_bytes(content)
                self.expected = digest(content)
                with self.assertRaises(ValueError):
                    self.load()
                deserialize.assert_not_called()

    def test_portable_paths_reject_absolute_traversal_windows_and_wrong_formats(self):
        unsafe = ("../toy.joblib", "/tmp/toy.joblib", "sub/../toy.joblib", "./toy.joblib",
                  "sub//toy.joblib", "C:/toy.joblib", "sub\\toy.joblib", "NUL.joblib",
                  "toy.pkl", "toy.joblib/", "toy\x00.joblib")
        for artifact_path in unsafe:
            with self.subTest(path=artifact_path):
                changed = copy.deepcopy(self.registry)
                changed["models"][0]["artifact_path"] = artifact_path
                self.assert_preflight_rejected(changed)
        for source in ("../producer.py", "/producer.py", "producer.txt", "a\\producer.py"):
            with self.subTest(source=source):
                changed = copy.deepcopy(self.registry)
                changed["models"][0]["source_files"] = {source: digest(self.source.read_bytes())}
                self.assert_preflight_rejected(changed)

    def test_registry_artifact_source_and_directory_symlinks_are_rejected(self):
        for target, key in ((self.artifact, "artifact_path"), (self.source, "source_files")):
            link = self.root / ("linked" + target.suffix)
            link.symlink_to(target)
            changed = copy.deepcopy(self.registry)
            if key == "source_files":
                changed["models"][0][key] = {link.name: digest(target.read_bytes())}
            else:
                changed["models"][0][key] = link.name
            with self.subTest(target=target.name):
                self.assert_preflight_rejected(changed)
        directory_link = self.root / "linked-directory"
        directory_link.symlink_to(self.root, target_is_directory=True)
        changed = copy.deepcopy(self.registry)
        changed["models"][0]["artifact_path"] = "linked-directory/toy.joblib"
        self.assert_preflight_rejected(changed)
        self.write_registry(self.registry)
        with self.assertRaises(ValueError):
            self.load(model_root=directory_link)
        review_link = self.root / "linked-review.json"
        review_link.symlink_to(self.review_path)
        with self.assertRaises(ValueError):
            load_reviewed_models(review_link, expected_sha256=self.expected,
                                 model_root=self.root, purpose="development")

    def test_directories_cannot_be_used_as_artifacts(self):
        (self.root / "directory.joblib").mkdir()
        changed = copy.deepcopy(self.registry)
        changed["models"][0]["artifact_path"] = "directory.joblib"
        self.assert_preflight_rejected(changed)

    def test_deserialization_uses_pinned_bytes_even_if_path_is_replaced(self):
        original_load = joblib.load

        def replace_then_load(stream):
            self.assertIsInstance(stream, io.BytesIO)
            self.artifact.write_bytes(b"unreviewed replacement, not a pickle")
            return original_load(stream)

        with patch("final_model_review.joblib.load", side_effect=replace_then_load):
            result = self.load()
        self.assertEqual(predict_models(result, [feature_row()]), {"logistic": [0.5]})

    def test_reviewed_but_unloadable_artifact_fails_without_fallback(self):
        self.artifact.write_bytes(b"not a joblib artifact")
        changed = copy.deepcopy(self.registry)
        changed["models"][0]["artifact_sha256"] = digest(self.artifact.read_bytes())
        self.write_registry(changed)
        with self.assertRaisesRegex(ValueError, "could not be loaded"):
            self.load()


class ReviewedPredictionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [feature_row(0), feature_row(1)]

    def test_all_models_use_class_one_in_input_order_and_only_projected_features(self):
        first = ProbabilityFixture()
        reversed_classes = ProbabilityFixture(classes=(1, 0))
        deterministic = DeterministicFixture()
        result = predict_models(reviewed(("first", "probability", first),
                                         ("reversed", "probability", reversed_classes),
                                         ("deterministic", "deterministic", deterministic)), self.rows)
        self.assertEqual(result, {"first": [0.2, 0.9], "reversed": [0.8, 0.1],
                                  "deterministic": [0.0, 1.0]})
        self.assertEqual(first.received, [feature_dict(row) for row in self.rows])
        self.assertEqual(set(first.received[0]), set(FEATURES))
        self.assertTrue(all(isinstance(value, float) for values in result.values() for value in values))

    def test_labels_diagnostics_and_unknown_input_fields_fail_before_prediction(self):
        for field in ("success", "label", "p_success", "observed_hold_time", "error_type", "unknown"):
            model = ProbabilityFixture()
            rows = copy.deepcopy(self.rows)
            rows[0][field] = 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unapproved fields"):
                predict_models(reviewed(("candidate", "probability", model)), rows)
            self.assertEqual(model.calls, 0)

    def test_missing_nonfinite_and_unknown_observable_features_are_rejected(self):
        variants = []
        missing = copy.deepcopy(self.rows)
        del missing[0]["scale"]
        variants.append(missing)
        for name, value in (("scale", float("nan")), ("mass_kg", float("inf")),
                            ("scale", "not-a-number"), ("target", "unapproved-object")):
            changed = copy.deepcopy(self.rows)
            changed[0][name] = value
            variants.append(changed)
        for rows in variants:
            model = ProbabilityFixture()
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                predict_models(reviewed(("candidate", "probability", model)), rows)
            self.assertEqual(model.calls, 0)

    def test_empty_batch_and_no_models_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_models(reviewed(("candidate", "probability", ProbabilityFixture())), [])
        with self.assertRaises(ValueError):
            predict_models({"models": []}, self.rows)

    def test_invalid_binary_class_metadata_is_rejected(self):
        for classes in ((0, 0), (0, 2), (0, 1, 2), ("0", "1"), (False, True),
                        (0, float("nan")), [[0, 1]], None):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                predict_models(reviewed(("candidate", "probability", ProbabilityFixture(classes=classes))), self.rows)
        with self.assertRaises(ValueError):
            predict_models(reviewed(("candidate", "deterministic", DeterministicFixture(classes=(1, 2)))), self.rows)

    def test_invalid_probability_shapes_ranges_and_distributions_are_rejected(self):
        invalid = ([0.2, 0.9], [[0.8, 0.2]], [[0.8], [0.2]],
                   [[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]],
                   [[float("nan"), 0.2], [0.1, 0.9]],
                   [[0.8, 0.2], [0.1, float("inf")]],
                   [[-0.1, 1.1], [0.1, 0.9]], [[0.8, 0.8], [0.1, 0.9]],
                   [["0.8", "0.2"], ["0.1", "0.9"]])
        for output in invalid:
            with self.subTest(output=output), self.assertRaises(ValueError):
                predict_models(reviewed(("candidate", "probability", ProbabilityFixture(output))), self.rows)

    def test_float32_probabilities_are_accepted_without_clipping_or_normalizing(self):
        values = np.asarray([[0.7, 0.3], [0.1, 0.9]], dtype=np.float32)
        result = predict_models(reviewed(("candidate", "probability", ProbabilityFixture(values))), self.rows)
        self.assertEqual(result["candidate"], [float(value) for value in values[:, 1]])

    def test_deterministic_output_must_be_binary_finite_and_one_dimensional(self):
        for output in ((0.2, 0.8), (0, 2), (0, float("nan")), (0, float("inf")),
                       ("0", "1"), [[0], [1]], [0]):
            with self.subTest(output=output), self.assertRaises(ValueError):
                predict_models(reviewed(("candidate", "deterministic", DeterministicFixture(output))), self.rows)

    def test_model_failure_aborts_all_model_inference_without_drop_or_fallback(self):
        first = ProbabilityFixture()
        broken = ProbabilityFixture(error="deliberate estimator failure")
        third = ProbabilityFixture()
        models = reviewed(("first", "probability", first), ("broken", "probability", broken),
                          ("third", "probability", third))
        with self.assertRaisesRegex(ValueError, "broken.*deliberate estimator failure"):
            predict_models(models, self.rows)
        self.assertEqual((first.calls, broken.calls, third.calls), (1, 1, 0))

    def test_estimators_cannot_mutate_each_others_inputs_or_the_callers_rows(self):
        first, second = ProbabilityFixture(mutate=True), ProbabilityFixture()
        original = copy.deepcopy(self.rows)
        predict_models(reviewed(("first", "probability", first),
                                ("second", "probability", second)), self.rows)
        self.assertEqual(self.rows, original)
        self.assertEqual(first.received, second.received)
        self.assertEqual(second.received[0]["mass_kg"], 0.1)

    def test_duplicate_ids_and_missing_methods_are_rejected_before_prediction(self):
        first = ProbabilityFixture()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            predict_models(reviewed(("same", "probability", first),
                                    ("same", "probability", ProbabilityFixture())), self.rows)
        self.assertEqual(first.calls, 0)
        with self.assertRaisesRegex(ValueError, "predict_proba"):
            predict_models(reviewed(("wrong-interface", "probability", DeterministicFixture())), self.rows)
        with self.assertRaisesRegex(ValueError, "predict"):
            predict_models(reviewed(("wrong-interface", "deterministic", ProbabilityFixture())), self.rows)


if __name__ == "__main__":
    unittest.main()
