"""Small isolated runtime regressions; no project data, production models or fits."""
import copy
import hashlib
import importlib.util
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

from baseline import FEATURES, feature_dict
from final_model_review import load_reviewed_models, predict_models, runtime_versions


_SOURCE = '''import time
from pathlib import Path
import numpy as np

FEATURES = {features!r}

class RawProbability:
    def __init__(self, classes=(0, 1), probability=0.25, error=None, marker=None, delay=0):
        self.classes_ = np.asarray(classes)
        self.probability = probability
        self.error = error
        self.marker = marker
        self.delay = delay

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.marker:
            Path(self.marker).write_text("unpickled", encoding="utf-8")

    def predict_proba(self, rows):
        if any(set(row) != set(FEATURES) for row in rows):
            raise ValueError("Estimator received labels, identities or non-raw inputs")
        if self.error:
            raise RuntimeError(self.error)
        if self.delay:
            time.sleep(self.delay)
        return np.asarray([[1 - self.probability, self.probability] for row in rows])

class ReviewedBaselineProbability(RawProbability):
    def predict_proba(self, rows):
        import baseline
        probability = baseline.runtime_fixture_probability()
        return np.asarray([[1 - probability, probability] for row in rows])
'''.format(features=FEATURES)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def raw_row():
    return {"target": "bowl", **{name: 0.1 for name in FEATURES[1:]}}


@unittest.skipUnless(hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "Reviewed runtime requires POSIX no-follow file descriptors")
class ReviewedRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source_root = self.root / "sources"
        self.source_root.mkdir()
        self.source = self.source_root / "runtime_fixture.py"
        self.source.write_text(_SOURCE, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("runtime_fixture", self.source)
        self.module = importlib.util.module_from_spec(spec)
        previous = sys.modules.get("runtime_fixture")
        sys.modules["runtime_fixture"] = self.module
        spec.loader.exec_module(self.module)

        def restore_module():
            if previous is None:
                sys.modules.pop("runtime_fixture", None)
            else:
                sys.modules["runtime_fixture"] = previous

        self.addCleanup(restore_module)
        self.environment = runtime_versions()
        self.registry = {"schema_version": 2, "purpose": "development",
                         "reviewed_by": "Isolated runtime test custodian", "models": []}
        self.review_path = self.root / "review.json"
        self.marker = self.root / "unpickled.txt"

    def add_model(self, name="candidate", model=None):
        if model is None:
            model = self.module.RawProbability(marker=str(self.marker))
        artifact = self.root / f"{name}.joblib"
        joblib.dump(model, artifact)
        entry = {"model_id": name, "output_kind": "probability",
                 "artifact_path": artifact.name, "artifact_sha256": digest(artifact.read_bytes()),
                 "source_files": {"sources/runtime_fixture.py": digest(self.source.read_bytes())},
                 "environment": dict(self.environment), "artifact_format": "joblib",
                 "python_executable": sys.executable, "import_paths": ["sources"],
                 "worker_timeout_seconds": 20}
        self.registry["models"].append(entry)
        return entry

    def load(self):
        content = json.dumps(self.registry, sort_keys=True).encode("utf-8")
        self.review_path.write_bytes(content)
        result = load_reviewed_models(self.review_path, expected_sha256=digest(content),
                                      model_root=self.root, purpose="development")
        for entry in result["models"]:
            self.addCleanup(entry["model"].close)
        return result

    def test_positive_serialized_sklearn_raw_dictionary_pipeline_without_fit(self):
        # These are explicit fitted sklearn parameters, not a synthetic fallback in
        # production code. No fit, dataset access, or stochastic optimization occurs.
        vectorizer = DictVectorizer(sparse=False, sort=True)
        names = sorted(["target=bowl", *FEATURES[1:]])
        vectorizer.feature_names_ = names
        vectorizer.vocabulary_ = {name: index for index, name in enumerate(names)}
        logistic = LogisticRegression()
        logistic.classes_ = np.asarray([0, 1])
        logistic.coef_ = np.zeros((1, len(names)))
        logistic.intercept_ = np.zeros(1)
        logistic.n_features_in_ = len(names)
        logistic.n_iter_ = np.asarray([1])
        self.add_model(model=Pipeline([("raw", vectorizer), ("logistic", logistic)]))
        result = self.load()
        rows = [{**raw_row(), "trial_id": "query-only", "row_index": "7",
                 "group_id": "group", "split": "train"}]
        self.assertEqual(predict_models(result, rows), {"candidate": [0.5]})

    def test_reviewed_custom_source_receives_only_raw_features_and_reversed_classes(self):
        self.add_model(model=self.module.RawProbability(classes=(1, 0), marker=str(self.marker)))
        result = self.load()
        self.assertFalse(self.marker.exists())  # Preflight must not unpickle.
        self.assertEqual(predict_models(result, [{**raw_row(), "trial_id": "not-for-worker"}]),
                         {"candidate": [0.75]})
        self.assertEqual(self.marker.read_text(encoding="utf-8"), "unpickled")

    def test_missing_interpreter_rejects_before_any_child_or_unpickle(self):
        entry = self.add_model()
        entry["python_executable"] = str(self.root / "missing-python")
        with patch("final_model_review.subprocess.Popen") as child:
            with self.assertRaisesRegex(ValueError, "existing absolute interpreter"):
                self.load()
            child.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_all_artifact_and_source_hashes_precede_any_worker(self):
        self.add_model("first")
        second = self.add_model("second")
        for field in ("artifact_sha256", "source_files"):
            original = copy.deepcopy(second[field])
            second[field] = "0" * 64 if field == "artifact_sha256" else {"sources/runtime_fixture.py": "0" * 64}
            with self.subTest(field=field), patch("final_model_review.subprocess.Popen") as child:
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    self.load()
                child.assert_not_called()
            second[field] = original
        self.assertFalse(self.marker.exists())

    def test_all_runtime_pins_pass_before_any_unpickle(self):
        self.add_model("first")
        second = self.add_model("second")
        second["environment"]["numpy"] = "0.0.0"
        with self.assertRaisesRegex(ValueError, "mismatch for numpy"):
            self.load()
        self.assertFalse(self.marker.exists())

    def test_incomplete_environment_is_not_accepted(self):
        entry = self.add_model()
        del entry["environment"]["scipy"]
        with self.assertRaisesRegex(ValueError, "complete inference runtime"):
            self.load()
        self.assertFalse(self.marker.exists())

    def test_labels_fail_before_parent_dispatch_and_worker_unpickle(self):
        self.add_model()
        result = self.load()
        for field in ("success", "label", "p_success"):
            with self.subTest(field=field), patch.object(result["models"][0]["model"], "run") as run:
                with self.assertRaisesRegex(ValueError, "unapproved fields"):
                    predict_models(result, [{**raw_row(), field: 1}])
                run.assert_not_called()
        worker = result["models"][0]["model"]
        for field in ("success", "label", "trial_id", "row_index", "group_id", "split"):
            with self.subTest(worker_field=field), self.assertRaisesRegex(ValueError, "rejects labels, IDs"):
                worker.run("predict", [{**raw_row(), field: 1}])
        self.assertFalse(self.marker.exists())

    def test_child_prediction_failure_aborts_batch_without_running_later_model(self):
        self.add_model("first", self.module.RawProbability(error="deliberate-child-failure"))
        later_marker = self.root / "later-unpickled.txt"
        self.add_model("later", self.module.RawProbability(marker=str(later_marker)))
        result = self.load()
        with self.assertRaisesRegex(ValueError, "(?s)first.*deliberate-child-failure"):
            predict_models(result, [raw_row()])
        self.assertFalse(later_marker.exists())

    def test_nonfinite_probability_is_rejected_in_child(self):
        self.add_model(model=self.module.RawProbability(probability=float("nan")))
        result = self.load()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            predict_models(result, [raw_row()])

    def test_wrong_binary_classes_are_rejected_in_child(self):
        for classes in ((0, 2), (0, 0), (False, True), ("0", "1")):
            self.registry["models"] = []
            self.add_model(model=self.module.RawProbability(classes=classes))
            result = self.load()
            with self.subTest(classes=classes), self.assertRaisesRegex(ValueError, "classes_"):
                predict_models(result, [raw_row()])

    def test_path_replacement_does_not_reopen_unchecked_artifact(self):
        entry = self.add_model()
        result = self.load()
        replacement = self.root / "replacement.joblib"
        replacement.write_bytes(b"not the checked pickle")
        replacement.replace(self.root / entry["artifact_path"])
        self.assertEqual(predict_models(result, [raw_row()]), {"candidate": [0.25]})

    def test_changed_later_retained_file_blocks_first_unpickle_on_prediction(self):
        self.add_model("first")
        second = self.add_model("second")
        result = self.load()
        (self.root / second["artifact_path"]).write_bytes(b"changed in place")
        with self.assertRaisesRegex(ValueError, "retained file SHA256 mismatch"):
            predict_models(result, [raw_row()])
        self.assertFalse(self.marker.exists())

    def test_snapshot_baseline_wins_and_unused_producer_source_is_not_imported(self):
        helper = self.source_root / "baseline.py"
        helper.write_text("def runtime_fixture_probability():\n    return 0.625\n", encoding="utf-8")
        producer = self.source_root / "producer.py"
        producer.write_text("raise RuntimeError('Producer must never run during inference')\n", encoding="utf-8")
        entry = self.add_model(model=self.module.ReviewedBaselineProbability())
        entry["source_files"].update({
            "sources/baseline.py": digest(helper.read_bytes()),
            "sources/producer.py": digest(producer.read_bytes()),
        })
        result = self.load()
        # The parent already imported integration baseline; the isolated worker
        # must instead resolve its separately reviewed historical baseline bytes.
        self.assertEqual(predict_models(result, [raw_row()]), {"candidate": [0.625]})

    def test_child_rehashes_retained_source_before_unpickle(self):
        self.add_model()
        result = self.load()
        self.source.write_bytes(b"unreviewed in-place source replacement\n")
        with self.assertRaisesRegex(ValueError, "Worker file SHA256 mismatch"):
            result["models"][0]["model"].run("predict", [raw_row()])
        self.assertFalse(self.marker.exists())

    def test_v2_artifact_source_and_import_symlinks_remain_rejected(self):
        entry = self.add_model()
        artifact_link = self.root / "linked.joblib"
        artifact_link.symlink_to(self.root / entry["artifact_path"])
        original = copy.deepcopy(entry)
        variants = [{"artifact_path": artifact_link.name}]
        source_link = self.source_root / "linked.py"
        source_link.symlink_to(self.source)
        variants.append({"source_files": {"sources/linked.py": digest(self.source.read_bytes())}})
        import_link = self.root / "linked-sources"
        import_link.symlink_to(self.source_root, target_is_directory=True)
        variants.append({"import_paths": ["linked-sources"]})
        for changed in variants:
            entry.clear()
            entry.update(original)
            entry.update(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.load()
        self.assertFalse(self.marker.exists())

    def test_runtime_bounds_and_source_import_correspondence(self):
        entry = self.add_model()
        original = copy.deepcopy(entry)
        variants = [{"worker_timeout_seconds": value} for value in (0, 601, True, 1.5)]
        variants += [{"import_paths": ["."]}, {"import_paths": ["../sources"]},
                     {"import_paths": ["sources", "sources"]},
                     {"query_batch_size": 128}, {"artifact_format": "unknown"}]
        for changed in variants:
            entry.clear()
            entry.update(original)
            entry.update(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.load()
        self.assertFalse(self.marker.exists())

    def test_child_timeout_is_failure_not_partial_predictions(self):
        entry = self.add_model(model=self.module.RawProbability(delay=30))
        entry["worker_timeout_seconds"] = 2
        result = self.load()
        with self.assertRaisesRegex(ValueError, "timed out"):
            predict_models(result, [raw_row()])


if __name__ == "__main__":
    unittest.main()
