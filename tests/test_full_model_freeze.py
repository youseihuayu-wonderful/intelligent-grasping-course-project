"""Freeze-boundary regressions with tiny deterministic inputs; no production fits."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from baseline import DATASET_SHA256, FEATURES
from final_evaluation import ROOT, digest, payload, public_policy, validate_review_roster
from final_model_review import _WorkerModel
from final_model_worker import _predict, _sources
from full_model_freeze import materialize_submission


def row(value=0.1):
    return {"target": "bowl", **{name: value for name in FEATURES[1:]}}


def explicit_pipeline(intercept):
    encoder = DictVectorizer(sparse=False, sort=True)
    encoder.feature_names_ = sorted(["target=bowl", *FEATURES[1:]])
    encoder.vocabulary_ = {name: index for index, name in enumerate(encoder.feature_names_)}
    model = LogisticRegression()
    model.classes_ = np.asarray([0, 1])
    model.coef_ = np.zeros((1, len(encoder.feature_names_)))
    model.intercept_ = np.asarray([intercept])
    model.n_features_in_ = len(encoder.feature_names_)
    model.n_iter_ = np.asarray([1])
    return Pipeline([("encoder", encoder), ("model", model)])


class FullModelFreezeTests(unittest.TestCase):
    def registry(self):
        _, commitment = public_policy()
        entries = [{"model_id": "main", "artifact_sha256": "a" * 64},
                   {"model_id": "interaction", "artifact_sha256": "b" * 64}]
        amendment = {
            "policy_sha256": commitment["policy_sha256"],
            "dataset_v1_sha256": DATASET_SHA256,
            "cv_sha256": digest((ROOT / "data/v1/cv_manifest.json").read_bytes()),
            "model_ids": [entry["model_id"] for entry in entries],
            "artifact_sha256": {entry["model_id"]: entry["artifact_sha256"] for entry in entries},
            "features": list(FEATURES), "fit_partition": "train",
            "decision_threshold": 0.5, "threshold_tie_class": 1,
        }
        return {"schema_version": 2, "models": entries, "roster_amendment": amendment,
                "roster_amendment_sha256": digest(payload(amendment))}

    def test_dropping_a_registered_route_cannot_be_hidden_by_new_registry_bytes(self):
        registry = self.registry()
        registry["models"].pop()
        with self.assertRaisesRegex(ValueError, "model set differs"):
            validate_review_roster(registry)

    def test_replacing_artifact_cannot_keep_old_roster_approval(self):
        registry = self.registry()
        registry["models"][1]["artifact_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "model set differs"):
            validate_review_roster(registry)

    def test_changed_data_cv_policy_threshold_or_tie_are_not_amendment_equivalent(self):
        changes = {"dataset_v1_sha256": "c" * 64, "cv_sha256": "c" * 64,
                   "policy_sha256": "c" * 64, "decision_threshold": 0.6,
                   "threshold_tie_class": 0, "fit_partition": "validation"}
        for key, value in changes.items():
            registry = self.registry()
            registry["roster_amendment"][key] = value
            registry["roster_amendment_sha256"] = digest(payload(registry["roster_amendment"]))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                validate_review_roster(registry)

    def test_missing_roster_is_not_accepted_for_schema_two(self):
        registry = self.registry()
        del registry["roster_amendment"]
        with self.assertRaisesRegex(ValueError, "roster amendment"):
            validate_review_roster(registry)

    def test_manifest_rebinding_uses_physical_roots_across_directory_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            real = workspace / "nested/real_repository"
            real.mkdir(parents=True)
            alias = workspace / "repository_alias"
            alias.symlink_to(real, target_is_directory=True)
            cache = workspace / "model_cache"
            cache.mkdir()
            artifact = cache / "model.joblib"
            artifact.write_bytes(b"not loaded by this path regression")
            location = {"model_artifact": {"base": "model_cache", "path": "model.joblib",
                                           "sha256": digest(artifact.read_bytes())}}
            with patch("full_model_freeze.ROOT", alias):
                manifest_path = materialize_submission("sample", location, model_root=cache,
                                                       directory=alias / "submissions/new")
            entry = json.loads(manifest_path.read_text())["files"]["model_artifact"]
            self.assertEqual((manifest_path.parent / entry["path"]).resolve(), artifact.resolve())
            self.assertEqual((manifest_path.parent / entry["path"]).read_bytes(), artifact.read_bytes())

    def test_tabicl_query_cap_preserves_order_and_final_partial_chunk(self):
        worker = _WorkerModel({"artifact_format": "tabicl_bundle", "model_id": "sample"}, [], ExitStack())
        self.addCleanup(worker.close)
        probabilities = np.linspace(0, 1, 259)
        queries = [row(float(value)) for value in probabilities]

        def bounded_predict(operation, batch):
            if len(batch) > 128:
                raise ValueError("A complete final batch must not share one child deadline")
            p = np.asarray([item["scale"] for item in batch])
            return np.column_stack((1 - p, p))

        with patch.object(worker, "run", side_effect=bounded_predict):
            actual = worker.predict_proba(queries)
        np.testing.assert_array_equal(actual[:, 1], probabilities)
        np.testing.assert_array_equal(actual[:, 0], 1 - probabilities)

    def test_failed_query_chunk_does_not_return_partial_predictions(self):
        worker = _WorkerModel({"artifact_format": "tabicl_bundle", "model_id": "sample"}, [], ExitStack())
        self.addCleanup(worker.close)
        calls = 0

        def failure(operation, batch):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("deliberate later-chunk failure")
            return np.tile([0.75, 0.25], (len(batch), 1))

        with patch.object(worker, "run", side_effect=failure):
            with self.assertRaisesRegex(ValueError, "later-chunk failure"):
                worker.predict_proba([row()] * 129)

    def test_in_place_artifact_change_after_hash_does_not_change_deserialized_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            original = workspace / "model.joblib"
            source = workspace / "approved_stub.py"
            source.write_text("# No project module is needed by this sklearn-only model.\n")
            joblib.dump(explicit_pipeline(0.0), original)
            entry = {"source_files": {"sources/approved_stub.py": digest(source.read_bytes())},
                     "import_paths": ["sources"], "artifact_path": "model.joblib",
                     "artifact_sha256": digest(original.read_bytes()),
                     "artifact_format": "joblib", "output_kind": "probability"}
            with original.open("rb") as artifact, source.open("rb") as code:
                files = [{"kind": "artifact", "path": "model.joblib", "fd": artifact.fileno(),
                          "sha256": entry["artifact_sha256"]},
                         {"kind": "source", "path": "sources/approved_stub.py", "fd": code.fileno(),
                          "sha256": entry["source_files"]["sources/approved_stub.py"]}]
                snapshot = workspace / "snapshot"
                snapshot.mkdir()
                _, approved, _ = _sources(entry, files, snapshot, materialize=True)
                joblib.dump(explicit_pipeline(float(np.log(3))), original)
                probabilities = _predict(entry, approved, [row()])
            np.testing.assert_array_equal(probabilities, [[0.5, 0.5]])


if __name__ == "__main__":
    unittest.main()
