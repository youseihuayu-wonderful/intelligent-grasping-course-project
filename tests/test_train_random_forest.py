"""Consumer-facing RF tests on tiny synthetic groups, never real training runs."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import warnings

import joblib
import numpy as np
from numpy.testing import assert_allclose
from sklearn.metrics import log_loss
from sklearn.model_selection import ParameterGrid

from baseline import FEATURES, validation_metrics
from evaluation_submission import create_submission, load_submission
import train_random_forest as rf


def examples():
    features, labels, rows = [], [], []
    for group, target in enumerate(("bowl", "bottle", "spoon")):
        for mass, label in ((0.1, 0), (0.2, 0), (0.8, 1), (0.9, 1)):
            values = {name: 0.1 for name in FEATURES}
            values.update(target=target, mass_kg=mass)
            index = len(rows)
            features.append(values)
            labels.append(label)
            rows.append({**values, "row_index": str(index), "trial_id": f"train-{index}",
                         "group_id": f"group-{group}", "split": "train", "success": str(label)})
    folds = []
    for group in range(3):
        held = list(range(group * 4, group * 4 + 4))
        folds.append(([i for i in range(12) if i not in held], held))
    return features, np.asarray(labels), folds, rows


class RandomForestTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan_path = rf.ROOT / "protocols/sparse_rf_exploration_v2.json"
        cls.plan, cls.base, cls.route = rf.load_plan(cls.plan_path)

    def small_route(self):
        route = copy.deepcopy(self.route)
        route["fixed_parameters"]["n_estimators"] = 4
        route["parameter_grid"] = {"max_depth": [2], "max_features": [1.0], "min_samples_leaf": [1]}
        return route


    def test_distinct_objectives_and_exact_ties_use_index_not_input_order(self):
        records = [
            {"candidate_index": 4, "mean_cv_log_loss": 0.4, "mean_cv_accuracy": 0.7},
            {"candidate_index": 2, "mean_cv_log_loss": 0.4, "mean_cv_accuracy": 0.8},
            {"candidate_index": 1, "mean_cv_log_loss": 0.5, "mean_cv_accuracy": 0.8}]
        self.assertEqual(rf.choose_candidate(records, "log_loss")["candidate_index"], 2)
        self.assertEqual(rf.choose_candidate(records, "accuracy")["candidate_index"], 1)
        with self.assertRaises(ValueError):
            rf.choose_candidate([], "accuracy")
        with self.assertRaises(ValueError):
            rf.choose_candidate([{"candidate_index": 0, "mean_cv_accuracy": float("nan")}], "accuracy")
        with self.assertRaises(ValueError):
            rf.choose_candidate(records, "validation_accuracy")

    def test_probability_mapping_and_invalid_values(self):
        model = Mock()
        model.classes_ = np.asarray([1, 0])
        model.predict_proba.return_value = np.asarray([[0.8, 0.2], [0.5, 0.5]])
        assert_allclose(rf.success_probabilities(model, [{}, {}]), [0.8, 0.5])
        for invalid in (float("nan"), -0.1, 1.1):
            model.predict_proba.return_value = np.asarray([[invalid, 0.2]])
            with self.assertRaises(ValueError):
                rf.success_probabilities(model, [{}])
        model.classes_ = np.asarray([0])
        with self.assertRaises(ValueError):
            rf.success_probabilities(model, [{}])

    def test_fold_accuracy_uses_probability_threshold_with_ties_positive(self):
        features, labels, folds, _ = examples()
        probabilities = np.asarray([0.5, 0.49, 0.5, 0.9])
        route = self.small_route()
        with patch.object(rf, "success_probabilities", return_value=probabilities):
            result = rf.fit_fold(features, labels, *folds[0], route, next(iter(ParameterGrid(route["parameter_grid"]))))
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["log_loss"], float(log_loss(labels[folds[0][1]], probabilities, labels=[0, 1])))

    def test_fold_local_vocabulary_never_learns_heldout_target(self):
        features, labels, folds, _ = examples()
        fit_ids, held_ids = folds[0]
        poisoned = copy.deepcopy(features)
        for index in held_ids:
            poisoned[index]["target"] = "heldout_only"
            poisoned[index]["mass_kg"] = 1e9
        route = self.small_route()
        model = rf.make_pipeline(route, next(iter(ParameterGrid(route["parameter_grid"]))))
        with patch.object(rf, "make_pipeline", return_value=model):
            result = rf.fit_fold(poisoned, labels, fit_ids, held_ids, route, {})
        names = model.named_steps["vectorizer"].get_feature_names_out().tolist()
        self.assertNotIn("target=heldout_only", names)
        self.assertEqual(result["features"]["raw_count"], 11)
        self.assertGreater(result["features"]["encoded_count"], 11)
        self.assertTrue(np.isfinite(rf.success_probabilities(model, [poisoned[i] for i in held_ids])).all())

    def test_search_aggregates_both_scores_with_no_validation_input(self):
        features, labels, folds, _ = examples()
        route = self.small_route()
        route["parameter_grid"]["max_depth"] = [2, 3]
        values = [(0.2, 0.6), (0.3, 0.7), (0.4, 0.8), (0.5, 0.9), (0.6, 0.8), (0.7, 1.0)]
        fold_results = [{"status": "completed", "log_loss": loss, "accuracy": accuracy} for loss, accuracy in values]
        journal = io.StringIO()
        with patch.object(rf, "fit_fold", side_effect=fold_results), contextlib.redirect_stdout(io.StringIO()):
            records = rf.search_candidates(features, labels, folds, route, journal)
        self.assertAlmostEqual(records[0]["mean_cv_log_loss"], 0.3)
        self.assertAlmostEqual(records[1]["mean_cv_accuracy"], 0.9)
        self.assertEqual(rf.choose_candidate(records, "log_loss")["candidate_index"], 0)
        self.assertEqual(rf.choose_candidate(records, "accuracy")["candidate_index"], 1)

    def test_search_preserves_partial_evidence_and_never_retries_failure(self):
        features, labels, folds, _ = examples()
        journal = io.StringIO()
        completed = {"status": "completed", "log_loss": 0.4, "accuracy": 0.8}
        with patch.object(rf, "fit_fold", side_effect=[completed, RuntimeError("broken fit")]) as fit:
            with self.assertRaisesRegex(RuntimeError, "broken fit"):
                rf.search_candidates(features, labels, folds, self.small_route(), journal)
        entries = [json.loads(line) for line in journal.getvalue().splitlines()]
        self.assertEqual(fit.call_count, 2)
        self.assertEqual([item["status"] for item in entries], ["completed", "failed"])
        self.assertEqual(entries[-1]["fold"], 1)
        self.assertEqual(entries[-1]["error_type"], "RuntimeError")

    def test_numerical_warning_is_failure(self):
        features, labels, folds, _ = examples()
        model = Mock()
        model.fit.side_effect = lambda *args: warnings.warn("unstable", RuntimeWarning)
        with patch.object(rf, "make_pipeline", return_value=model):
            with self.assertRaises(RuntimeWarning):
                rf.fit_fold(features, labels, *folds[0], self.small_route(), {})

    def test_distinct_refits_and_identical_winner_sharing(self):
        features, labels, _, _ = examples()
        for indices, expected in (((0, 0), 1), ((0, 1), 2)):
            with self.subTest(indices=indices):
                winners = {name: {"candidate_index": index, "parameters": {"max_depth": index + 1}}
                           for name, index in zip(rf.ROUTE_OBJECTIVES, indices, strict=True)}
                models = [Mock(), Mock()]
                with patch.object(rf, "make_pipeline", side_effect=models) as factory:
                    fitted = rf.refit_winners(winners, features, labels, self.small_route(), io.StringIO())
                self.assertEqual(factory.call_count, expected)
                self.assertEqual(len(fitted), expected)
                self.assertEqual(sum(model.fit.call_count for model in models), expected)
                for item in fitted.values():
                    item["model"].fit.assert_called_once_with(features, labels)
                if expected == 1:
                    self.assertEqual(fitted[0]["shared_by_model_ids"], list(rf.ROUTE_OBJECTIVES))

    def test_fold_evidence_global_mapping_group_containment_and_coverage(self):
        _, _, folds, rows = examples()
        for index, row in enumerate(rows):
            row["row_index"] = str(index * 2 + 100)
        evidence = rf.frozen_fold_evidence(rows, folds)
        self.assertEqual(evidence[0]["score_global_row_indices"], [100, 102, 104, 106])
        self.assertTrue(all(not set(item["fit_group_ids"]) & set(item["score_group_ids"]) for item in evidence))
        poisoned = copy.deepcopy(rows)
        poisoned[4]["group_id"] = poisoned[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "Condition group"):
            rf.frozen_fold_evidence(poisoned, folds)
        with self.assertRaises(ValueError):
            rf.frozen_fold_evidence(rows, [folds[0], folds[1], folds[1]])

    def test_saved_pipeline_reloads_in_fresh_consumer_process(self):
        features, labels, _, _ = examples()
        route = self.small_route()
        model = rf.make_pipeline(route, next(iter(ParameterGrid(route["parameter_grid"]))))
        model.fit(features, labels)
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "model.joblib"
            joblib.dump(model, artifact)
            script = ("import json,joblib,sys; m=joblib.load(sys.argv[1]); "
                      "x=json.loads(sys.argv[2]); c=list(m.classes_); "
                      "print(json.dumps(m.predict_proba(x)[:,c.index(1)].tolist()))")
            output = subprocess.check_output([sys.executable, "-c", script, str(artifact), json.dumps(features)], text=True)
        assert_allclose(json.loads(output), rf.success_probabilities(model, features), atol=1e-12, rtol=0)

    def tiny_package(self):
        _, _, folds, train = examples()
        validation = []
        for index, source in enumerate(train[:4]):
            validation.append({**source, "split": "validation", "row_index": str(12 + index),
                               "trial_id": f"validation-{index}", "group_id": "validation-group"})
        audit = {"sha256": {name: "0" * 64 for name in ("dataset.csv", "split_assignments.csv", "cv_manifest.json")}}
        base = copy.deepcopy(self.base)
        base["data"].update(fit_rows=12, fit_condition_groups=3, score_rows=4, score_condition_groups=1)
        return {"rows": train + validation, "cv": folds, "audit": audit}, base, validation

    def test_both_real_artifact_routes_pass_submission_consumer_and_keep_accuracy_separate(self):
        package, base, validation = self.tiny_package()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch.object(rf, "load_plan", return_value=(self.plan, base, self.small_route())), contextlib.redirect_stdout(io.StringIO()):
                result = rf.run_training(package, output, self.plan_path)
            self.assertEqual(result["distinct_selected_pipeline_refits"], 1)
            for model_id in rf.ROUTE_OBJECTIVES:
                route_dir = output / "models" / model_id
                report = json.loads((route_dir / "report.json").read_text())
                self.assertNotIn("accuracy", report["validation"])
                self.assertIn("validation_accuracy", report)
                self.assertEqual(report["validation"], validation_metrics(validation,
                    rf.success_probabilities(joblib.load(route_dir / "model.joblib"),
                                             [rf.feature_dict(row) for row in validation])))
                self.assertEqual(report["complexity"]["tree_count"], 4)
                self.assertTrue(report["training"]["shared_fit"])
                self.assertEqual(report["producer_self_replay"]["max_probability_absolute_difference"], 0.0)
                manifest = Path(directory) / f"{model_id}.json"
                create_submission(model_id=model_id, predictions=route_dir / "validation_predictions.csv",
                    run_report=route_dir / "report.json", training_code=Path(rf.__file__),
                    model_artifact=route_dir / "model.joblib", output=manifest,
                    validation_rows=validation, package_audit=package["audit"])
                loaded = load_submission(manifest, validation, package["audit"])
                self.assertEqual(loaded["model_id"], model_id)
            self.assertTrue((output / "cv_results.json").exists())
            self.assertTrue((output / "artifact_hashes.json").exists())

    def test_run_failure_record_preserves_search_journal(self):
        package, base, _ = self.tiny_package()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch.object(rf, "load_plan", return_value=(self.plan, base, self.small_route())), \
                    patch.object(rf, "fit_fold", side_effect=RuntimeError("broken fit")):
                with self.assertRaisesRegex(RuntimeError, "broken fit"):
                    rf.run_training(package, output, self.plan_path)
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual(failure["phase"], "train_cv_search")
            self.assertEqual(json.loads((output / "cv_progress.jsonl").read_text())["status"], "failed")
            self.assertFalse((output / "report.json").exists())
            self.assertFalse((output / "models").exists())

    def test_altered_either_plan_rejected_before_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "plan.json"
            altered.write_bytes(self.plan_path.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                rf.load_plan(altered)
            altered.write_bytes((rf.ROOT / "protocols/model_training_v1.json").read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                rf.load_plan(self.plan_path, altered)


if __name__ == "__main__":
    unittest.main()
