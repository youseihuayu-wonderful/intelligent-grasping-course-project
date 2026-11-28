"""Isolated LASSO boundaries: leakage, zero-feature handling and saved-model use."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from numpy.testing import assert_allclose

from lasso_features import LassoSelector, NoSelectedFeaturesError
from train_lasso import (ROOT, choose_candidate, fit_fold, load_plan, make_pipeline,
                         search_candidates, success_probabilities)


def examples():
    features, labels = [], []
    for group in range(3):
        for mass, label in ((0.1, 0), (0.2, 0), (0.8, 1), (0.9, 1)):
            features.append({"target": "bowl", "mass_kg": mass + group * 0.001,
                             "opening_m": 0.08})
            labels.append(label)
    folds = []
    for group in range(3):
        held = list(range(group * 4, group * 4 + 4))
        fit = [i for i in range(12) if i not in held]
        folds.append((fit, held))
    return features, np.asarray(labels), folds


class LassoTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.route = load_plan(ROOT / "protocols/model_training_v1.json")

    def test_real_screening_keeps_signal_not_constant_and_predicts_both_classes(self):
        features, y, _ = examples()
        model = make_pipeline(self.route, {"alpha": 0.01, "C": 10.0}).fit(features, y)
        names = model.named_steps["vectorizer"].get_feature_names_out()
        kept = model.named_steps["selector"].get_feature_names_out(names).tolist()
        self.assertEqual(kept, ["mass_kg"])
        p = success_probabilities(model, features)
        self.assertTrue((p[y == 0] < 0.5).all())
        self.assertTrue((p[y == 1] > 0.5).all())

    def test_fold_local_vocabulary_and_scaling_do_not_learn_heldout_context(self):
        features, y, folds = examples()
        train_ids, held_ids = folds[0]
        poisoned = copy.deepcopy(features)
        for i in held_ids:
            poisoned[i]["target"] = "bottle"
            poisoned[i]["mass_kg"] = 1e6
        original = fit_fold(features, y, train_ids, held_ids, self.route, {"alpha": 0.01, "C": 1.0})
        changed = fit_fold(poisoned, y, train_ids, held_ids, self.route, {"alpha": 0.01, "C": 1.0})
        self.assertEqual(original["selection"], changed["selection"])
        self.assertNotIn("target=bottle", [r["name"] for r in changed["selection"]["coefficients"]])
        model = make_pipeline(self.route, {"alpha": 0.01, "C": 1.0}).fit([poisoned[i] for i in train_ids], y[train_ids])
        names = model.named_steps["vectorizer"].get_feature_names_out().tolist()
        actual_mean = model.named_steps["scaler"].mean_[names.index("mass_kg")]
        self.assertAlmostEqual(actual_mean, np.mean([features[i]["mass_kg"] for i in train_ids]))
        self.assertTrue(np.isfinite(success_probabilities(model, [poisoned[i] for i in held_ids])).all())

    def test_threshold_is_strict_and_zero_features_never_restore_all_inputs(self):
        X = np.asarray([[0.0], [1.0], [2.0], [3.0]])
        y = np.asarray([0, 0, 1, 1])
        first = LassoSelector(alpha=0.01).fit(X, y)
        threshold = abs(first.estimator_.coef_[0])
        self.assertGreater(threshold, 0)
        boundary = LassoSelector(alpha=0.01, coefficient_threshold=threshold).fit(X, y)
        self.assertFalse(boundary.get_support().any())
        with self.assertRaises(NoSelectedFeaturesError):
            boundary.transform(X)
        with self.assertRaises(ValueError):
            first.transform(np.column_stack([X, X]))

    def test_zero_feature_candidates_retain_all_fold_failures_without_partial_mean(self):
        features, y, folds = examples()
        route = copy.deepcopy(self.route)
        route["parameter_grid"] = {"C": [1.0], "alpha": [1e6, 2e6]}
        progress = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()):
            records = search_candidates(features, y, folds, route, progress)
        for record in records:
            self.assertFalse(record["eligible"])
            self.assertIsNone(record["mean_cv_log_loss"])
            self.assertEqual({r["status"] for r in record["folds"]}, {"ineligible_zero_features"})
            self.assertEqual({r["selection"]["selected_count"] for r in record["folds"]}, {0})
        statuses = [json.loads(line) for line in progress.getvalue().splitlines()]
        self.assertEqual({(r["candidate_index"], r["fold"]) for r in statuses},
                         {(candidate, fold) for candidate in (0, 1) for fold in range(3)})
        with self.assertRaisesRegex(ValueError, "No eligible"):
            choose_candidate(records)

    def test_exact_tie_uses_predeclared_index_not_input_order_or_partial_score(self):
        records = [{"candidate_index": 3, "eligible": True, "mean_cv_log_loss": 0.5},
                   {"candidate_index": 0, "eligible": False, "mean_cv_log_loss": None},
                   {"candidate_index": 1, "eligible": True, "mean_cv_log_loss": 0.5}]
        self.assertEqual(choose_candidate(records)["candidate_index"], 1)
        records[2]["mean_cv_log_loss"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            choose_candidate(records)

    def test_unexpected_fit_error_is_preserved_and_aborts_search(self):
        features, y, folds = examples()
        progress = io.StringIO()
        with patch("train_lasso.fit_fold", side_effect=RuntimeWarning("numerical failure")):
            with self.assertRaisesRegex(RuntimeWarning, "numerical failure"):
                search_candidates(features, y, folds, self.route, progress)
        events = [json.loads(line) for line in progress.getvalue().splitlines()]
        self.assertEqual(events, [{"candidate_index": 0, "parameters": {"C": 0.1, "alpha": 0.0001},
                                  "fold": 0, "status": "failed", "error_type": "RuntimeWarning",
                                  "error": "numerical failure"}])

    def test_saved_pipeline_predicts_in_fresh_process_without_main_module_classes(self):
        features, y, _ = examples()
        model = make_pipeline(self.route, {"alpha": 0.01, "C": 1.0}).fit(features, y)
        with tempfile.TemporaryDirectory() as temporary:
            artifact = Path(temporary) / "trusted_model.joblib"
            joblib.dump(model, artifact)
            code = ("import joblib,json,sys; from train_lasso import success_probabilities; "
                    "model=joblib.load(sys.argv[1]); "
                    "print(json.dumps(success_probabilities(model,json.loads(sys.argv[2])).tolist()))")
            output = subprocess.check_output([sys.executable, "-c", code, str(artifact), json.dumps(features)], cwd=ROOT, text=True)
        assert_allclose(json.loads(output), success_probabilities(model, features), atol=1e-12, rtol=0)

    def test_altered_search_plan_is_rejected_before_fitting(self):
        original = (ROOT / "protocols/model_training_v1.json").read_text()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.json"
            path.write_text(original.replace('"folds": 3', '"folds": 2'))
            with self.assertRaisesRegex(ValueError, "predeclared"):
                load_plan(path)


if __name__ == "__main__":
    unittest.main()
