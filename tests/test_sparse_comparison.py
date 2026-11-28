"""Consumer-visible nested grouping, sparse eligibility, OOF and artifact contracts."""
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

from baseline import FEATURES, feature_dict, validation_metrics
from run_sparse_comparison import (FULL, ROOT, SPARSE, choose_candidate, complete_oof,
    descriptive_bootstrap, inner_folds, load_plans, make_pipeline, oof_metrics,
    prediction_rows, run_comparison, search_candidates, success_probabilities, validate_folds)
from sparse_features import RawFeatureSubset, feature_record, raw_names


def examples():
    rows = []
    for group in range(12):
        for repetition, label in enumerate((0, 0, 1, 1)):
            row = {name: "1.0" for name in FEATURES}
            row.update(target="bowl" if group < 6 else "bottle", mass_kg=str(0.1 + 0.8 * label),
                descent_speed_m_s=str(0.1 + 0.2 * label), row_index=str(len(rows)),
                trial_id=f"trial-{group}-{repetition}", group_id=f"condition-{group:02}",
                split="train", success=str(label))
            rows.append(row)
    return rows


def candidate(index, loss, count, *, eligible=True, fold_counts=None):
    return {"candidate_index": index, "mean_cv_log_loss": loss, "max_raw_count": count,
            "eligible": eligible, "folds": [{"selection": {"raw_count": c}}
                for c in (fold_counts if fold_counts is not None else [count] * 3)]}


class SparseComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.base, cls.routes = load_plans(ROOT / "protocols/sparse_rf_exploration_v2.json")

    def test_nested_folds_are_contained_grouped_and_cover_outer_training_only(self):
        rows = examples()
        outer = inner_folds(rows, range(len(rows)))
        validate_folds(rows, outer)
        for fit, held in outer:
            inner = inner_folds(rows, fit)
            records = validate_folds(rows, inner, fit)
            self.assertEqual({i for _, b in inner for i in b}, set(fit))
            self.assertFalse({i for a, b in inner for i in a + b} & set(held))
            for record in records:
                self.assertTrue(all(identity["split"] == "train" for identity in record["score_identities"]))
                self.assertEqual({r["row_index"] for r in record["train_identities"]},
                                 {rows[i]["row_index"] for i in record["train_local_indices"]})
        broken = copy.deepcopy(outer)
        broken[0][1].append(broken[0][0][0])
        with self.assertRaises(ValueError):
            validate_folds(rows, broken)
        invalid = copy.deepcopy(rows)
        invalid[outer[0][0][0]]["group_id"] = rows[outer[0][1][0]]["group_id"]
        with self.assertRaisesRegex(ValueError, "group leakage"):
            validate_folds(invalid, outer)

    def test_raw_count_collapses_target_dummies_and_rejects_undeclared_products(self):
        self.assertEqual(raw_names(["target=bowl", "target=pen", "mass_kg"]), ["target", "mass_kg"])
        with self.assertRaises(ValueError):
            raw_names(["mass_kg*scale"])
        rows = examples()
        features = [feature_dict(row) for row in rows]
        y = np.asarray([int(row["success"]) for row in rows])
        full = make_pipeline(self.routes[0], {"C": 1.0}).fit(features, y)
        record = feature_record(full)
        self.assertEqual(record["raw_count"], 11)
        self.assertEqual(record["selected_encoded_count"], 12)

    def test_sparse_selection_respects_tolerance_complexity_and_exact_ties(self):
        records = [candidate(0, 0.2, 11), candidate(3, 0.505, 2), candidate(2, 0.505, 2),
                   candidate(4, 0.49, 3), candidate(5, 0.511, 1)]
        self.assertEqual(choose_candidate(records, sparse=True, full_reference=0.5)["candidate_index"], 2)
        self.assertEqual(choose_candidate([candidate(0, 0.51, 1)], sparse=True,
                                          full_reference=0.5)["candidate_index"], 0)
        self.assertEqual(choose_candidate([candidate(4, 0.4, 2), candidate(1, 0.4, 3)])["candidate_index"], 1)
        self.assertIsNone(choose_candidate([candidate(0, None, 0, eligible=False),
            candidate(1, 0.52, 1), candidate(2, 0.4, 11)], sparse=True, full_reference=0.5))
        self.assertIsNone(choose_candidate([candidate(0, 0.4, 2, fold_counts=[0, 1, 2])],
                                          sparse=True, full_reference=0.5))

    def test_subsets_and_vocabulary_scaling_are_fit_inside_the_fold(self):
        rows = examples()
        features = [feature_dict(row) for row in rows]
        y = np.asarray([int(row["success"]) for row in rows])
        fit = list(range(24))
        held = list(range(24, 48))
        model = make_pipeline(self.routes[3], {"C": 1.0}).fit([features[i] for i in fit], y[fit])
        names = model.named_steps["vectorizer"].get_feature_names_out().tolist()
        self.assertNotIn("target=bottle", names)
        self.assertEqual(set(raw_names(names)), set(self.routes[3]["raw_features"]))
        assert_allclose(model.named_steps["scaler"].mean_,
            model.named_steps["vectorizer"].transform(model.named_steps["subset"].transform(
                [features[i] for i in fit])).mean(axis=0))
        poisoned = copy.deepcopy(features)
        for i in held:
            poisoned[i]["mass_kg"] = 1e8
            poisoned[i]["x_m"] = 1e12
        repeated = make_pipeline(self.routes[3], {"C": 1.0}).fit([poisoned[i] for i in fit], y[fit])
        assert_allclose(model.named_steps["logistic"].coef_, repeated.named_steps["logistic"].coef_)
        self.assertTrue(np.isfinite(success_probabilities(repeated, [poisoned[i] for i in held])).all())
        speed = make_pipeline(self.routes[2], {"C": 1.0}).fit(features, y)
        self.assertEqual(feature_record(speed)["selected_raw_features"], ["descent_speed_m_s"])
        with self.assertRaises(ValueError):
            RawFeatureSubset(("success",)).fit(features)

    def test_sparse_predictions_do_not_require_raw_inputs_claimed_to_be_removed(self):
        rows = examples()
        features = [feature_dict(row) for row in rows]
        labels = np.asarray([int(row["success"]) for row in rows])
        model = make_pipeline(self.routes[1], {"C": 1.0, "alpha": 0.1}).fit(features, labels)
        record = feature_record(model)
        self.assertLess(record["raw_count"], len(FEATURES))
        retained = set(record["selected_raw_features"])
        reduced = [{key: value for key, value in row.items() if key in retained} for row in features]
        assert_allclose(success_probabilities(model, reduced), success_probabilities(model, features),
                        rtol=0, atol=1e-12)

    def test_zero_feature_candidate_retains_every_fold_and_no_partial_average(self):
        rows = examples()
        features = [feature_dict(row) for row in rows]
        labels = np.asarray([int(row["success"]) for row in rows])
        route = copy.deepcopy(self.routes[1])
        route["parameter_grid"] = {"C": [1.0], "alpha": [1e6]}
        journal = io.StringIO()
        records = search_candidates(features, labels, inner_folds(rows, range(len(rows))), route, journal, "test")
        self.assertEqual(len(records[0]["folds"]), 3)
        self.assertFalse(records[0]["eligible"])
        self.assertIsNone(records[0]["mean_cv_log_loss"])
        self.assertEqual({fold["status"] for fold in records[0]["folds"]}, {"ineligible_zero_features"})
        self.assertIsNone(choose_candidate(records, sparse=True, full_reference=0.5))
        events = [json.loads(line) for line in journal.getvalue().splitlines()]
        self.assertEqual(sum(event["event"] == "candidate_fold" for event in events), 3)

    def test_unexpected_fit_failure_journals_and_reraises(self):
        rows = examples()
        features = [feature_dict(row) for row in rows]
        y = np.asarray([int(row["success"]) for row in rows])
        journal = io.StringIO()
        with patch("run_sparse_comparison.fit_fold", side_effect=RuntimeError("numerical failure")):
            with self.assertRaisesRegex(RuntimeError, "numerical failure"):
                search_candidates(features, y, inner_folds(rows, range(len(rows))), self.routes[0], journal, "test")
        event = json.loads(journal.getvalue())
        self.assertEqual(event["status"], "failed")
        self.assertEqual(event["candidate_index"], 0)
        self.assertEqual(event["stage"], "test")

    def test_oof_metrics_preserve_train_metadata_and_require_whole_coverage(self):
        rows = examples()
        p = np.asarray([0.25 if row["success"] == "0" else 0.5 for row in rows])
        result = complete_oof(rows, p, np.ones(len(rows), dtype=int))
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["failure_recall"], 1.0)
        records = prediction_rows(rows, p)
        self.assertEqual([record["split"] for record in records], ["train"] * len(rows))
        self.assertEqual([record["trial_id"] for record in records], [row["trial_id"] for row in rows])
        bad = np.ones(len(rows), dtype=int)
        bad[0] = 0
        with self.assertRaises(ValueError):
            complete_oof(rows, p, bad)
        with self.assertRaises(ValueError):
            complete_oof(rows, np.full(len(rows), np.nan), np.ones(len(rows), dtype=int))
        validation = [{**row, "split": "validation"} for row in rows]
        with self.assertRaises(ValueError):
            oof_metrics(validation, p)
        self.assertEqual(result["log_loss"], validation_metrics(validation, p)["log_loss"])

    def test_bootstrap_is_paired_family_grouped_replayable_and_descriptive(self):
        rows = examples()
        reference = np.asarray([0.2 if row["success"] == "0" else 0.8 for row in rows])
        result = descriptive_bootstrap(rows, {FULL: reference, "identical": reference}, resamples=20)
        repeated = descriptive_bootstrap(rows, {FULL: reference, "identical": reference}, resamples=20)
        self.assertEqual(result, repeated)
        weights = np.asarray(result["group_multiplicities"])
        for indices in result["family_indices"].values():
            assert_allclose(weights[:, indices].sum(axis=1), len(indices))
        contrast = result["differences"]["identical"]
        self.assertEqual((contrast["estimate"], contrast["lower"], contrast["upper"]), (0.0, 0.0, 0.0))
        self.assertIn("not independent confirmation", result["scope"])
        # At endpoints, bootstrap clipping agrees with sklearn's float64 log-loss convention.
        endpoints = np.asarray([float(row["success"]) for row in rows])
        endpoint_result = descriptive_bootstrap(rows, {FULL: endpoints, "candidate": reference}, resamples=5)
        self.assertAlmostEqual(endpoint_result["differences"]["candidate"]["estimate"],
            oof_metrics(rows, reference)["log_loss"] - oof_metrics(rows, endpoints)["log_loss"])

    def test_importable_subset_pipeline_reloads_in_fresh_process(self):
        rows = examples()
        features = [feature_dict(row) for row in rows]
        labels = np.asarray([int(row["success"]) for row in rows])
        model = make_pipeline(self.routes[3], {"C": 1.0}).fit(features, labels)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(model, path)
            script = ("import json,joblib,sys; from train_lasso import success_probabilities; "
                      "m=joblib.load(sys.argv[1]); print(json.dumps(success_probabilities(m,json.loads(sys.argv[2])).tolist()))")
            output = subprocess.check_output([sys.executable, "-c", script, str(path), json.dumps(features)],
                                             cwd=ROOT, text=True)
        assert_allclose(json.loads(output), success_probabilities(model, features), rtol=0, atol=1e-12)

    def test_small_end_to_end_keeps_incomplete_sparse_honest_and_frozen_final_folds(self):
        rows = examples()
        cv = inner_folds(rows, range(len(rows)))
        validation = [{**row, "split": "validation", "trial_id": f"validation-{i}",
            "row_index": str(1000 + i), "group_id": f"validation-{i // 4}"}
            for i, row in enumerate(rows[:8])]
        package = {"rows": rows + validation, "cv": cv, "audit": {"sha256": {}}}
        base = copy.deepcopy(self.base)
        base["data"].update(fit_rows=len(rows), fit_condition_groups=12, score_rows=8, score_condition_groups=2)
        routes = copy.deepcopy(self.routes)
        for route in routes:
            route["parameter_grid"] = {"C": [1.0]}
            if route["model_id"] == SPARSE:
                route["parameter_grid"]["alpha"] = [1e6]
        config = {"source_sha256": {"run_sparse_comparison.py": "0" * 64}, "versions": {"python": "test"}}
        with tempfile.TemporaryDirectory() as tmp, patch("run_sparse_comparison.load_plans", return_value=(self.plan, base, routes)), \
                patch("run_sparse_comparison.run_config", return_value=config):
            output = Path(tmp) / "results"
            report = run_comparison(package, output, ROOT / "protocols/sparse_rf_exploration_v2.json")
            self.assertEqual(report["status"], "incomplete_routes")
            self.assertEqual(report["outer_oof"][SPARSE]["covered_rows"], 0)
            self.assertNotIn("metrics", report["outer_oof"][SPARSE])
            self.assertFalse((output / SPARSE / "model.joblib").exists())
            self.assertFalse((output / "models" / SPARSE / "model.joblib").exists())
            self.assertFalse((output / f"{SPARSE}_oof_predictions.csv").exists())
            original = json.loads((output / "outer_folds.json").read_text())
            final = json.loads((output / "final_train_cv/folds.json").read_text())
            self.assertEqual(original, final)
            for model_id in (FULL, "logistic_speed_only_v2", "logistic_object_only_v2"):
                self.assertEqual(report["outer_oof"][model_id]["covered_rows"], len(rows))
                model_dir = output / "models" / model_id
                fitted = joblib.load(model_dir / "model.joblib")
                p = success_probabilities(fitted, [feature_dict(row) for row in validation])
                self.assertEqual(report["final_models"][model_id]["validation"], validation_metrics(validation, p))
                self.assertNotIn("accuracy", report["final_models"][model_id]["validation"])
                self.assertEqual(report["final_models"][model_id]["producer_self_replay"]["max_probability_absolute_difference"], 0.0)
            events = [json.loads(line) for line in (output / "fit_journal.jsonl").read_text().splitlines()]
            self.assertEqual(sum(e["event"] == "candidate_fold" for e in events), 48)

    def test_altered_exploration_plan_fails_before_any_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_bytes((ROOT / "protocols/sparse_rf_exploration_v2.json").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "frozen v2"):
                load_plans(path)


if __name__ == "__main__":
    unittest.main()
