"""Partition-aware numeric regressions, without fitting or model inference."""
import copy
import json
import math
import unittest

import numpy as np

from baseline import validation_metrics
from evaluate_models import calibration_bins
from evaluation_statistics import (
    METRICS, binary_metrics, calibration_statistics, condition_bootstrap,
)
from evaluation_uncertainty import grouped_bootstrap


def rows_for(split, groups):
    return [
        {"group_id": group, "target": family, "split": split, "success": str(label)}
        for group, family, labels in groups
        for label in labels
    ]


class BinaryStatisticsTests(unittest.TestCase):
    def test_hand_computed_metrics_include_auc_ties_and_success_threshold_ties(self):
        labels = [0, 0, 1, 1]
        probabilities = [0.1, 0.5, 0.5, 0.9]
        result = binary_metrics(labels, probabilities)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["confusion_matrix_labels"], [0, 1])
        self.assertEqual(result["roc_auc"], 0.875)
        self.assertEqual(result["balanced_accuracy"], 0.75)
        self.assertEqual(result["failure_recall"], 0.5)
        self.assertAlmostEqual(result["brier"], 0.13)
        self.assertAlmostEqual(result["log_loss"], -math.log(0.45) / 2)
        self.assertEqual(result["undefined"], {})
        rows = rows_for("validation", [("one", "bowl", labels)])
        self.assertEqual(result, validation_metrics(rows, probabilities))

    def test_endpoint_probabilities_are_not_clipped_for_brier_or_confusion(self):
        probabilities = np.array([1.0, 0.0])
        result = binary_metrics([0, 1], probabilities)
        self.assertEqual(result["brier"], 1.0)
        self.assertEqual(result["roc_auc"], 0.0)
        self.assertEqual(result["confusion_matrix"], [[0, 1], [1, 0]])
        self.assertAlmostEqual(result["log_loss"], -math.log(np.finfo(np.float64).eps))
        self.assertEqual(probabilities.tolist(), [1.0, 0.0])
        json.dumps(result, allow_nan=False)

    def test_single_class_metrics_are_null_with_explicit_reasons(self):
        for label, probabilities, failure_recall, matrix in (
            (0, [0.1, 0.5], 0.5, [[1, 1], [0, 0]]),
            (1, [0.5, 1.0], None, [[0, 0], [0, 2]]),
        ):
            with self.subTest(label=label):
                result = binary_metrics([label, label], probabilities)
                self.assertIsNone(result["roc_auc"])
                self.assertIsNone(result["balanced_accuracy"])
                self.assertEqual(result["failure_recall"], failure_recall)
                self.assertEqual(result["confusion_matrix"], matrix)
                expected = {"roc_auc": "requires both classes",
                            "balanced_accuracy": "requires both classes"}
                if label == 1:
                    expected["failure_recall"] = "requires failures"
                self.assertEqual(result["undefined"], expected)
                json.dumps(result, allow_nan=False)

    def test_invalid_labels_and_probabilities_are_rejected(self):
        for labels in ([], [[0], [1]], [0, 2], [0, 0.5], [0, math.nan], None):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                binary_metrics(labels, [0.1, 0.9])
        for probabilities in ([], [0.1], [[0.1], [0.9]], [math.nan, 0.9],
                              [0.1, math.inf], [-0.1, 0.9], [0.1, 1.1]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                binary_metrics([0, 1], probabilities)


class CalibrationStatisticsTests(unittest.TestCase):
    def test_fixed_bin_edges_means_and_empty_support(self):
        labels = [0, 1, 1, 0, 1, 0]
        probabilities = [0.0, 0.099, 0.1, 0.5, 0.999, 1.0]
        bins = calibration_statistics(labels, probabilities)
        self.assertEqual(len(bins), 10)
        self.assertEqual([entry["count"] for entry in bins], [2, 1, 0, 0, 0, 1, 0, 0, 0, 2])
        for index, entry in enumerate(bins):
            self.assertEqual(entry["bin"], index)
            self.assertEqual(entry["lower"], index / 10)
            self.assertEqual(entry["upper"], (index + 1) / 10)
            self.assertEqual(entry["right_closed"], index == 9)
        self.assertAlmostEqual(bins[0]["mean_p_success"], 0.0495)
        self.assertEqual(bins[0]["observed_success_fraction"], 0.5)
        self.assertEqual(bins[1]["mean_p_success"], 0.1)
        self.assertEqual(bins[1]["observed_success_fraction"], 1.0)
        self.assertEqual(bins[5]["observed_success_fraction"], 0.0)
        self.assertAlmostEqual(bins[9]["mean_p_success"], 0.9995)
        self.assertEqual(bins[9]["observed_success_fraction"], 0.5)
        self.assertIsNone(bins[2]["mean_p_success"])
        self.assertIsNone(bins[2]["observed_success_fraction"])
        rows = rows_for("validation", [("one", "bowl", labels)])
        self.assertEqual(bins, calibration_bins(rows, probabilities))
        json.dumps(bins, allow_nan=False)

    def test_invalid_labels_probabilities_and_alignment_are_rejected(self):
        for labels, probabilities in (([], []), ([0, 1], [0.1]), ([0, 2], [0.1, 0.9]),
                                      ([0, 1], [math.nan, 0.9]), ([0, 1], [-0.1, 0.9]),
                                      ([0, 1], [0.1, 1.1])):
            with self.subTest(labels=labels, probabilities=probabilities), self.assertRaises(ValueError):
                calibration_statistics(labels, probabilities)


class PartitionBootstrapTests(unittest.TestCase):
    def test_actual_partitions_have_identical_math_and_truthful_metadata(self):
        probabilities = {"reference": [0.5] * 4, "candidate": [0.1, 0.2, 0.8, 0.9]}
        expected = {"log_loss": -math.log(0.72) / 2, "brier": 0.025,
                    "roc_auc": 1.0, "balanced_accuracy": 1.0, "failure_recall": 1.0}
        reference = {"log_loss": math.log(2), "brier": 0.25,
                     "roc_auc": 0.5, "balanced_accuracy": 0.5, "failure_recall": 0.0}
        for partition, split in (("validation", "validation"), ("development", "train"),
                                 ("independent_final", "test")):
            with self.subTest(partition=partition):
                rows = rows_for(split, [("a", "bowl", [0, 0]), ("b", "glass", [1, 1])])
                unchanged = copy.deepcopy(rows)
                result = condition_bootstrap(rows, probabilities, reference="reference",
                                             resamples=3, seed=7, partition=partition)
                self.assertEqual(rows, unchanged)
                self.assertEqual(result["group_order"], ["a", "b"])
                self.assertEqual(result["group_weights"], [[1, 1]] * 3)
                protocol = result["summary"]["protocol"]
                self.assertEqual(protocol["partition"], partition)
                self.assertEqual(protocol["metric_implementation"], "evaluation_statistics.binary_metrics")
                self.assertEqual(protocol["family_group_counts"], {"bowl": 1, "glass": 1})
                if partition != "validation":
                    self.assertNotIn("Validation is development data", " ".join(protocol["limitations"]))
                for metric in METRICS:
                    interval = result["summary"]["models"]["candidate"][metric]
                    difference = result["summary"]["differences"]["candidate"][metric]
                    for key in ("estimate", "lower", "upper"):
                        self.assertAlmostEqual(interval[key], expected[metric])
                        self.assertAlmostEqual(difference[key], expected[metric] - reference[metric])
                    self.assertEqual(interval["valid_resamples"], 3)
                    self.assertEqual(interval["undefined_resamples"], 0)
                json.dumps(result, allow_nan=False)

    def test_all_undefined_final_intervals_remain_null(self):
        rows = rows_for("test", [("a", "bowl", [1]), ("b", "glass", [1, 1])])
        result = condition_bootstrap(rows, {"reference": [0.5] * 3, "candidate": [0.25] * 3},
                                     reference="reference", resamples=3, seed=9,
                                     partition="independent_final")
        for metric in ("roc_auc", "balanced_accuracy", "failure_recall"):
            for interval in (result["summary"]["models"]["candidate"][metric],
                             result["summary"]["differences"]["candidate"][metric]):
                for key in ("estimate", "lower", "upper"):
                    self.assertIsNone(interval[key])
                self.assertEqual(interval["valid_resamples"], 0)
                self.assertEqual(interval["undefined_resamples"], 3)
                self.assertEqual(sum(interval["undefined_reasons"].values()), 3)
                self.assertEqual(interval["interval_condition"], "undefined_no_valid_resamples")
        json.dumps(result, allow_nan=False)

    def test_partition_names_must_match_every_actual_row_split(self):
        for partition, expected_split in (("validation", "validation"), ("development", "train"),
                                          ("independent_final", "test")):
            for split in ("validation", "train", "test", "development", "independent_final"):
                if split == expected_split:
                    continue
                rows = rows_for(expected_split, [("a", "bowl", [0, 1])])
                rows[1]["split"] = split
                with self.subTest(partition=partition, split=split), self.assertRaises(ValueError):
                    condition_bootstrap(rows, {"reference": [0.1, 0.9]}, reference="reference",
                                        resamples=2, seed=3, partition=partition)
        rows = rows_for("test", [("a", "bowl", [0, 1])])
        for partition in (None, "test", "train", "final", "", []):
            with self.subTest(partition=partition), self.assertRaises(ValueError):
                condition_bootstrap(rows, {"reference": [0.1, 0.9]}, reference="reference",
                                    resamples=2, seed=3, partition=partition)

    def test_validation_wrappers_keep_guards_and_original_bootstrap_metadata(self):
        rows = rows_for("validation", [("a", "bowl", [0, 1])])
        models = {"reference": [0.1, 0.9]}
        generic = condition_bootstrap(rows, models, reference="reference", resamples=2,
                                      seed=3, partition="validation")
        legacy = grouped_bootstrap(rows, models, reference="reference", resamples=2, seed=3)
        generic["summary"]["protocol"]["metric_implementation"] = "baseline.validation_metrics"
        self.assertEqual(legacy, generic)
        self.assertEqual(legacy["summary"]["protocol"]["limitations"][0],
                         "Validation is development data, not an independent final-test assessment.")
        for split in ("train", "test", "development", "independent_final"):
            invalid = copy.deepcopy(rows)
            invalid[0]["split"] = split
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, "VALIDATION"):
                    validation_metrics(invalid, models["reference"])
                with self.assertRaisesRegex(ValueError, "validation"):
                    calibration_bins(invalid, models["reference"])
                with self.assertRaisesRegex(ValueError, "VALIDATION"):
                    grouped_bootstrap(invalid, models, reference="reference", resamples=2, seed=3)


if __name__ == "__main__":
    unittest.main()
