"""Consumer checks for fixed splits, leakage-safe inputs and raw CSV exports."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from baseline import FEATURES, load_dataset
from data_access import ROOT, SPLIT_FILES, export_splits, load_development_data, make_preprocessor


class DataAccessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = load_dataset(ROOT / "data/v1")
        cls.data = load_development_data()

    def test_loader_separates_outcomes_and_metadata_from_model_inputs(self):
        forbidden = {"row_index", "trial_id", "group_id", "split", "success",
                     "execution_sim_s", "evidence_source"}
        for split in ("train", "validation"):
            part = self.data[split]
            self.assertTrue(np.issubdtype(part["y"].dtype, np.integer))
            self.assertEqual(set(part["y"].tolist()), {0, 1})
            for features in part["X"]:
                self.assertEqual(set(features), set(FEATURES))
                self.assertFalse(set(features) & forbidden)
                self.assertTrue(all(isinstance(features[key], float) and np.isfinite(features[key])
                                    for key in FEATURES[1:]))
            self.assertNotIn("success", part["metadata"][0])
        self.assertNotIn("test", self.data)
        self.assertNotIn("historical_test", self.data)

    def test_labels_metadata_and_features_keep_original_filtered_row_order(self):
        for split in ("train", "validation"):
            raw = [row for row in self.package["rows"] if row["split"] == split]
            part = self.data[split]
            self.assertEqual([item["trial_id"] for item in part["metadata"]], [row["trial_id"] for row in raw])
            self.assertEqual([item["row_index"] for item in part["metadata"]], [int(row["row_index"]) for row in raw])
            self.assertEqual(part["y"].tolist(), [int(row["success"]) for row in raw])
            self.assertEqual(part["groups"].tolist(), [row["group_id"] for row in raw])
            self.assertEqual([features["mass_kg"] for features in part["X"]], [float(row["mass_kg"]) for row in raw])

    def test_returned_cv_indexes_match_global_manifest_rows_after_filtering(self):
        canonical = json.loads((ROOT / "data/v1/cv_manifest.json").read_text())
        metadata = self.data["train"]["metadata"]
        groups = self.data["train"]["groups"]
        seen = []
        for (fit, held), frozen in zip(self.data["cv"], canonical, strict=True):
            self.assertEqual([metadata[i]["row_index"] for i in fit], frozen["train_rows"])
            self.assertEqual([metadata[i]["row_index"] for i in held], frozen["validation_rows"])
            self.assertFalse(set(groups[fit]) & set(groups[held]))
            seen.extend(held)
        self.assertEqual(sorted(seen), list(range(len(metadata))))

    def test_preprocessing_does_not_learn_held_out_category_or_statistics(self):
        def row(mass, target):
            result = {key: 1.0 for key in FEATURES}
            result.update(target=target, mass_kg=mass)
            return result
        preprocessing = make_preprocessor(scale=True)
        preprocessing.fit_transform([row(1.0, "bowl"), row(3.0, "bowl")])
        held = preprocessing.transform([row(100.0, "glass")])
        names = preprocessing.named_steps["vectorizer"].get_feature_names_out().tolist()
        mass_index = names.index("mass_kg")
        self.assertNotIn("target=glass", names)
        self.assertEqual(preprocessing.named_steps["scaler"].mean_[mass_index], 2.0)
        self.assertEqual(held[0, mass_index], 98.0)
        self.assertTrue(np.isfinite(held).all())
        tree_preprocessing = make_preprocessor(scale=False)
        unscaled = tree_preprocessing.fit_transform([row(1.0, "bowl"), row(3.0, "bowl")])
        tree_names = tree_preprocessing.named_steps["vectorizer"].get_feature_names_out().tolist()
        self.assertEqual(unscaled[:, tree_names.index("mass_kg")].tolist(), [1.0, 3.0])

    def test_split_exports_preserve_every_source_row_and_are_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = [Path(directory) / name for name in ("first", "second")]
            for path in outputs:
                export_splits(path)
            manifests = [json.loads((path / "manifest.json").read_text(encoding="utf-8")) for path in outputs]
            all_ids = []
            for split, filename in SPLIT_FILES.items():
                expected = [row for row in self.package["rows"] if row["split"] == split]
                path = outputs[0] / filename
                with path.open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    actual = list(reader)
                    self.assertEqual(reader.fieldnames, list(self.package["rows"][0]))
                self.assertEqual(actual, expected)
                all_ids.extend(row["trial_id"] for row in actual)
                self.assertEqual(manifests[0]["files"][filename]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(path.read_bytes(), (outputs[1] / filename).read_bytes())
            self.assertEqual(len(all_ids), len(set(all_ids)))
            self.assertEqual(set(all_ids), {row["trial_id"] for row in self.package["rows"]})
            self.assertEqual(manifests[0], manifests[1])
            self.assertFalse(manifests[0]["files"]["historical_test.csv"]["development_use"])
            self.assertEqual(manifests[0]["source_package_sha256"], self.package["audit"]["sha256"])

    def test_export_does_not_overwrite_or_write_inside_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("unchanged", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_splits(output)
            self.assertEqual(marker.read_text(encoding="utf-8"), "unchanged")
        forbidden = ROOT / "data/v1/no-data-export-here"
        with self.assertRaises(ValueError):
            export_splits(forbidden)
        self.assertFalse(forbidden.exists())


if __name__ == "__main__":
    unittest.main()
