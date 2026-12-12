"""Development-only runner guardrails; no training, model loading or network."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_lr_rf_development as rehearsal


class DevelopmentRunnerTests(unittest.TestCase):
    def write_review(self, root, registry):
        review = root / "review.json"
        pin = root / "review.sha256"
        content = rehearsal.payload(registry)
        review.write_bytes(content)
        pin.write_text(rehearsal.digest(content) + "\n", encoding="ascii")
        return review, pin

    def registry(self):
        return {"schema_version": 1, "purpose": "development", "models": [
            {"model_id": name, "artifact_sha256": digest, "output_kind": "probability"}
            for name, digest in rehearsal.APPROVED.items()]}

    def test_self_consistent_unknown_artifact_pin_cannot_authorize_another_model(self):
        registry = self.registry()
        registry["models"][1]["artifact_sha256"] = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            review, pin = self.write_review(Path(directory), registry)
            with patch.object(rehearsal, "REVIEW", review), patch.object(rehearsal, "REVIEW_PIN", pin):
                with self.assertRaisesRegex(ValueError, "known LR reference"):
                    rehearsal.approved_review()

    def test_development_runner_refuses_final_purpose_even_with_matching_pin(self):
        registry = self.registry()
        registry["purpose"] = "independent_final"
        with tempfile.TemporaryDirectory() as directory:
            review, pin = self.write_review(Path(directory), registry)
            with patch.object(rehearsal, "REVIEW", review), patch.object(rehearsal, "REVIEW_PIN", pin):
                with self.assertRaisesRegex(ValueError, "development only"):
                    rehearsal.approved_review()

    def test_changed_registry_cannot_reuse_retained_review_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            review, pin = self.write_review(Path(directory), self.registry())
            review.write_bytes(review.read_bytes() + b"\n")
            with patch.object(rehearsal, "REVIEW", review), patch.object(rehearsal, "REVIEW_PIN", pin):
                with self.assertRaisesRegex(ValueError, "review changed"):
                    rehearsal.approved_review()

    def test_duplicate_model_id_cannot_hide_a_missing_model(self):
        registry = self.registry()
        registry["models"][1] = copy.deepcopy(registry["models"][0])
        with tempfile.TemporaryDirectory() as directory:
            review, pin = self.write_review(Path(directory), registry)
            with patch.object(rehearsal, "REVIEW", review), patch.object(rehearsal, "REVIEW_PIN", pin):
                with self.assertRaises(ValueError):
                    rehearsal.approved_review()

    def test_commitment_must_be_outside_output_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for commitment in (root / "out/lock.json", root / "out/predictions/lock.json", root / "cache/lock.json"):
                with self.subTest(commitment=commitment):
                    with self.assertRaisesRegex(ValueError, "outside"):
                        rehearsal.destinations(root / "cache", root / "out", commitment)
            self.assertEqual(list(root.iterdir()), [])

    def test_existing_commitment_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "retained.json"
            path.write_bytes(b"previous retained identity")
            with self.assertRaisesRegex(ValueError, "commitment file must be new"):
                rehearsal.destinations(root / "cache", root / "out", path)
            self.assertEqual(path.read_bytes(), b"previous retained identity")
            self.assertFalse((root / "out").exists())

    def test_dangling_symlinks_cannot_redirect_a_new_output_or_commitment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind in ("output", "commitment", "cache"):
                with self.subTest(kind=kind):
                    link = root / kind
                    target = root / (kind + "-outside")
                    link.symlink_to(target, target_is_directory=kind != "commitment")
                    args = {"model_cache": root / "models", "output": root / "results", "commitment": root / "retained.json"}
                    args[{"output": "output", "commitment": "commitment", "cache": "model_cache"}[kind]] = link
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        rehearsal.destinations(**args)
                    self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
