"""Audit-consumer integrity and output safety; no network, training or pickles."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audit_rf_reproduction import (FEATURES, FRANCO, ORIGINAL, ROOT, audit,
                                   compare_predictions, fetch_inputs, locations)


def entry(content, name="source/example.py"):
    return {"file": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
            "url": "https://example.invalid/pinned-source"}


class AuditInputTests(unittest.TestCase):
    def test_corrupt_cache_is_rejected_without_replacing_user_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "source/example.py"
            path.parent.mkdir()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "left untouched"):
                fetch_inputs(root, [entry(b"correct")], offline=True)
            self.assertEqual(path.read_bytes(), b"changed")

    def test_download_preserves_raw_crlf_bytes_for_cross_platform_hashes(self):
        content = b"first\r\nsecond\r\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(content)):
                result = fetch_inputs(root, [entry(content)], offline=False)
            self.assertEqual((root / "source/example.py").read_bytes(), content)
            self.assertEqual(result[0]["sha256"], hashlib.sha256(content).hexdigest())

    def test_failed_download_does_not_leave_an_apparently_cached_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"wrong bytes")):
                with self.assertRaises(ValueError):
                    fetch_inputs(root, [entry(b"good")], offline=False)
            self.assertFalse((root / "source/example.py").exists())

    def test_offline_missing_input_never_starts_a_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Offline evidence missing"):
                fetch_inputs(root, [entry(b"missing")], offline=True)
            self.assertFalse((root / "source/example.py").exists())

    def test_cache_path_escape_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("../escaped", "C:/escaped", "/escaped", "source/../escaped", "source\\escaped"):
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        fetch_inputs(root, [entry(b"value", name)], offline=True)
            self.assertFalse((root / "escaped").exists())

    def test_existing_output_remains_unchanged_before_any_audit_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "result"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "new path"):
                audit(root / "cache", output, offline=True)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
            self.assertFalse((root / "cache").exists())

    def test_output_and_cache_cannot_contain_one_another(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for cache, output in ((root / "cache", root / "cache/out"),
                                  (root / "out/cache", root / "out")):
                with self.subTest(cache=cache, output=output):
                    with self.assertRaisesRegex(ValueError, "disjoint"):
                        locations(cache, output)
            self.assertEqual(list(root.iterdir()), [])

    def test_frozen_data_cannot_be_used_as_output(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "frozen"):
                locations(Path(directory) / "cache", ROOT / "data/rf-audit-not-created")
            self.assertFalse((ROOT / "data/rf-audit-not-created").exists())


class AuditContrastTests(unittest.TestCase):
    def test_disagreements_use_success_ties_and_authoritative_truth(self):
        rows = []
        for index, truth in enumerate((0, 1, 0)):
            row = {name: .1 for name in FEATURES}
            row.update(target="bowl", row_index=str(index), trial_id=f"trial-{index}",
                       group_id=f"group-{index}", success=str(truth), split="validation")
            rows.append(row)
        differences, summary = compare_predictions(rows, {ORIGINAL: [.5, .7, .1], FRANCO: [.49, .4, .1]})
        self.assertEqual([row["trial_id"] for row in differences], ["trial-0", "trial-1"])
        self.assertEqual([row["correct_model"] for row in differences], ["franco", "original"])
        self.assertEqual(differences[0]["original_decision"], 1)
        self.assertEqual(summary["different_decisions"], 2)
        self.assertEqual(summary["original_only_correct"], 1)
        self.assertEqual(summary["franco_only_correct"], 1)


if __name__ == "__main__":
    unittest.main()
