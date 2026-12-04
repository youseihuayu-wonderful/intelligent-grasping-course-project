"""Consumer integrity tests using only synthetic bytes and local mock HTTP."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_lr_rf_models as materializer


def digest(content):
    return hashlib.sha256(content).hexdigest()


class Response(io.BytesIO):
    status = 200

    def __init__(self, content, url):
        super().__init__(content)
        self.url = url

    def geturl(self):
        return self.url


class BrokenResponse(Response):
    def read(self, size=-1):
        if self.tell():
            raise OSError("synthetic interrupted transfer")
        return super().read(min(size, 2))


@unittest.skipUnless(hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "Materialization requires POSIX directory descriptors")
class PrepareModelsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.checkout = self.root / "checkout"
        self.checkout.mkdir()
        (self.checkout / ".git").mkdir()
        self.cache = self.root / "cache"
        self.manifest_path = self.checkout / "assets.json"
        # Invalid source encoding and opaque binary bytes must never be imported
        # or interpreted as Python/pickle by asset preparation.
        self.contents = {"logistic_reference/model.joblib": b"\x00\xff\r\nopaque\x80bytes\x00",
                         "random_forest/source/baseline.py": b"\xff\x00not Python\r\n"}
        revision = "1" * 40
        self.manifest = {
            "schema_version": 1, "repository": materializer.REPOSITORY,
            "files": [{"path": path, "repository_path": "published/" + path,
                       "revision": revision, "sha256": digest(content), "bytes": len(content),
                       "url": f"https://raw.githubusercontent.com/{materializer.REPOSITORY}/"
                              f"{revision}/published/{path}"}
                      for path, content in self.contents.items()]}
        self.save_manifest()
        self.addCleanup(patch.stopall)
        patch.object(materializer, "ROOT", self.checkout).start()
        patch.object(materializer, "MANIFEST_PATH", self.manifest_path).start()

    def save_manifest(self, manifest=None):
        self.manifest_path.write_text(json.dumps(self.manifest if manifest is None else manifest),
                                      encoding="utf-8")

    def populate(self):
        for path, content in self.contents.items():
            destination = self.cache / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)

    def response(self, url):
        entry = next(entry for entry in self.manifest["files"] if entry["url"] == url)
        return Response(self.contents[entry["path"]], url)

    def assert_no_staged_files(self):
        self.assertEqual(list(self.cache.rglob(".prepare-*")), [])

    def test_raw_bytes_and_portable_integrity_survive_online_then_offline(self):
        with patch.object(materializer, "_open_url", side_effect=self.response) as fetch:
            result = materializer.prepare_models(self.cache)
        self.assertEqual(result["model_root"], str(self.cache))
        self.assertEqual(result["file_count"], len(self.contents))
        self.assertIs(result["model_artifacts_deserialized"], False)
        self.assertIs(result["inference_authorized_by_this_step"], False)
        self.assertEqual(result["files"],
                         [{"path": path, "sha256": digest(content), "bytes": len(content)}
                          for path, content in self.contents.items()])
        self.assertNotIn(str(self.root), json.dumps(result["files"]))
        for path, content in self.contents.items():
            self.assertEqual((self.cache / path).read_bytes(), content)
        self.assert_no_staged_files()
        with patch.object(materializer, "_open_url") as fetch:
            self.assertEqual(materializer.prepare_models(self.cache, offline=True), result)
            fetch.assert_not_called()

    def test_corrupt_existing_asset_is_unchanged_and_blocks_all_downloads(self):
        self.populate()
        first, second = self.contents
        (self.cache / first).unlink()
        for corruption in (b"truncated", b"x" * len(self.contents[second])):
            with self.subTest(corruption=corruption):
                (self.cache / second).write_bytes(corruption)
                with patch.object(materializer, "_open_url") as fetch:
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        materializer.prepare_models(self.cache)
                    fetch.assert_not_called()
                self.assertEqual((self.cache / second).read_bytes(), corruption)
                self.assertFalse((self.cache / first).exists())
        self.assert_no_staged_files()

    def test_offline_missing_asset_never_opens_network_or_creates_asset(self):
        with patch.object(materializer, "_open_url") as fetch:
            with self.assertRaisesRegex(ValueError, "Offline cache is missing"):
                materializer.prepare_models(self.cache, offline=True)
            fetch.assert_not_called()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_bad_downloads_leave_no_final_file_or_temporary_item(self):
        first = self.manifest["files"][0]
        good = self.contents[first["path"]]
        responses = [Response(good[:-1], first["url"]),
                     Response(good + b"extra", first["url"]),
                     Response(b"x" * len(good), first["url"]),
                     BrokenResponse(good, first["url"]),
                     Response(good, "https://example.invalid/redirected")]
        for response in responses:
            with self.subTest(response=response):
                with patch.object(materializer, "_open_url", return_value=response):
                    with self.assertRaises(ValueError):
                        materializer.prepare_models(self.cache)
                self.assertFalse((self.cache / first["path"]).exists())
                self.assert_no_staged_files()
        with patch.object(materializer, "_open_url", side_effect=self.response):
            self.assertEqual(materializer.prepare_models(self.cache)["file_count"], 2)

    def test_unsafe_manifest_paths_and_mutable_or_foreign_urls_fail_before_writes(self):
        mutations = [("path", "../escaped"), ("path", "/absolute"),
                     ("path", "random_forest/../../escaped"),
                     ("path", "random_forest\\escaped"),
                     ("repository_path", "../escaped"),
                     ("repository_path", "dir/%2e%2e/file"),
                     ("url", self.manifest["files"][0]["url"] + "?ref=main"),
                     ("url", "https://example.invalid/model.joblib"),
                     ("revision", "main"), ("sha256", "a" * 63),
                     ("bytes", True), ("bytes", 0)]
        for field, value in mutations:
            with self.subTest(field=field, value=value):
                manifest = copy.deepcopy(self.manifest)
                manifest["files"][0][field] = value
                self.save_manifest(manifest)
                with patch.object(materializer, "_open_url") as fetch:
                    with self.assertRaises(ValueError):
                        materializer.prepare_models(self.cache)
                    fetch.assert_not_called()
                self.assertFalse(self.cache.exists())
        manifest = copy.deepcopy(self.manifest)
        manifest["repository"] = "other/project"
        self.save_manifest(manifest)
        with self.assertRaises(ValueError):
            materializer.prepare_models(self.cache)
        self.assertFalse(self.cache.exists())

    def test_symlinked_asset_directory_and_file_cannot_escape_cache(self):
        outside = self.root / "outside"
        outside.mkdir()
        sentinel = outside / "model.joblib"
        sentinel.write_bytes(b"preserve outside evidence")
        self.cache.mkdir()
        link = self.cache / "logistic_reference"
        link.symlink_to(outside, target_is_directory=True)
        with patch.object(materializer, "_open_url") as fetch:
            with self.assertRaises(ValueError):
                materializer.prepare_models(self.cache)
            fetch.assert_not_called()
        link.unlink()
        link.mkdir()
        (link / "model.joblib").symlink_to(sentinel)
        with self.assertRaises(ValueError):
            materializer.prepare_models(self.cache)
        self.assertEqual(sentinel.read_bytes(), b"preserve outside evidence")
        self.assertEqual(list(outside.iterdir()), [sentinel])
        self.assert_no_staged_files()

    def test_non_dedicated_checkout_and_ancestor_caches_are_rejected(self):
        self.cache.mkdir()
        unrelated = self.cache / "unrelated-output.txt"
        unrelated.write_bytes(b"preserve me")
        other_checkout = self.root / "other-checkout"
        other_checkout.mkdir()
        (other_checkout / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
        for invalid in (self.cache, self.checkout, self.checkout / "new-cache", self.root,
                        other_checkout, other_checkout / "cache"):
            with self.subTest(cache=invalid), patch.object(materializer, "_open_url") as fetch:
                with self.assertRaises(ValueError):
                    materializer.prepare_models(invalid)
                fetch.assert_not_called()
        self.assertEqual(unrelated.read_bytes(), b"preserve me")
        self.assertFalse((self.checkout / "new-cache").exists())
        self.assertFalse((other_checkout / "cache").exists())

    def test_exclusive_publication_preserves_a_concurrently_created_bad_file(self):
        original_link = os.link
        incumbent = b"another writer's corrupt bytes"

        def race(source, destination, **kwargs):
            descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                 0o600, dir_fd=kwargs["dst_dir_fd"])
            with os.fdopen(descriptor, "wb") as output:
                output.write(incumbent)
            return original_link(source, destination, **kwargs)

        with patch.object(materializer, "_open_url", side_effect=self.response), \
                patch.object(materializer.os, "link", side_effect=race):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                materializer.prepare_models(self.cache)
        first = self.manifest["files"][0]["path"]
        self.assertEqual((self.cache / first).read_bytes(), incumbent)
        self.assert_no_staged_files()


if __name__ == "__main__":
    unittest.main()
