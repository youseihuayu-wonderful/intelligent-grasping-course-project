"""Platform-specific wheel checks without loading neural weights or fitting models."""
import os
import unittest
from unittest import mock

from models.tabicl_v2 import config


class PlatformBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = config.load_plan()

    def preflight_with_build(self, system, version):
        installed_version = config.metadata.version
        original_digest = config.digest
        checkpoint = config.ROOT / self.plan["foundation_model"]["local_checkpoint"]

        def package_version(name):
            return version if name == "torch" else installed_version(name)

        def digest(path):
            if path == checkpoint:
                return self.plan["foundation_model"]["checkpoint_sha256"]
            return original_digest(path)

        fingerprint = {"size": self.plan["foundation_model"]["checkpoint_size_bytes"],
                       "mtime_ns": 0, "device": 0, "inode": 0}
        with (mock.patch.dict(os.environ),
              mock.patch.object(config.platform, "system", return_value=system),
              mock.patch.object(config.metadata, "version", side_effect=package_version),
              mock.patch.object(config, "checkpoint_fingerprint", return_value=fingerprint),
              mock.patch.object(config, "digest", side_effect=digest)):
            return config.preflight(self.plan)

    def test_locked_platform_builds_preserve_complete_version_evidence(self):
        version = self.plan["environment"]["torch_requirement"].removeprefix("==")
        for system, build in (("Darwin", version), ("Linux", version + "+cpu"),
                              ("Windows", version + "+cpu")):
            with self.subTest(system=system, build=build):
                data, evidence = self.preflight_with_build(system, build)
                self.assertEqual(evidence["versions"]["torch"], build)
                self.assertEqual(data["feature_names"], self.plan["data"]["features"])
                self.assertEqual(evidence["data_audit"]["sha256"], self.plan["data"]["sha256"])

    def test_cuda_or_unlocked_local_builds_are_rejected_before_use(self):
        version = self.plan["environment"]["torch_requirement"].removeprefix("==")
        for system, build in (("Linux", version + "+cu128"),
                              ("Windows", version + "+cu128"),
                              ("Linux", version + "+rocm6.4"),
                              ("Linux", version), ("Windows", version),
                              ("Darwin", version + "+cpu")):
            with self.subTest(system=system, build=build):
                with self.assertRaisesRegex(ValueError, "PyTorch build differs"):
                    self.preflight_with_build(system, build)


if __name__ == "__main__":
    unittest.main()
