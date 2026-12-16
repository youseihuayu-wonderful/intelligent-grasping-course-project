"""Platform-specific wheel checks without loading neural weights or fitting models."""
import unittest

from models.tabicl_v2 import config


class PlatformBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = config.load_plan()

    def test_locked_platform_builds_are_accepted(self):
        version = self.plan["environment"]["torch_requirement"].removeprefix("==")
        for system, build in (("Darwin", version), ("Linux", version + "+cpu"),
                              ("Windows", version + "+cpu")):
            with self.subTest(system=system, build=build):
                config._validate_torch_build(build, self.plan["environment"]["torch_requirement"], system)

    def test_cuda_or_unlocked_local_builds_are_rejected_before_use(self):
        version = self.plan["environment"]["torch_requirement"].removeprefix("==")
        for system, build in (("Linux", version + "+cu128"),
                              ("Windows", version + "+cu128"),
                              ("Linux", version + "+rocm6.4"),
                              ("Linux", version), ("Windows", version),
                              ("Darwin", version + "+cpu")):
            with self.subTest(system=system, build=build):
                with self.assertRaisesRegex(ValueError, "PyTorch build differs"):
                    config._validate_torch_build(build, self.plan["environment"]["torch_requirement"], system)


if __name__ == "__main__":
    unittest.main()
