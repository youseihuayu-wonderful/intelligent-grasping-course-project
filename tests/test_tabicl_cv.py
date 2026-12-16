"""Synthetic file-ledger edge cases; these are not fitted experiment results."""
import copy
import json
from pathlib import Path
import platform
import tempfile
import unittest

from models.tabicl_v2.config import ROOT, candidates, digest, load_plan
from models.tabicl_v2.cv import evidence_paths, load_cv_run, seal_cv, summarize_cv
from models.tabicl_v2.train import run


class CVHandoffTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.plan = load_plan()
        self.parameters = candidates(self.plan)
        self.evidence = {
            "protocol_sha256": digest(ROOT / "protocols/tabicl_v2_comparison_v1.json"),
            "environment_lock_sha256": digest(ROOT / "environments/tabicl_v2/uv.lock"),
            "versions": {"python": platform.python_version()},
            "tabicl_source": {"revision": self.plan["foundation_model"]["source_revision"]},
            "source_hashes": {"models/tabicl_v2/cv.py": digest(ROOT / "models/tabicl_v2/cv.py")},
            "data_audit": {"sha256": self.plan["data"]["sha256"]},
            "platform": {"fixture": "unit-test hardware identity"},
            "thread_environment": self.plan["common_training"]["thread_environment"],
            "checkpoint": {"sha256": self.plan["foundation_model"]["checkpoint_sha256"],
                           "fingerprint": {"inode": 1}},
        }
        self.records = [{"kind": "fold", "status": "completed", "candidate_index": candidate,
                         "fold_index": fold, "parameters": parameters, "query_split": "train",
                         "log_loss": (candidate + 1) / 20 + fold / 100}
                        for candidate, parameters in enumerate(self.parameters) for fold in range(3)]
        self.results = summarize_cv(self.plan, self.records, 1.0)
        for relative in evidence_paths(self.plan):
            path = self.directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic ledger fixture\n")
        self.save("run_config.json", {"mode": "cv_only", "protocol": self.plan,
                  "candidates": self.parameters, "evidence": self.evidence,
                  "git": {"revision": "unit-test-source", "tracked_changes": False}})
        self.save("cv_results.json", self.results)
        smoke = {"kind": "smoke", "status": "completed"}
        self.save("smoke/result.json", smoke)
        self.save("smoke/execution.json", {"returncode": 0})
        jobs = ["smoke"]
        for record in self.records:
            relative = f"cv/candidate_{record['candidate_index']:02d}/fold_{record['fold_index']}"
            jobs.append(relative)
            self.save(relative + "/result.json", record)
            self.save(relative + "/execution.json", {"returncode": 0})
        self.status = {"status": "completed", "mode": "cv_only", "full_train_adaptations": 0,
                       "validation_inspections": [], "models": [], "completed_jobs": jobs,
                       "selected_candidate_index": self.results["selected_candidate_index"],
                       "fixed_candidate_index": self.results["fixed_candidate_index"],
                       "unique_fold_adaptations": 36, "smoke_result": smoke}
        self.reseal()

    def save(self, relative, value):
        (self.directory / relative).write_text(json.dumps(value, allow_nan=False))

    def reseal(self):
        (self.directory / "cv_evidence.json").unlink(missing_ok=True)
        self.status["cv_evidence_sha256"] = seal_cv(self.directory, self.plan)
        self.save("status.json", self.status)

    def test_complete_selection_can_be_reused_after_checkpoint_file_relocation(self):
        current = copy.deepcopy(self.evidence)
        current["checkpoint"]["fingerprint"] = {"inode": 999, "device": 2}
        results, provenance = load_cv_run(self.directory, self.plan, current)
        self.assertEqual(results["selected_candidate_index"], 0)
        self.assertEqual(results["fixed_candidate_index"], 1)
        self.assertEqual(results["unique_fold_adaptations"], 36)
        self.assertAlmostEqual(results["candidates"][0]["mean_cv_log_loss"], 0.06)
        self.assertEqual(provenance["cv_results_sha256"], digest(self.directory / "cv_results.json"))
        self.assertEqual(provenance["source_revision"], "unit-test-source")

    def test_refit_output_cannot_change_its_external_cv_source(self):
        original = {path.relative_to(self.directory): digest(path)
                    for path in self.directory.rglob("*") if path.is_file()}
        destinations = (self.directory, self.directory / "models",
                        self.directory / "nested" / "refit",
                        self.directory / ".." / self.directory.name / "models")
        for output in destinations:
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "source CV directory"):
                run(output, refit_from=self.directory)
        self.assertFalse((self.directory / "models").exists())
        self.assertEqual({path.relative_to(self.directory): digest(path)
                          for path in self.directory.rglob("*") if path.is_file()}, original)
        results, provenance = load_cv_run(self.directory, self.plan, self.evidence)
        self.assertEqual(results, self.results)
        self.assertEqual(provenance["cv_evidence_sha256"], self.status["cv_evidence_sha256"])

    def test_changed_source_environment_data_hardware_or_checkpoint_cannot_reuse_cv(self):
        for key in ("source_hashes", "versions", "data_audit", "platform", "thread_environment", "checkpoint"):
            current = copy.deepcopy(self.evidence)
            current[key] = {"sha256": "changed"} if key == "checkpoint" else {"changed": True}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "differs"):
                load_cv_run(self.directory, self.plan, current)

    def test_failed_or_validation_inspected_runs_are_rejected(self):
        for change in ({"status": "failed"}, {"mode": "comparison"}, {"full_train_adaptations": 1},
                       {"validation_inspections": [{"rows": 640}]}, {"models": [{"model_id": "already-refitted"}]}):
            self.save("status.json", {**self.status, **change})
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "completed CV-only"):
                load_cv_run(self.directory, self.plan, self.evidence)

    def test_changed_or_missing_prediction_artifacts_fail_before_refitting(self):
        path = self.directory / "cv/candidate_00/fold_0/predictions.csv"
        path.write_text("changed predictions\n")
        with self.assertRaisesRegex(ValueError, "artifact identity mismatch"):
            load_cv_run(self.directory, self.plan, self.evidence)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            load_cv_run(self.directory, self.plan, self.evidence)

    def test_partial_fold_records_are_not_promoted_even_with_fresh_hashes(self):
        self.results["folds"].pop()
        self.save("cv_results.json", self.results)
        self.reseal()
        with self.assertRaises(ValueError):
            load_cv_run(self.directory, self.plan, self.evidence)

    def test_selected_index_is_recomputed_instead_of_trusted_from_metadata(self):
        self.results["selected_candidate_index"] = 11
        self.status["selected_candidate_index"] = 11
        self.save("cv_results.json", self.results)
        self.reseal()
        with self.assertRaisesRegex(ValueError, "selection or summaries"):
            load_cv_run(self.directory, self.plan, self.evidence)

    def test_aggregate_scores_must_match_individual_worker_results(self):
        self.records[0]["log_loss"] += 0.01
        self.save("cv_results.json", summarize_cv(self.plan, self.records, 1.0))
        self.reseal()
        with self.assertRaisesRegex(ValueError, "aggregate differs"):
            load_cv_run(self.directory, self.plan, self.evidence)

    def test_unregistered_manifest_paths_are_rejected_before_opening_them(self):
        manifest = json.loads((self.directory / "cv_evidence.json").read_text())
        manifest["sha256"]["../outside.csv"] = "0" * 64
        self.save("cv_evidence.json", manifest)
        self.save("status.json", {**self.status, "cv_evidence_sha256": digest(self.directory / "cv_evidence.json")})
        with self.assertRaisesRegex(ValueError, "every registered"):
            load_cv_run(self.directory, self.plan, self.evidence)


if __name__ == "__main__":
    unittest.main()
