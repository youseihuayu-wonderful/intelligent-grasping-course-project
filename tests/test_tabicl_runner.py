"""Deterministic selection, frozen smoke boundaries, and safe runner entry points."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from data_access import load_development_data
from models.tabicl_v2.config import ROOT, candidates, load_plan, select_candidate, smoke_indices, subset
from models.tabicl_v2.train import check_job_mode, main, prepare_output, run


class CandidateSelectionTests(unittest.TestCase):
    @staticmethod
    def records(losses):
        return [{"candidate_index": candidate, "fold_index": fold, "status": "completed", "log_loss": loss}
                for candidate, values in enumerate(losses) for fold, loss in enumerate(values)]

    def test_parameter_names_are_sorted_and_rightmost_values_change_fastest(self):
        plan = {"routes": [{"model_id": "tabicl_v2_tuned", "parameter_grid": {"z": [3, 2], "a": [8, 4]}}]}
        self.assertEqual(candidates(plan), [{"a": 8, "z": 3}, {"a": 8, "z": 2},
                                            {"a": 4, "z": 3}, {"a": 4, "z": 2}])

    def test_selection_uses_all_folds_and_exact_ties_use_candidate_index(self):
        records = self.records([[0.125, 0.5, 0.875], [0.5, 0.5, 0.5]])
        selected, summaries = select_candidate(records[::-1], expected_candidates=2, folds=3)
        self.assertEqual(selected, 0)
        self.assertEqual([item["mean_cv_log_loss"] for item in summaries], [0.5, 0.5])
        self.assertEqual(summaries[0]["fold_log_losses"], [0.125, 0.5, 0.875])
        records[-1]["log_loss"] = 0.25
        selected, _ = select_candidate(records, expected_candidates=2, folds=3)
        self.assertEqual(selected, 1)

    def test_incomplete_duplicate_failed_and_nonfinite_folds_cannot_select_a_model(self):
        records = self.records([[0.2, 0.3, 0.4], [0.1, 0.2, 0.3]])
        invalid = [records[:-1], records + [records[0]], records[:-1] + [records[0]]]
        for value in (float("nan"), float("inf"), -0.1, True):
            invalid.append([{**row, "log_loss": value} if index == 0 else row
                            for index, row in enumerate(records)])
        invalid.append([{**row, "status": "failed"} if index == 0 else row
                        for index, row in enumerate(records)])
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                select_candidate(values, expected_candidates=2, folds=3)


class FrozenSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_plan()
        cls.data = load_development_data()

    def test_fixture_keeps_complete_fit_groups_and_only_held_out_train_queries(self):
        context_indices, query_indices = smoke_indices(self.plan, self.data)
        context = subset(self.data["train"], context_indices)
        query = subset(self.data["train"], query_indices)
        fit, held = self.data["cv"][0]
        self.assertTrue(set(context_indices) <= set(fit))
        self.assertTrue(set(query_indices) <= set(held))
        self.assertEqual(context_indices, sorted(context_indices))
        self.assertEqual(query_indices, sorted(query_indices))
        for index in query_indices:
            family = self.data["train"]["X"][index]["target"]
            self.assertEqual(index, min(int(i) for i in held if self.data["train"]["X"][i]["target"] == family))
        self.assertFalse(set(context["groups"]) & set(query["groups"]))
        self.assertEqual(len(context["X"]), 320)
        self.assertEqual(len(set(context["groups"])), 20)
        self.assertEqual(len(query["X"]), 5)
        self.assertEqual(len({row["target"] for row in query["X"]}), 5)
        for group in set(context["groups"]):
            self.assertEqual(np.count_nonzero(context["groups"] == group),
                             np.count_nonzero(self.data["train"]["groups"] == group))
        for indices, partition in ((context_indices, context), (query_indices, query)):
            for position, original in enumerate(indices):
                self.assertIs(partition["X"][position], self.data["train"]["X"][original])
                self.assertEqual(partition["metadata"][position], self.data["train"]["metadata"][original])
                self.assertEqual(partition["metadata"][position]["split"], "train")

    def test_fixture_membership_does_not_consult_outcomes(self):
        different = {**self.data, "train": {**self.data["train"], "y": 1 - self.data["train"]["y"]}}
        self.assertEqual(smoke_indices(self.plan, self.data), smoke_indices(self.plan, different))


class RunnerBoundaryTests(unittest.TestCase):
    def test_new_outputs_are_exclusive_and_source_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "new-run"
            output = prepare_output(path)
            evidence = output / "evidence.json"
            evidence.write_text("original evidence")
            with self.assertRaises((ValueError, FileExistsError)):
                prepare_output(path)
            self.assertEqual(evidence.read_text(), "original evidence")
        with tempfile.TemporaryDirectory(prefix="output-boundary-", dir=ROOT / "models") as temporary:
            path = Path(temporary) / "run"
            with self.assertRaises(ValueError):
                prepare_output(path)
            self.assertFalse(path.exists())

    def test_invalid_cli_combinations_fail_before_fitting_or_output_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "run"
            cases = ([], ["--smoke"], ["--cv-only"], ["--refit-from", str(path)],
                     ["--validate-only", "--smoke"], ["--smoke", "--cv-only"],
                     ["--cv-only", "--refit-from", str(path)], ["--validate-only", "--cv-only"],
                     ["--validate-only", "--output", str(path)])
            for arguments in cases:
                with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    main(arguments)
                self.assertEqual(caught.exception.code, 2)
            self.assertFalse(path.exists())

    def test_phase_guards_block_validation_or_duplicate_search_jobs(self):
        for mode, kind in (("cv_only", "refit"), ("smoke", "fold"), ("smoke", "refit"),
                           ("refit", "fold"), ("refit", "smoke")):
            with self.subTest(mode=mode, kind=kind), self.assertRaises(ValueError):
                check_job_mode(mode, kind)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            for options in ({"smoke": True, "cv_only": True},
                            {"cv_only": True, "refit_from": Path(temporary)}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    run(output, **options)
            self.assertFalse(output.exists())

    def test_worker_network_guard_blocks_dns_and_socket_connections(self):
        code = """
import json, socket, sys
from models.tabicl_v2.worker import _deny_network
sys.addaudithook(_deny_network)
blocked = []
def connect():
    with socket.socket() as stream:
        stream.connect(('127.0.0.1', 1))
for name, operation in [('dns', lambda: socket.getaddrinfo('localhost', 80)), ('connection', connect)]:
    try:
        operation()
    except RuntimeError as error:
        if 'Network connections are disabled' not in str(error):
            raise
        blocked.append(name)
print(json.dumps(blocked))
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                                text=True, check=True, timeout=5)
        self.assertEqual(json.loads(result.stdout), ["dns", "connection"])


if __name__ == "__main__":
    unittest.main()
