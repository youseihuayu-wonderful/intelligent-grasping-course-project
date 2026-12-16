"""Fast real-process coverage for resource supervision and failure evidence."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

try:
    import psutil
except ImportError as error:
    raise unittest.SkipTest("Resource supervision requires the isolated TabICL environment") from error

from models.tabicl_v2.execution import ExecutionError, run_bounded


ROOT = Path(__file__).resolve().parents[1]


class TabiclExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.log_path = self.directory / "worker.log"
        self.addCleanup(self.cleanup_recorded_processes)

    def cleanup_recorded_processes(self):
        """Keep a failing cleanup assertion from leaking its test fixture."""
        if not self.log_path.exists():
            return
        processes = []
        for line in self.log_path.read_text().splitlines():
            if not line.startswith("pids "):
                continue
            for value in line.split()[1:]:
                try:
                    process = psutil.Process(int(value))
                    process.kill()
                    processes.append(process)
                except psutil.NoSuchProcess:
                    pass
        if processes:
            psutil.wait_procs(processes, timeout=0.2)

    def run_worker(self, code, *, timeout=3.0, rss_limit=256 * 1024 * 1024):
        return run_bounded(
            [sys.executable, "-u", "-c", code],
            cwd=self.directory, env=dict(os.environ), log_path=self.log_path,
            timeout_seconds=timeout, rss_limit_bytes=rss_limit,
        )

    def assert_evidence(self, evidence):
        self.assertIn("returncode", evidence)
        self.assertGreaterEqual(evidence["elapsed_seconds"], 0)
        self.assertGreaterEqual(evidence["peak_rss_bytes"], 0)
        self.assertGreater(evidence["rss_sampling_interval_seconds"], 0)
        # Parent reports must be able to persist both successful and failed runs.
        json.dumps(evidence, allow_nan=False)

    def assert_logged_processes_stopped(self):
        records = [line.split() for line in self.log_path.read_text().splitlines()
                   if line.startswith("pids ")]
        self.assertTrue(records, "Worker must expose the real PIDs being checked")
        for record in records:
            root_pid, *children = map(int, record[1:])
            self.assertFalse(psutil.pid_exists(root_pid), "Direct worker was not reaped")
            for pid in children:
                try:
                    process = psutil.Process(pid)
                    self.assertEqual(
                        process.status(), psutil.STATUS_ZOMBIE,
                        f"Descendant {pid} is still running",
                    )
                except psutil.NoSuchProcess:
                    pass
                # Non-child zombies can only be reaped by their OS adopter.

    @staticmethod
    def tree_code(*, allocate=False, exit_code=None, interrupt=None):
        child = (
            "import signal,time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "time.sleep(0.1); "
            + ("payload = bytearray(80 * 1024 * 1024); " if allocate else "")
            + "time.sleep(30)"
        )
        code = (
            "import os,signal,subprocess,sys,time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"child = subprocess.Popen([sys.executable, '-u', '-c', {child!r}])\n"
            "print('pids', os.getpid(), child.pid, flush=True)\n"
        )
        if exit_code is not None:
            return code + f"sys.exit({exit_code})\n"
        if interrupt is not None:
            code += f"time.sleep(0.1)\nos.kill(os.getppid(), {interrupt})\n"
        return code + "child.wait()\n"

    def test_success_combines_logs_and_preserves_environment_cwd_and_literal_args(self):
        literal = "$(touch forbidden); not a shell command"
        env = dict(os.environ, TABICL_EXECUTION_TEST="explicit environment")
        code = (
            "import os,sys; print(os.getcwd()); "
            "print(os.environ['TABICL_EXECUTION_TEST']); "
            "print(sys.argv[1]); print('stderr evidence', file=sys.stderr)"
        )
        evidence = run_bounded(
            [sys.executable, "-u", "-c", code, literal],
            cwd=self.directory, env=env, log_path=self.log_path,
            timeout_seconds=3, rss_limit_bytes=256 * 1024 * 1024,
        )
        self.assert_evidence(evidence)
        self.assertEqual(evidence["returncode"], 0)
        self.assertNotIn("reason", evidence)
        text = self.log_path.read_text()
        self.assertIn(str(self.directory.resolve()), text)
        self.assertIn("explicit environment", text)
        self.assertIn(literal, text)
        self.assertIn("stderr evidence", text)
        self.assertFalse((self.directory / "forbidden").exists())

    def test_nonzero_exit_retains_stderr_and_return_code(self):
        with self.assertRaises(ExecutionError) as caught:
            self.run_worker("import sys; print('failure detail', file=sys.stderr); sys.exit(23)")
        self.assert_evidence(caught.exception.evidence)
        self.assertEqual(caught.exception.evidence["reason"], "nonzero_exit")
        self.assertEqual(caught.exception.evidence["returncode"], 23)
        self.assertIn("failure detail", self.log_path.read_text())

    def test_existing_log_is_not_overwritten_and_worker_is_not_started(self):
        self.log_path.write_bytes(b"previous evidence\n")
        with self.assertRaises(ExecutionError) as caught:
            self.run_worker("from pathlib import Path; Path('started').touch()")
        self.assertEqual(caught.exception.evidence["reason"], "log_error")
        self.assertEqual(caught.exception.evidence["exception_type"], "FileExistsError")
        self.assertIsNone(caught.exception.evidence["returncode"])
        self.assertEqual(self.log_path.read_bytes(), b"previous evidence\n")
        self.assertFalse((self.directory / "started").exists())

    def test_launch_failure_preserves_evidence_and_exclusive_log(self):
        with self.assertRaises(ExecutionError) as caught:
            run_bounded(
                [str(self.directory / "no-such-executable")], cwd=self.directory,
                env=dict(os.environ), log_path=self.log_path,
                timeout_seconds=3, rss_limit_bytes=256 * 1024 * 1024,
            )
        self.assert_evidence(caught.exception.evidence)
        self.assertEqual(caught.exception.evidence["reason"], "launch_error")
        self.assertEqual(caught.exception.evidence["exception_type"], "FileNotFoundError")
        self.assertIsNone(caught.exception.evidence["returncode"])
        self.assertTrue(self.log_path.exists())

    def test_timeout_kills_stubborn_descendants_and_reaps_worker(self):
        with self.assertRaises(ExecutionError) as caught:
            self.run_worker(self.tree_code(), timeout=0.6)
        evidence = caught.exception.evidence
        self.assert_evidence(evidence)
        self.assertEqual(evidence["reason"], "timeout")
        self.assertGreaterEqual(evidence["elapsed_seconds"], 0.6)
        self.assertIsNotNone(evidence["returncode"])
        self.assertNotIn("cleanup_errors", evidence)
        self.assert_logged_processes_stopped()

    def test_descendant_memory_counts_towards_cap_and_is_cleaned_up(self):
        cap = 64 * 1024 * 1024
        with self.assertRaises(ExecutionError) as caught:
            self.run_worker(self.tree_code(allocate=True), rss_limit=cap)
        evidence = caught.exception.evidence
        self.assert_evidence(evidence)
        self.assertEqual(evidence["reason"], "rss_limit")
        self.assertGreater(evidence["peak_rss_bytes"], cap)
        self.assertNotIn("cleanup_errors", evidence)
        self.assert_logged_processes_stopped()

    @unittest.skipUnless(os.name == "posix", "POSIX process-group containment")
    def test_failure_cleans_descendant_even_when_leader_exits_between_samples(self):
        with self.assertRaises(ExecutionError) as caught:
            self.run_worker(self.tree_code(exit_code=7))
        self.assertEqual(caught.exception.evidence["reason"], "nonzero_exit")
        self.assertEqual(caught.exception.evidence["returncode"], 7)
        self.assert_logged_processes_stopped()

    @unittest.skipUnless(os.name == "posix", "POSIX process-group containment")
    def test_successful_leader_cannot_leave_a_silent_background_worker(self):
        with self.assertRaises(ExecutionError) as caught:
            self.run_worker(self.tree_code(exit_code=0))
        self.assertEqual(caught.exception.evidence["reason"], "descendants_alive")
        self.assert_logged_processes_stopped()

    @unittest.skipUnless(os.name == "posix", "POSIX signal delivery")
    def test_interruption_cleans_tree_and_restores_signal_handler(self):
        # Isolate signal delivery from the unittest runner itself. No timers,
        # threads or helper services survive the subprocess invoking the API.
        code = (
            "import json,os,signal,sys\n"
            "from pathlib import Path\n"
            "from models.tabicl_v2.execution import ExecutionError,run_bounded\n"
            "old = signal.getsignal(signal.SIGTERM)\n"
            "try:\n"
            f" run_bounded([sys.executable, '-u', '-c', {self.tree_code(interrupt=signal.SIGTERM)!r}], "
            "cwd=Path.cwd(), env=dict(os.environ), log_path=Path('worker.log'), "
            "timeout_seconds=3, rss_limit_bytes=256*1024*1024)\n"
            "except ExecutionError as error:\n"
            " print(json.dumps({'evidence': error.evidence, "
            "'restored': signal.getsignal(signal.SIGTERM) == old}))\n"
            "else:\n"
            " raise RuntimeError('Interruption was silently accepted')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(
            [sys.executable, "-u", "-c", code], cwd=self.directory, env=env,
            capture_output=True, text=True, timeout=5, check=True,
        )
        record = json.loads(completed.stdout)
        self.assertTrue(record["restored"])
        self.assert_evidence(record["evidence"])
        self.assertEqual(record["evidence"]["reason"], "interrupted")
        self.assertIn(signal.SIGTERM, record["evidence"]["interrupted_signals"])
        self.assertNotIn("cleanup_errors", record["evidence"])
        self.assert_logged_processes_stopped()


if __name__ == "__main__":
    unittest.main()
