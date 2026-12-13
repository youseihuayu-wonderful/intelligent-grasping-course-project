"""Bounded worker execution with exclusive logs and sampled process-tree RSS.

RSS is observed every 50 ms, not constrained by an OS memory limit: short peaks,
shared-page double counting, and descendants that detach between samples are
possible. The worker must also check its OS peak RSS when available. POSIX
workers receive a private session/process group, allowing cleanup even when the
leader exits before its descendants are sampled. Other platforms use psutil's
observed process tree; this is not equivalent to Windows Job Object containment.
Only our direct child can be reaped portably; orphaned descendants are left to
the OS reaper after termination. SIGKILL, machine failure, and deliberately
escaped/unobserved descendants cannot be contained by this portable supervisor.
"""

from __future__ import annotations

from itertools import chain
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

import psutil


_RSS_SAMPLING_INTERVAL_SECONDS = 0.05
_CLEANUP_GRACE_SECONDS = 0.2


class ExecutionError(RuntimeError):
    """A failed worker, with JSON-compatible execution evidence preserved."""

    def __init__(self, message: str, evidence: dict):
        super().__init__(message)
        self.evidence = evidence


class _Interrupted(BaseException):
    def __init__(self, signum: int):
        self.signum = signum


def _alive(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _discover(root: psutil.Process | None, tracked: dict) -> None:
    if root is None:
        return
    try:
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for child in children:
        tracked[child.pid] = child


def _discover_group(leader_pid: int, tracked: dict) -> None:
    """Recover an orphaned process group only when its leader has exited."""
    try:
        os.killpg(leader_pid, 0)
    except ProcessLookupError:
        return
    for member in psutil.process_iter():
        try:
            if member.pid != leader_pid and os.getpgid(member.pid) == leader_pid:
                tracked[member.pid] = member
        except (psutil.NoSuchProcess, ProcessLookupError):
            pass


def _sample_rss(root: psutil.Process | None, tracked: dict) -> int:
    _discover(root, tracked)
    total = 0
    for process in chain((root,) if root is not None else (), tracked.values()):
        try:
            # is_running also protects against a PID reused after a child exits.
            if process.is_running():
                total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def _stop_tree(process: subprocess.Popen, root: psutil.Process | None,
               tracked: dict) -> list[str]:
    """Attempt every cleanup stage even if one stage reports an OS error."""
    errors = []

    def attempt(operation):
        try:
            return operation()
        except (psutil.NoSuchProcess, ProcessLookupError):
            return None
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            return None

    attempt(lambda: _discover(root, tracked))
    if os.name == "posix" and process.poll() is not None:
        attempt(lambda: _discover_group(process.pid, tracked))
    children = list(tracked.values())
    # Give a cooperative worker the opportunity to wait/reap its own children.
    for child in children:
        attempt(child.terminate)
    if children:
        attempt(lambda: psutil.wait_procs(children, timeout=_CLEANUP_GRACE_SECONDS))

    if os.name == "posix":
        attempt(lambda: os.killpg(process.pid, signal.SIGTERM))
    elif process.poll() is None:
        attempt(process.terminate)

    # Discover once more before escalation, including any late-spawned children.
    attempt(lambda: _discover(root, tracked))
    children = list(tracked.values())
    for child in children:
        attempt(child.kill)
    if children:
        attempt(lambda: psutil.wait_procs(children, timeout=_CLEANUP_GRACE_SECONDS))
    # A bounded wait lets the leader reap killed descendants before it is killed.
    try:
        process.wait(timeout=_CLEANUP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    if os.name == "posix":
        attempt(lambda: os.killpg(process.pid, signal.SIGKILL))
    if process.poll() is None:
        attempt(process.kill)
    attempt(lambda: process.wait(timeout=1.0))
    if os.name == "posix":
        attempt(lambda: _discover_group(process.pid, tracked))
    children = list(tracked.values())
    if children:
        attempt(lambda: psutil.wait_procs(children, timeout=_CLEANUP_GRACE_SECONDS))
    for child in children:
        if attempt(lambda child=child: _alive(child)):
            errors.append(f"Descendant {child.pid} survived termination")
    return errors


def run_bounded(command: list[str], *, cwd: Path, env: dict[str, str],
                log_path: Path, timeout_seconds: float,
                rss_limit_bytes: int) -> dict:
    """Run without a shell; raise ExecutionError for every unsuccessful outcome.

    The RSS cap applies to the sum of observed worker/descendant RSS, and is not
    an OS-hard peak-memory guarantee. Elapsed time includes startup and cleanup;
    bounded cleanup can extend beyond the worker's wall deadline. Logs are
    exclusively created and combine stdout/stderr without buffering in memory.
    Main-thread calls temporarily handle SIGINT/SIGTERM/SIGHUP so interruption
    terminates workers before raising. Non-main-thread calls cannot install
    Python signal handlers; the caller must manage process-wide interruption.
    """
    started = time.monotonic()
    evidence = {
        "returncode": None,
        "elapsed_seconds": 0.0,
        "peak_rss_bytes": 0,
        "rss_sampling_interval_seconds": _RSS_SAMPLING_INTERVAL_SECONDS,
    }
    process = None
    root = None
    tracked = {}
    log = None
    failure = None
    cause = None
    phase = "invalid_arguments"
    old_handlers = {}
    interrupted_signals = []
    cleaning_up = False

    def interrupted(signum, frame):
        interrupted_signals.append(signum)
        # Do not interrupt Popen before it hands us the child handle: cleanup
        # would otherwise have no reliable PID. Deliver immediately afterwards.
        if not cleaning_up and phase != "launch_error":
            raise _Interrupted(signum)

    try:
        if (not isinstance(command, list) or not command
                or any(not isinstance(arg, str) for arg in command)):
            raise ValueError("command must be a nonempty list of strings")
        if (isinstance(timeout_seconds, bool)
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("timeout_seconds must be finite and positive")
        if (isinstance(rss_limit_bytes, bool)
                or not isinstance(rss_limit_bytes, int) or rss_limit_bytes <= 0):
            raise ValueError("rss_limit_bytes must be a positive integer")
        deadline = started + timeout_seconds
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGHUP"):
                signum = getattr(signal, name, None)
                if signum is not None:
                    old_handlers[signum] = signal.getsignal(signum)
                    signal.signal(signum, interrupted)
        phase = "log_error"
        log = Path(log_path).open("xb")
        phase = "launch_error"
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, shell=False,
            start_new_session=(os.name == "posix"),
        )
        phase = "monitor_error"
        if interrupted_signals:
            raise _Interrupted(interrupted_signals[0])
        try:
            root = psutil.Process(process.pid)
        except psutil.NoSuchProcess:
            # A genuine short-lived exit is normal; a still-running worker is not.
            if process.poll() is None:
                raise
        while True:
            evidence["peak_rss_bytes"] = max(
                evidence["peak_rss_bytes"], _sample_rss(root, tracked))
            if evidence["peak_rss_bytes"] > rss_limit_bytes:
                failure = "rss_limit"
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failure = "timeout"
                break
            if process.poll() is not None:
                break
            try:
                process.wait(timeout=min(_RSS_SAMPLING_INTERVAL_SECONDS, remaining))
            except subprocess.TimeoutExpired:
                continue
            # Sample surviving descendants and apply the deadline before accepting
            # even a zero exit status. Do not lose evidence at a fast exit race.
        if failure is None:
            if process.returncode != 0:
                failure = "nonzero_exit"
            elif any(_alive(child) for child in tracked.values()):
                failure = "descendants_alive"
            elif os.name == "posix":
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    pass
                else:
                    failure = "descendants_alive"
    except BaseException as exc:
        cause = exc
        failure = ("interrupted" if isinstance(exc, (_Interrupted, KeyboardInterrupt, SystemExit))
                   else phase)
        evidence["exception_type"] = type(exc).__name__
        evidence["error"] = str(exc)
    finally:
        cleaning_up = True
        try:
            if process is not None:
                cleanup_errors = _stop_tree(process, root, tracked)
                evidence["returncode"] = process.returncode
                if cleanup_errors:
                    evidence["cleanup_errors"] = cleanup_errors
                    failure = failure or "cleanup_error"
            if log is not None:
                try:
                    log.close()
                except OSError as exc:
                    evidence["log_error"] = str(exc)
                    failure = failure or "log_error"
        finally:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)
            evidence["elapsed_seconds"] = time.monotonic() - started
    if interrupted_signals:
        evidence["interrupted_signals"] = interrupted_signals
        failure = failure or "interrupted"
    if failure is not None:
        evidence["reason"] = failure
        raise ExecutionError(f"Worker execution failed: {failure}", evidence) from cause
    return evidence
