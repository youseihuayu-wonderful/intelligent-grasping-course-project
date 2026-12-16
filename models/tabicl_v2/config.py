"""Frozen TabICLv2 configuration and development-only input contracts."""
from __future__ import annotations

import hashlib
from importlib import metadata
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "protocols/tabicl_v2_comparison_v1.json"
PLAN_SHA256 = "82d331d7d167d6d0697080122ed32de3f428a210e108b2448a6649ed945413b4"
LOCK_SHA256 = "6a92a9d62ec5a93fd00be8d58bf37219ade6d36ec9c91aeae4d71fe8d9571f6f"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_plan() -> dict:
    content = PLAN_PATH.read_bytes()
    if hashlib.sha256(content).hexdigest() != PLAN_SHA256:
        raise ValueError("TabICL protocol differs from the registered v1 plan")
    return json.loads(content)


def configure_environment(plan: dict) -> None:
    """Call before importing numerical libraries, including in subprocesses."""
    os.environ.update(plan["common_training"]["thread_environment"])
    os.environ["HF_HUB_OFFLINE"] = "1"


def candidates(plan: dict) -> list[dict]:
    route = next(route for route in plan["routes"] if route["model_id"] == "tabicl_v2_tuned")
    grid = route["parameter_grid"]
    names = sorted(grid)
    return [dict(zip(names, values, strict=True))
            for values in itertools.product(*(grid[name] for name in names))]


def source_files() -> list[str]:
    helpers = ["models/__init__.py", "baseline.py", "data_access.py", "evaluate_models.py",
               "evaluation_statistics.py", "evaluation_submission.py", "evaluation_uncertainty.py",
               "pyproject.toml", "uv.lock",
               "protocols/tabicl_v2_comparison_v1.json", "environments/tabicl_v2/pyproject.toml",
               "environments/tabicl_v2/uv.lock"]
    return helpers + [path.relative_to(ROOT).as_posix()
                      for path in sorted((ROOT / "models/tabicl_v2").glob("*.py"))]


def source_state() -> dict:
    """Require committed source for actual fits, not for read-only preflight."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Commit tracked changes before fitting so the recorded revision is exact")
    git("ls-files", "--error-unmatch", "--", *source_files())
    return {"revision": git("rev-parse", "HEAD"), "tracked_changes": False}


def checkpoint_fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino}


def _validate_torch_build(version: str, requirement: str, system: str) -> None:
    """Require the exact platform wheel build without inspecting the host."""
    expected = requirement.removeprefix("==")
    if system in ("Linux", "Windows"):
        expected += "+cpu"
    if version != expected:
        raise ValueError(f"PyTorch build differs from the locked platform requirement: {expected}")


def preflight(plan: dict) -> tuple[dict, dict]:
    """Verify environment/checkpoint/data identities without fitting or predicting."""
    configure_environment(plan)
    names = (*plan["environment"]["shared_core_versions"], "tabicl", "torch",
             "psutil", "huggingface-hub", "einops")
    versions = {name: metadata.version(name) for name in names}
    versions["python"] = platform.python_version()
    if platform.python_version_tuple()[:2] != ("3", "12"):
        raise ValueError("Use the isolated Python 3.12 TabICL environment")
    for name, expected in plan["environment"]["shared_core_versions"].items():
        if versions[name] != expected:
            raise ValueError(f"Shared package version differs: {name}")
    if versions["tabicl"] != plan["foundation_model"]["package_version"]:
        raise ValueError("TabICL version differs from the protocol")
    _validate_torch_build(versions["torch"], plan["environment"]["torch_requirement"], platform.system())
    origin = json.loads(metadata.distribution("tabicl").read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != plan["foundation_model"]["source_revision"]:
        raise ValueError("TabICL must come from the pinned upstream source revision")
    expected_files = {plan["environment"]["lock"]: LOCK_SHA256,
                      "pyproject.toml": plan["environment"]["shared_manifest_sha256"],
                      "uv.lock": plan["environment"]["shared_lock_sha256"]}
    for relative, expected in expected_files.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Dependency file differs from the registered environment: {relative}")
    checkpoint = ROOT / plan["foundation_model"]["local_checkpoint"]
    fingerprint = checkpoint_fingerprint(checkpoint)
    if fingerprint["size"] != plan["foundation_model"]["checkpoint_size_bytes"]:
        raise ValueError("Checkpoint size differs from the pinned artifact")
    checkpoint_hash = digest(checkpoint)
    if checkpoint_hash != plan["foundation_model"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from the pinned artifact")
    from data_access import load_development_data
    import psutil

    hardware = {"system": platform.system(), "release": platform.release(),
                "machine": platform.machine(), "processor": platform.processor() or None,
                "physical_cpus": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
                "physical_memory_bytes": psutil.virtual_memory().total}
    if platform.system() == "Darwin":
        hardware["processor"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    data = load_development_data()
    if data["audit"]["sha256"] != plan["data"]["sha256"]:
        raise ValueError("Frozen data or fold hashes differ from the protocol")
    if data["feature_names"] != plan["data"]["features"]:
        raise ValueError("Raw feature contract differs from the shared loader")
    return data, {
        "protocol_sha256": PLAN_SHA256,
        "environment_lock_sha256": LOCK_SHA256,
        "versions": versions,
        "tabicl_source": origin,
        "checkpoint": {"path": plan["foundation_model"]["local_checkpoint"],
                       "sha256": checkpoint_hash, "fingerprint": fingerprint},
        "source_hashes": {relative: digest(ROOT / relative) for relative in source_files()},
        "data_audit": data["audit"],
        "platform": hardware,
        "thread_environment": {name: os.environ[name] for name in plan["common_training"]["thread_environment"]},
    }


def check_run_inputs(evidence: dict, *, rehash_checkpoint: bool = False) -> None:
    """Detect source/weight changes across jobs; hash large weights once at each run boundary."""
    for relative, expected in evidence["source_hashes"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source or dependency changed during the run: {relative}")
    checkpoint = ROOT / evidence["checkpoint"]["path"]
    if checkpoint_fingerprint(checkpoint) != evidence["checkpoint"]["fingerprint"]:
        raise RuntimeError("Checkpoint changed during the run")
    if rehash_checkpoint and digest(checkpoint) != evidence["checkpoint"]["sha256"]:
        raise RuntimeError("Checkpoint bytes changed during the run")


def subset(partition: dict, indices) -> dict:
    """Subset rows without copying their immutable input/metadata dictionaries."""
    return {"X": [partition["X"][i] for i in indices],
            "y": partition["y"][indices], "groups": partition["groups"][indices],
            "metadata": [partition["metadata"][i] for i in indices]}


def smoke_indices(plan: dict, data: dict) -> tuple[list[int], list[int]]:
    """Select the preregistered TRAIN fixture without looking at labels."""
    train = data["train"]
    fit, held = data["cv"][plan["future_smoke"]["cv_fold_index"]]
    families = sorted({row["target"] for row in train["X"]})
    context_groups = set()
    for family in families:
        groups = sorted({str(train["groups"][i]) for i in fit if train["X"][i]["target"] == family})
        context_groups.update(groups[:4])
    context = [int(i) for i in sorted(fit) if str(train["groups"][i]) in context_groups]
    held_in_loader_order = sorted(held)
    queries = sorted(next(int(i) for i in held_in_loader_order if train["X"][i]["target"] == family)
                     for family in families)
    fixture = plan["future_smoke"]
    if (len(context_groups) != fixture["expected_context_groups"]
            or len(context) != fixture["expected_context_rows"]
            or len(queries) != fixture["expected_query_rows"]):
        raise ValueError("Frozen TRAIN-CV data does not produce the preregistered smoke fixture")
    return context, queries


def select_candidate(records: list[dict], *, expected_candidates: int, folds: int) -> tuple[int, list[dict]]:
    """Only complete, finite three-fold results can enter the declared selection."""
    import math
    expected = {(candidate, fold) for candidate in range(expected_candidates) for fold in range(folds)}
    found = {}
    for record in records:
        key = (record["candidate_index"], record["fold_index"])
        loss = record.get("log_loss")
        if (key not in expected or key in found or record.get("status") != "completed"
                or not isinstance(loss, (int, float)) or isinstance(loss, bool)
                or not math.isfinite(loss) or loss < 0):
            raise ValueError("Selection requires unique successful finite results for every candidate/fold")
        found[key] = float(loss)
    if set(found) != expected:
        raise ValueError("Cannot select a candidate from incomplete CV results")
    summaries = [{"candidate_index": candidate,
                  "fold_log_losses": [found[(candidate, fold)] for fold in range(folds)],
                  "mean_cv_log_loss": sum(found[(candidate, fold)] for fold in range(folds)) / folds}
                 for candidate in range(expected_candidates)]
    best = min(range(expected_candidates), key=lambda i: (summaries[i]["mean_cv_log_loss"], i))
    return best, summaries
