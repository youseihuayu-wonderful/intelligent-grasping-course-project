"""Explicitly trusted reviewed inference, never a sandbox for pickle/user code.

Schema 1 retains native joblib behavior. Schema 2 runs each model in its pinned
interpreter, after every entry's files and runtime have passed preflight. Checked
regular artifact/source descriptors are retained until the reviewed models are
released; children rehash them and import only private copies of reviewed source.
Large bundles are not copied into parent memory. Runtime installations and the
root's ancestors remain within the custodian-controlled filesystem boundary.
An externally authorized registry hash is required; hashing is not source review.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, ExitStack
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import subprocess
import tempfile
import threading

import joblib
import numpy as np

from baseline import FEATURES, feature_dict

_HASH = re.compile(r"[0-9a-f]{64}\Z")
_PATH_PART = re.compile(r"[A-Za-z0-9_.-]+\Z")
_DISTRIBUTION = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*\Z")
_VERSION = re.compile(
    r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?"
    r"(?:\.post[0-9]+)?(?:\.dev[0-9]+)?(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?\Z",
    re.IGNORECASE,
)
_PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib")
_METADATA_FIELDS = frozenset(("row_index", "trial_id", "group_id", "split"))
_PURPOSES = frozenset(("development", "independent_final"))
_MODEL_FIELDS = frozenset(("model_id", "artifact_path", "artifact_sha256",
                           "output_kind", "source_files", "environment"))
_RESERVED_NAMES = frozenset(("CON", "PRN", "AUX", "NUL",
                             *(f"COM{i}" for i in range(1, 10)),
                             *(f"LPT{i}" for i in range(1, 10))))


def runtime_versions() -> dict:
    """Return Python major.minor and exact installed inference-library versions."""
    return {"python": f"{sys.version_info.major}.{sys.version_info.minor}",
            **{name: metadata.version(name) for name in _PACKAGES}}


def _hash(value, description: str) -> str:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"{description} must be a lowercase SHA256")
    return value


def _text(value, description: str) -> str:
    if (not isinstance(value, str) or not value or value.strip() != value
            or any(ord(character) < 32 or ord(character) == 127 for character in value)):
        raise ValueError(f"{description} must be nonempty text without surrounding whitespace")
    return value


def _relative_path(value, description: str, *, suffix: str) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{description} must be a portable relative path")
    parts = tuple(value.split("/"))
    if any(not _PATH_PART.fullmatch(part) or part in {".", ".."}
           or part.endswith(".") or part.split(".", 1)[0].upper() in _RESERVED_NAMES
           for part in parts):
        raise ValueError(f"{description} must be a portable relative path without traversal")
    if not parts[-1].endswith(suffix):
        raise ValueError(f"{description} must end in {suffix}")
    return parts


@contextmanager
def _directory(path, description: str):
    if (not all(hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
            or os.open not in os.supports_dir_fd):
        raise ValueError("Reviewed model loading requires POSIX no-follow directory-descriptor support")
    try:
        descriptor = os.open(os.fspath(path), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"{description} must be a readable nonsymlink directory") from error
    try:
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _open_file(directory: int, parts: tuple[str, ...], description: str):
    """Retain a regular file through no-follow directory-descriptor traversal."""
    current = os.dup(directory)
    descriptor = None
    try:
        for part in parts[:-1]:
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=current)
            os.close(current)
            current = following
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=current)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"{description} must be a regular file")
        os.close(current)
        current = None
        yield descriptor
    except OSError as error:
        raise ValueError(f"{description} is unreadable, a symlink, or an unsafe path") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if current is not None:
            os.close(current)


def _read_file(directory: int, parts: tuple[str, ...], description: str) -> bytes:
    """Read the exact no-follow regular file, without reopening its pathname."""
    with _open_file(directory, parts, description) as descriptor:
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            return stream.read()


def _descriptor_hash(descriptor: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while chunk := os.pread(descriptor, 1024 * 1024, offset):
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def _registry(content: bytes) -> dict:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate registry JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid registry JSON constant: {value}")

    try:
        result = json.loads(content.decode("utf-8"), object_pairs_hook=unique_object,
                            parse_constant=invalid_constant)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Review registry must be UTF-8 JSON") from error
    if not isinstance(result, dict):
        raise ValueError("Review registry must be an object")
    return result


def _environment(environment, current: dict, model_id: str) -> None:
    if not isinstance(environment, dict) or not set(current).issubset(environment):
        raise ValueError(f"Model {model_id!r} environment must pin the complete runtime")
    seen = set()
    for name, version in environment.items():
        if not isinstance(name, str) or not _DISTRIBUTION.fullmatch(name):
            raise ValueError(f"Model {model_id!r} has an invalid environment package")
        canonical = re.sub(r"[-_.]+", "-", name)
        if canonical in seen:
            raise ValueError(f"Model {model_id!r} has duplicate environment package aliases")
        seen.add(canonical)
        pattern = r"[0-9]+\.[0-9]+\Z" if name == "python" else _VERSION
        if not isinstance(version, str) or not re.fullmatch(pattern, version):
            raise ValueError(f"Model {model_id!r} has a malformed version for {name}")
        try:
            actual = current[name] if name in current else metadata.version(name)
        except metadata.PackageNotFoundError as error:
            raise ValueError(f"Model {model_id!r} requires missing package {name}") from error
        if version != actual:
            raise ValueError(f"Model {model_id!r} environment mismatch for {name}: "
                             f"reviewed {version}, running {actual}")


def _binary_classes(model, model_id: str) -> int:
    classes = np.asarray(getattr(model, "classes_", None))
    if (classes.shape != (2,) or classes.dtype.kind not in "iuf"
            or not np.isfinite(classes).all()
            or set(classes.tolist()) != {0, 1}):
        raise ValueError(f"Model {model_id!r} classes_ must be numeric binary classes {{0, 1}}")
    return int(np.flatnonzero(classes == 1)[0])


def _interface(model, model_id: str, output_kind: str) -> None:
    method = "predict_proba" if output_kind == "probability" else "predict"
    if not callable(getattr(model, method, None)):
        raise ValueError(f"Model {model_id!r} does not provide {method}")
    if output_kind == "probability" or hasattr(model, "classes_"):
        _binary_classes(model, model_id)


class _WorkerModel:
    """Own checked descriptors; release them explicitly or with the model object."""

    classes_ = np.asarray([0, 1])

    def __init__(self, entry, files, resources):
        self.entry = entry
        self.files = files
        self.resources = resources
        self.lock = threading.Lock()

    def close(self):
        with self.lock:
            self.resources.close()

    def __del__(self):
        self.resources.close()

    def run(self, operation, rows=None):
        with self.lock:
            payload = {"operation": operation, "entry": self.entry, "files": self.files}
            if rows is not None:
                payload["rows"] = rows
            command = [self.entry["python_executable"], "-I", "-B",
                       str(Path(__file__).with_name("final_model_worker.py"))]
            with tempfile.TemporaryFile() as errors:
                try:
                    with subprocess.Popen(
                            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=errors, pass_fds=tuple(item["fd"] for item in self.files),
                            start_new_session=True,
                            env={**os.environ, "OMP_NUM_THREADS": "1",
                                 "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                 "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                                 "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}) as child:
                        try:
                            output, _ = child.communicate(
                                json.dumps(payload, allow_nan=False).encode("utf-8"),
                                timeout=self.entry["worker_timeout_seconds"])
                        except subprocess.TimeoutExpired as error:
                            try:
                                os.killpg(child.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass  # The child exited between the deadline and kill.
                            child.communicate()
                            raise ValueError(f"Model {self.entry['model_id']!r} worker timed out") from error
                        if child.returncode:
                            errors.seek(0, os.SEEK_END)
                            errors.seek(max(0, errors.tell() - 65536))
                            detail = errors.read().decode("utf-8", errors="replace").strip()
                            raise ValueError(f"Model {self.entry['model_id']!r} worker failed: {detail}")
                except OSError as error:
                    raise ValueError(f"Model {self.entry['model_id']!r} worker could not start: {error}") from error
            if operation == "preflight":
                if output != b'{"ready":true}\n':
                    raise ValueError(f"Model {self.entry['model_id']!r} worker preflight response is invalid")
                return None
            try:
                stream = io.BytesIO(output)
                matrix = np.load(stream, allow_pickle=False)
                if stream.read(1):
                    raise ValueError("trailing worker output")
            except Exception as error:
                raise ValueError(f"Model {self.entry['model_id']!r} worker returned invalid binary output") from error
            return matrix

    def predict_proba(self, rows):
        if self.entry["artifact_format"] != "tabicl_bundle":
            return self.run("predict", rows)
        # The approved query unit is 128, not an entire future final batch.
        # Restore the same complete frozen context for each consecutive unit;
        # never shrink context/ensembles or weaken a per-worker deadline.
        matrix = np.empty((len(rows), 2), dtype=np.float64)
        for start in range(0, len(rows), 128):
            stop = min(start + 128, len(rows))
            matrix[start:stop] = _numeric_output(
                self.run("predict", rows[start:stop]), (stop - start, 2),
                self.entry["model_id"])
        return matrix

    def predict(self, rows):
        matrix = _numeric_output(self.run("predict", rows), (len(rows), 2),
                                 self.entry["model_id"])
        if not np.isin(matrix, (0, 1)).all() or not (matrix.sum(axis=1) == 1).all():
            raise ValueError("Deterministic worker output must be binary")
        return matrix[:, 1]


def _prepare_worker(entry, root):
    """Validate schema 2 and retain checked files, without importing model code."""
    required = {"artifact_format", "python_executable", "import_paths", "worker_timeout_seconds"}
    model_id = entry["model_id"]
    if not required.issubset(entry):
        raise ValueError(f"Model {model_id!r} must declare every schema 2 runtime field")
    artifact_format = entry["artifact_format"]
    if artifact_format not in ("joblib", "tabicl_bundle"):
        raise ValueError(f"Model {model_id!r} has an invalid artifact_format")
    if artifact_format == "tabicl_bundle" and entry["output_kind"] != "probability":
        raise ValueError("TabICL bundles require probability output")
    if ("query_batch_size" in entry
            and (artifact_format != "tabicl_bundle" or type(entry["query_batch_size"]) is not int
                 or entry["query_batch_size"] != 128)):
        raise ValueError("query_batch_size is only supported as exactly 128 for TabICL bundles")
    executable = entry["python_executable"]
    if (not isinstance(executable, str) or not os.path.isabs(executable)
            or not os.path.isfile(executable) or not os.access(executable, os.X_OK)):
        raise ValueError(f"Model {model_id!r} python_executable must be an existing absolute interpreter")
    timeout = entry["worker_timeout_seconds"]
    if type(timeout) is not int or not 1 <= timeout <= 600:
        raise ValueError("worker_timeout_seconds must be an integer from 1 through 600")
    imports = entry["import_paths"]
    if (not isinstance(imports, list) or not imports
            or any(not isinstance(item, str) for item in imports) or len(set(imports)) != len(imports)):
        raise ValueError("import_paths must be a nonempty list of unique reviewed source roots")
    resources = ExitStack()
    try:
        roots = []
        for location in imports:
            parts = _relative_path(location, "Import path", suffix="")
            current = os.dup(root)
            try:
                for part in parts:
                    following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                        dir_fd=current)
                    os.close(current)
                    current = following
            except OSError as error:
                raise ValueError(f"Import path {location!r} is not a nonsymlink directory") from error
            finally:
                os.close(current)
            roots.append(parts)
        files = []
        for source, expected in entry["source_files"].items():
            parts = _relative_path(source, "Source path", suffix=".py")
            _hash(expected, "Source SHA256")
            if not any(parts[:len(location)] == location and len(parts) > len(location)
                       for location in roots):
                raise ValueError(f"Source {source!r} is outside the reviewed import_paths")
            descriptor = resources.enter_context(_open_file(root, parts, f"Source {source!r}"))
            if _descriptor_hash(descriptor) != expected:
                raise ValueError(f"Model {model_id!r} source SHA256 mismatch: {source}")
            files.append({"path": source, "sha256": expected, "fd": descriptor, "kind": "source"})
        suffix = ".joblib" if artifact_format == "joblib" else ""
        parts = _relative_path(entry["artifact_path"], "Artifact path", suffix=suffix)
        expected = _hash(entry["artifact_sha256"], "Artifact SHA256")
        descriptor = resources.enter_context(_open_file(root, parts, "Artifact"))
        if _descriptor_hash(descriptor) != expected:
            raise ValueError(f"Model {model_id!r} artifact SHA256 mismatch")
        files.append({"path": entry["artifact_path"], "sha256": expected,
                      "fd": descriptor, "kind": "artifact"})
        # Only inference configuration crosses the process boundary, not registry annotations.
        configuration = {key: entry[key] for key in _MODEL_FIELDS | required}
        configuration["query_batch_size"] = entry.get("query_batch_size", 128)
        return _WorkerModel(configuration, files, resources)
    except BaseException:
        resources.close()
        raise


def _load_worker_models(entries, model_root):
    models = []
    try:
        with _directory(model_root, "Model root") as root:
            identities = set()
            for entry in entries:
                if not isinstance(entry, dict) or not _MODEL_FIELDS.issubset(entry):
                    raise ValueError("Each reviewed model must declare every required field")
                model_id = _text(entry["model_id"], "Model ID")
                if model_id in identities:
                    raise ValueError(f"Duplicate reviewed model ID: {model_id}")
                identities.add(model_id)
                if entry["output_kind"] not in ("probability", "deterministic"):
                    raise ValueError(f"Model {model_id!r} has an invalid output_kind")
                if not isinstance(entry["source_files"], dict) or not entry["source_files"]:
                    raise ValueError(f"Model {model_id!r} must declare a nonempty source_files inventory")
                model = _prepare_worker(entry, root)
                models.append({**entry, "model": model})
        # This phase does not deserialize anything, even when an earlier runtime passes.
        for entry in models:
            entry["model"].run("preflight")
        return models
    except BaseException:
        for entry in models:
            entry["model"].close()
        raise



def load_reviewed_models(review_path, *, expected_sha256, model_root, purpose) -> dict:
    """Load only externally authorized, fully checked trusted joblib artifacts.

    A caller must obtain ``expected_sha256`` independently from the custodian;
    calculating it from an unreviewed manifest defeats this trust boundary.
    Additional registry metadata is retained but never grants extra permissions.
    """
    _hash(expected_sha256, "Expected review registry SHA256")
    if not isinstance(purpose, str) or purpose not in _PURPOSES:
        raise ValueError("Purpose must be development or independent_final")
    path = Path(review_path)
    with _directory(path.parent, "Review registry parent") as directory:
        content = _read_file(directory, (path.name,), "Review registry")
    review_sha256 = hashlib.sha256(content).hexdigest()
    if review_sha256 != expected_sha256:
        raise ValueError("Review registry SHA256 mismatch")
    registry = _registry(content)
    if type(registry.get("schema_version")) is not int or registry["schema_version"] not in (1, 2):
        raise ValueError("Review registry schema_version must be 1 or 2")
    if registry.get("purpose") != purpose:
        raise ValueError("Review registry purpose mismatch")
    _text(registry.get("reviewed_by"), "Registry reviewed_by")
    entries = registry.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Review registry must contain a nonempty models list")
    if registry["schema_version"] == 2:
        return {"registry": registry, "review_sha256": review_sha256,
                "models": _load_worker_models(entries, model_root)}

    checked = []
    identities = set()
    current = runtime_versions()
    with _directory(model_root, "Model root") as root:
        for entry in entries:
            if not isinstance(entry, dict) or not _MODEL_FIELDS.issubset(entry):
                raise ValueError("Each reviewed model must declare every required field")
            model_id = _text(entry["model_id"], "Model ID")
            if model_id in identities:
                raise ValueError(f"Duplicate reviewed model ID: {model_id}")
            identities.add(model_id)
            output_kind = entry["output_kind"]
            if not isinstance(output_kind, str) or output_kind not in {"probability", "deterministic"}:
                raise ValueError(f"Model {model_id!r} has an invalid output_kind")
            artifact_parts = _relative_path(entry["artifact_path"], "Artifact path", suffix=".joblib")
            artifact_sha256 = _hash(entry["artifact_sha256"], "Artifact SHA256")
            sources = entry["source_files"]
            if not isinstance(sources, dict) or not sources:
                raise ValueError(f"Model {model_id!r} must declare a nonempty source_files inventory")
            _environment(entry["environment"], current, model_id)
            for source, expected in sources.items():
                parts = _relative_path(source, "Source path", suffix=".py")
                _hash(expected, "Source SHA256")
                source_bytes = _read_file(root, parts, f"Source {source!r}")
                if hashlib.sha256(source_bytes).hexdigest() != expected:
                    raise ValueError(f"Model {model_id!r} source SHA256 mismatch: {source}")
            artifact_bytes = _read_file(root, artifact_parts, f"Artifact {entry['artifact_path']!r}")
            if hashlib.sha256(artifact_bytes).hexdigest() != artifact_sha256:
                raise ValueError(f"Model {model_id!r} artifact SHA256 mismatch")
            checked.append((dict(entry), artifact_bytes))

    models = []
    for entry, artifact_bytes in checked:
        try:
            model = joblib.load(io.BytesIO(artifact_bytes))
        except Exception as error:
            raise ValueError(f"Reviewed model {entry['model_id']!r} could not be loaded: {error}") from error
        _interface(model, entry["model_id"], entry["output_kind"])
        models.append({**entry, "model": model})
    return {"registry": registry, "review_sha256": review_sha256, "models": models}


def _numeric_output(output, shape: tuple[int, ...], model_id: str) -> np.ndarray:
    values = np.asarray(output)
    if values.shape != shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"Model {model_id!r} emitted invalid output shape/type or nonfinite values")
    return values


def predict_models(reviewed, feature_rows) -> dict:
    """Predict every reviewed model, using only approved observable features.

    Inputs may contain the four batch identity fields, but labels, diagnostics,
    and all other unapproved columns are rejected. Estimators receive fresh
    feature-only dictionaries so one estimator cannot mutate another's input.
    No fitting, probability fabrication, normalization, or model fallback occurs.
    """
    if not isinstance(reviewed, dict) or not isinstance(reviewed.get("models"), list) or not reviewed["models"]:
        raise ValueError("No reviewed models supplied")
    models = reviewed["models"]
    identities = set()
    for entry in models:
        if not isinstance(entry, dict) or not {"model_id", "output_kind", "model"}.issubset(entry):
            raise ValueError("Malformed reviewed model")
        model_id = _text(entry["model_id"], "Model ID")
        if model_id in identities:
            raise ValueError(f"Duplicate reviewed model ID: {model_id}")
        identities.add(model_id)
        if entry["output_kind"] not in ("probability", "deterministic"):
            raise ValueError(f"Model {model_id!r} has an invalid output_kind")
        _interface(entry["model"], model_id, entry["output_kind"])

    features = []
    allowed = frozenset(FEATURES) | _METADATA_FIELDS
    for index, row in enumerate(feature_rows):
        if not isinstance(row, Mapping) or not set(row).issubset(allowed):
            raise ValueError(f"Input row {index} contains labels, diagnostics, or unapproved fields")
        if not set(FEATURES).issubset(row):
            raise ValueError(f"Input row {index} is missing approved features")
        try:
            features.append(feature_dict(row))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise ValueError(f"Input row {index} has invalid observable features: {error}") from error
    if not features:
        raise ValueError("Inference requires a nonempty feature batch")

    # Recheck the complete retained batch before the first child can unpickle.
    workers = [entry["model"] for entry in models if isinstance(entry["model"], _WorkerModel)]
    for model in workers:
        for item in model.files:
            if _descriptor_hash(item["fd"]) != item["sha256"]:
                raise ValueError(f"Model {model.entry['model_id']!r} retained file SHA256 mismatch: {item['path']}")
    for model in workers:
        model.run("preflight")

    predictions = {}
    for entry in models:
        model_id, model = entry["model_id"], entry["model"]
        try:
            batch = [dict(row) for row in features]
            if entry["output_kind"] == "probability":
                positive = _binary_classes(model, model_id)
                values = _numeric_output(model.predict_proba(batch), (len(features), 2), model_id)
                if ((values < 0).any() or (values > 1).any()
                        or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-7)):
                    raise ValueError(f"Model {model_id!r} emitted invalid binary probabilities")
                result = values[:, positive]
            else:
                result = _numeric_output(model.predict(batch), (len(features),), model_id)
                if not np.isin(result, (0, 1)).all():
                    raise ValueError(f"Model {model_id!r} deterministic output must contain only 0/1")
        except Exception as error:
            raise ValueError(f"Inference failed for reviewed model {model_id!r}: {error}") from error
        predictions[model_id] = [float(value) for value in result]
    return predictions
