"""Custodian-reviewed joblib inference, not a safe loader for arbitrary submissions.

The externally retained registry SHA identifies the custodian's authorization to
execute every listed artifact. A matching hash is NOT safety certification:
joblib/pickle can execute code while loading, and reviewed custom transformers
can execute code while predicting. Only Python joblib artifacts are supported.
The custodian must review their complete source/import dependency closure and
pin any additional installed distributions in ``environment``. ``source_files``
is the reviewed source inventory, not an automatically discovered dependency
closure or an import sandbox; Python's existing trusted import path is used.
Reviewed source/import locations must remain custodian-controlled throughout
loading and inference; source hashes do not freeze Python's import machinery.
Artifact and source paths are relative to the explicit ``model_root``.

All registry, source, artifact, and environment checks finish for ALL entries
before ANY deserialization. Files beneath the root are opened without following
symlinks, and deserialization uses the exact checked bytes, never a reopened path.
The explicit root's ancestors belong to the caller's trusted filesystem boundary.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import stat
import sys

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


def _read_file(directory: int, parts: tuple[str, ...], description: str) -> bytes:
    """Read a regular file through directory descriptors; never follow a symlink."""
    current = os.dup(directory)
    try:
        for part in parts[:-1]:
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=current)
            os.close(current)
            current = following
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=current)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError(f"{description} must be a regular file")
            return stream.read()
    except OSError as error:
        raise ValueError(f"{description} is unreadable, a symlink, or an unsafe path") from error
    finally:
        os.close(current)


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
    if type(registry.get("schema_version")) is not int or registry["schema_version"] != 1:
        raise ValueError("Review registry schema_version must be 1")
    if registry.get("purpose") != purpose:
        raise ValueError("Review registry purpose mismatch")
    _text(registry.get("reviewed_by"), "Registry reviewed_by")
    entries = registry.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Review registry must contain a nonempty models list")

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
