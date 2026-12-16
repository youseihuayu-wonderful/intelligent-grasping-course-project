"""Pinned-interpreter inference for explicitly trusted artifacts, not a sandbox.

The JSON protocol carries reviewed metadata and raw11 dictionaries only. No
model/source code is imported by preflight and no fitting API is called here.
Installed runtimes and reviewed pickle/source code remain fully trusted code.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import importlib.abc
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

_FEATURES = ("target", "scale", "mass_kg", "sliding_friction", "x_m", "y_m",
             "yaw_rad", "opening_m", "closing_force_n", "close_trigger_m",
             "descent_speed_m_s")
_PACKAGES = {"python", "numpy", "scipy", "scikit-learn", "joblib"}
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_VERSION = re.compile(
    r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?"
    r"(?:\.post[0-9]+)?(?:\.dev[0-9]+)?(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?\Z",
    re.IGNORECASE,
)
_RESERVED = {"CON", "PRN", "AUX", "NUL",
             *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _parts(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid reviewed relative path")
    parts = tuple(value.split("/"))
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part in {".", ".."}
           or part.endswith(".") or part.split(".", 1)[0].upper() in _RESERVED
           for part in parts):
        raise ValueError("Invalid reviewed relative path")
    return parts


def _environment(entry):
    if entry["artifact_format"] not in ("joblib", "tabicl_bundle"):
        raise ValueError("Unsupported reviewed artifact format")
    if entry["output_kind"] not in ("probability", "deterministic"):
        raise ValueError("Unsupported reviewed output kind")
    if entry["artifact_format"] == "tabicl_bundle":
        if entry["output_kind"] != "probability":
            raise ValueError("TabICL bundles require probability output")
        if type(entry["query_batch_size"]) is not int or entry["query_batch_size"] != 128:
            raise ValueError("TabICL query batch size must be exactly 128")
    pins = entry["environment"]
    required = _PACKAGES | ({"torch", "tabicl"} if entry["artifact_format"] == "tabicl_bundle" else set())
    if not isinstance(pins, dict) or not required.issubset(pins):
        raise ValueError("Environment must pin the complete inference runtime")
    seen = set()
    for name, version in pins.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", name):
            raise ValueError("Invalid environment package")
        canonical = re.sub(r"[-_.]+", "-", name)
        if canonical in seen:
            raise ValueError("Duplicate environment package aliases")
        seen.add(canonical)
        pattern = r"[0-9]+\.[0-9]+\Z" if name == "python" else _VERSION
        if not isinstance(version, str) or not re.fullmatch(pattern, version):
            raise ValueError(f"Malformed environment version for {name}")
        try:
            actual = (f"{sys.version_info.major}.{sys.version_info.minor}"
                      if name == "python" else metadata.version(name))
        except metadata.PackageNotFoundError as error:
            raise ValueError(f"Missing runtime package {name}") from error
        if actual != version:
            raise ValueError(f"Environment mismatch for {name}: reviewed {version}, running {actual}")


def _checked_file(item, output=None):
    descriptor = item["fd"]
    if type(descriptor) is not int or descriptor < 3 or not stat.S_ISREG(os.fstat(descriptor).st_mode):
        raise ValueError("Worker requires an inherited regular-file descriptor")
    expected = item["sha256"]
    if not isinstance(expected, str) or not _HASH.fullmatch(expected):
        raise ValueError("Invalid reviewed file SHA256")
    digest = hashlib.sha256()
    offset = 0
    while chunk := os.pread(descriptor, 1024 * 1024, offset):
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
        offset += len(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Worker file SHA256 mismatch: {item['path']}")


class _ReviewedImports(importlib.abc.MetaPathFinder):
    def __init__(self, modules):
        self.modules = modules
        self.roots = {name.split(".", 1)[0] for name in modules}
        for name in self.roots:
            if name in sys.modules:
                raise ValueError(f"Reviewed source would shadow an already loaded runtime module: {name}")

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            return importlib.util.spec_from_file_location(fullname, self.modules[fullname])
        if fullname.split(".", 1)[0] in self.roots:
            raise ModuleNotFoundError(f"Source/import dependency was not reviewed: {fullname}")
        return None

    def check_loaded(self):
        for name, module in tuple(sys.modules.items()):
            if name.split(".", 1)[0] not in self.roots:
                continue
            expected = self.modules.get(name)
            actual = getattr(module, "__file__", None)
            origin = getattr(getattr(module, "__spec__", None), "origin", None)
            if expected is None or actual != str(expected) or origin != str(expected):
                raise ValueError(f"Module source/import path mismatch: {name}")


def _sources(entry, files, directory, *, materialize):
    inventories = entry["source_files"]
    roots = [_parts(location) for location in entry["import_paths"]]
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("Invalid reviewed import roots")
    modules = {}
    seen = set()
    artifact = None
    for item in files:
        parts = _parts(item["path"])
        if item["kind"] == "artifact":
            if artifact is not None or item["path"] != entry["artifact_path"] or item["sha256"] != entry["artifact_sha256"]:
                raise ValueError("Artifact descriptor does not match reviewed metadata")
            if materialize:
                snapshot = directory.joinpath(*parts)
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                with snapshot.open("xb") as stream:
                    _checked_file(item, stream)
                snapshot.chmod(0o444)
                artifact = {**item, "snapshot_path": str(snapshot)}
            else:
                _checked_file(item)
                artifact = item
            continue
        if item["kind"] != "source" or item["path"] in seen or inventories.get(item["path"]) != item["sha256"]:
            raise ValueError("Source descriptor does not match reviewed metadata")
        seen.add(item["path"])
        matches = [root for root in roots if parts[:len(root)] == root and len(parts) > len(root)]
        if len(matches) != 1 or not parts[-1].endswith(".py"):
            raise ValueError("Source must correspond to exactly one reviewed import root")
        relative = parts[len(matches[0]):]
        module_parts = (*relative[:-1], relative[-1][:-3])
        if module_parts[-1] == "__init__":
            module_parts = module_parts[:-1]
        if not module_parts or any(not part.isidentifier() for part in module_parts):
            raise ValueError("Reviewed source does not map to an importable module")
        name = ".".join(module_parts)
        if name in modules:
            raise ValueError(f"Ambiguous reviewed module source: {name}")
        destination = directory.joinpath(*parts)
        if materialize:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                _checked_file(item, stream)
        else:
            _checked_file(item)
        modules[name] = destination
    if seen != set(inventories) or artifact is None:
        raise ValueError("Worker requires the complete reviewed file inventory")
    for name in modules:
        parents = name.split(".")[:-1]
        for stop in range(1, len(parents) + 1):
            parent = ".".join(parents[:stop])
            if parent not in modules or modules[parent].name != "__init__.py":
                raise ValueError(f"Reviewed package initializer is missing: {parent}")
    if entry["artifact_format"] == "tabicl_bundle" and "models.tabicl_v2.pipeline" not in modules:
        raise ValueError("TabICL requires the exact reviewed models.tabicl_v2.pipeline source")
    return _ReviewedImports(modules), artifact, [str(directory.joinpath(*root)) for root in roots]


def _raw_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Worker requires a nonempty raw feature dictionary batch")
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(_FEATURES):
            raise ValueError("Worker rejects labels, IDs, and non-raw11 fields")
        if row["target"] not in {"bowl", "bottle", "spoon", "glass", "pen"}:
            raise ValueError("Unknown target")
        for name in _FEATURES[1:]:
            if (type(row[name]) not in (int, float) or not math.isfinite(row[name])):
                raise ValueError(f"Invalid raw feature: {name}")
    return rows


def _classes(model, np):
    classes = np.asarray(getattr(model, "classes_", None))
    if (classes.shape != (2,) or classes.dtype.kind not in "iuf"
            or not np.isfinite(classes).all() or set(classes.tolist()) != {0, 1}):
        raise ValueError("Model classes_ must be numeric binary classes {0, 1}")
    return int(np.flatnonzero(classes == 1)[0])


def _numeric(values, shape, np):
    values = np.asarray(values)
    if values.shape != shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Model emitted invalid output shape/type or nonfinite values")
    return values


def _predict(entry, artifact, rows):
    import numpy as np

    if entry["artifact_format"] == "tabicl_bundle":
        # This fixed module is resolved by the reviewed-source finder, never JSON.
        from models.tabicl_v2.pipeline import load_bundle, predict_success

        model = load_bundle(Path(artifact["snapshot_path"]),
                            expected_sha256=entry["artifact_sha256"])
        _classes(model, np)
        positive = _numeric(predict_success(model, rows, batch_size=128), (len(rows),), np)
        if ((positive < 0) | (positive > 1)).any():
            raise ValueError("TabICL emitted invalid class-1 probabilities")
        matrix = np.column_stack((1 - positive, positive))
    else:
        import joblib

        model = joblib.load(artifact["snapshot_path"])
        if entry["output_kind"] == "probability":
            positive_column = _classes(model, np)
            matrix = _numeric(model.predict_proba(rows), (len(rows), 2), np)
            matrix = matrix[:, [1 - positive_column, positive_column]]
        else:
            if hasattr(model, "classes_"):
                _classes(model, np)
            positive = _numeric(model.predict(rows), (len(rows),), np)
            if not np.isin(positive, (0, 1)).all():
                raise ValueError("Deterministic output must contain only 0/1")
            matrix = np.column_stack((1 - positive, positive))
    matrix = _numeric(matrix, (len(rows), 2), np)
    if ((matrix < 0).any() or (matrix > 1).any()
            or not np.allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-7)):
        raise ValueError("Model emitted invalid binary probabilities")
    return matrix


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate worker JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid worker JSON constant: {value}")


def main():
    # Keep protocol output separate even from native libraries writing stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        payload = json.load(sys.stdin, object_pairs_hook=_json_object, parse_constant=_invalid_constant)
        operation = payload["operation"]
        if operation not in {"preflight", "predict"}:
            raise ValueError("Unknown worker operation")
        entry = payload["entry"]
        _environment(entry)  # No third-party or reviewed code has been imported.
        rows = _raw_rows(payload["rows"]) if operation == "predict" else None
        with tempfile.TemporaryDirectory(prefix="reviewed-model-sources-") as directory:
            finder, artifact, paths = _sources(
                entry, payload["files"], Path(directory), materialize=operation == "predict")
            if operation == "preflight":
                output.write(b'{"ready":true}\n')
                return
            sys.meta_path.insert(0, finder)
            sys.path[:0] = paths
            matrix = _predict(entry, artifact, rows)
            finder.check_loaded()
            import numpy as np

            # numpy.tofile requires seek/tell on an OS file; stdout is a pipe.
            encoded = io.BytesIO()
            np.save(encoded, matrix, allow_pickle=False)
            output.write(encoded.getbuffer())


if __name__ == "__main__":
    main()
