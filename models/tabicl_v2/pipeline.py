"""Fold-local TabICL adaptation and explicitly trusted, self-contained bundles.

Bundle hashes establish integrity, not trust. Loading a bundle executes pickle
code: only call ``load_bundle`` for artifacts from an independently trusted source.
TabICL and Torch are imported only for model construction or trusted restoration.
"""
from __future__ import annotations

import csv
import hashlib
import json
from numbers import Integral, Real
import os
from pathlib import Path
import pickle
import re
import tempfile
from time import perf_counter
import warnings
import zipfile

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from baseline import FEATURES
from data_access import make_preprocessor
from evaluation_submission import FIELDS

_COMPONENTS = ("preprocessing.pkl", "classifier.pkl")
_ENTRIES = {*_COMPONENTS, "manifest.json"}
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_FEATURE_KEYS = frozenset(FEATURES)


class RawFeatureGuard(TransformerMixin, BaseEstimator):
    """Reject metadata, outcomes and malformed values without copying raw rows."""

    @staticmethod
    def _validate(X):
        for index, row in enumerate(X):
            if not isinstance(row, dict) or row.keys() != _FEATURE_KEYS:
                raise ValueError(f"Row {index} must contain exactly the frozen feature allowlist")
            if not isinstance(row["target"], str) or not row["target"]:
                raise ValueError(f"Row {index} target must be a nonempty string")
            for name in FEATURES[1:]:
                value = row[name]
                if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                        or not np.isfinite(value)):
                    raise ValueError(f"Row {index} feature {name} must be finite and numeric")
        return X

    def fit(self, X, y=None):
        self._validate(X)
        self.fitted_ = True
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        return X

    def transform(self, X):
        check_is_fitted(self, "fitted_")
        return self._validate(X)


class _CheckpointTiming:
    def _load_model(self):
        started = perf_counter()
        try:
            return super()._load_model()
        finally:
            self.checkpoint_load_seconds_ = perf_counter() - started

    def __setstate__(self, state):
        # Fail before upstream __setstate__ can fall back to a local or hub path.
        if "n_features_in_" in state:
            if (state.get("_model_state_dict") is None or "model_config_" not in state
                    or state.get("allow_auto_download") is not False
                    or state.get("device") != "cpu"
                    or state.get("model_kv_cache_") is not None):
                raise ValueError("Fitted restoration requires embedded CPU weights and no KV cache")
        super().__setstate__(state)


def __getattr__(name):
    # A module-addressable lazy class keeps pickle portable without importing
    # the optional model stack when callers use only the pure helpers.
    if name != "_TimedTabICLClassifier":
        raise AttributeError(name)
    from tabicl import TabICLClassifier

    cls = type(name, (_CheckpointTiming, TabICLClassifier), {"__module__": __name__})
    globals()[name] = cls
    return cls


def _classifier_type():
    return globals().get("_TimedTabICLClassifier") or __getattr__("_TimedTabICLClassifier")


def _configure_threads(plan):
    import torch

    settings = plan["common_training"]
    cpu_threads = settings["fixed_parameters"]["n_jobs"]
    interop_threads = settings["torch_interop_threads"]
    for count in (cpu_threads, interop_threads):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("The CPU protocol requires positive integer thread counts")
    if torch.get_num_threads() != cpu_threads:
        torch.set_num_threads(cpu_threads)
    if torch.get_num_interop_threads() != interop_threads:
        # Torch rejects changes to an already-active inter-op pool. Propagate
        # that failure rather than claiming that the protocol was honored.
        torch.set_num_interop_threads(interop_threads)


def build_pipeline(plan: dict, parameters: dict, *, root: Path) -> Pipeline:
    """Construct fresh, unfitted guarded encoding and a local-checkpoint model."""
    if list(plan["data"]["features"]) != list(FEATURES):
        raise ValueError("Protocol features differ from the frozen allowlist")
    fixed = plan["common_training"]["fixed_parameters"]
    for key in parameters.keys() & fixed.keys():
        if parameters[key] != fixed[key]:
            raise ValueError(f"Cannot override protocol fixed parameter: {key}")
    resolved = dict(fixed, **parameters)
    if (resolved["allow_auto_download"] is not False or resolved["device"] != "cpu"
            or resolved["kv_cache"] is not False):
        raise ValueError("This protocol requires offline CPU inference without KV caching")
    checkpoint = (Path(root) / resolved["model_path"]).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Local TabICL checkpoint is required: {checkpoint}")
    resolved["model_path"] = str(checkpoint)
    _configure_threads(plan)
    return Pipeline([
        ("guard", RawFeatureGuard()),
        ("preprocessor", make_preprocessor(scale=False)),
        ("classifier", _classifier_type()(**resolved)),
    ])


def _labels(y, *, expected_rows, require_both=False):
    values = np.asarray(y)
    if (values.shape != (expected_rows,) or values.dtype.kind not in "biuf"
            or not np.isin(values, (0, 1)).all()):
        raise ValueError("Labels must be a one-dimensional binary array matching input rows")
    if require_both and (not np.any(values == 0) or not np.any(values == 1)):
        raise ValueError("Adaptation requires both binary classes")
    return values


def _fatal_warnings():
    warnings.simplefilter("error", ConvergenceWarning)
    warnings.simplefilter("error", RuntimeWarning)


def _raw_context_identity(X, y):
    digest = hashlib.sha256()
    for row in X:
        values = [row["target"], *(float(row[key]) for key in FEATURES[1:])]
        digest.update(json.dumps(values, ensure_ascii=True, allow_nan=False,
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return {"rows": len(X), "features_sha256": digest.hexdigest(),
            "labels_sha256": _array_identity(y)}


def fit_pipeline(plan, parameters, X, y, *, root):
    """Adapt one fresh context; no query data enters any fitted preprocessing."""
    labels = _labels(y, expected_rows=len(X), require_both=True)
    pipeline = build_pipeline(plan, parameters, root=root)
    started = perf_counter()
    with warnings.catch_warnings():
        _fatal_warnings()
        pipeline.fit(X, labels)
    elapsed = perf_counter() - started
    pipeline.raw_context_identity_ = _raw_context_identity(X, labels)
    classifier = pipeline.named_steps["classifier"]
    return pipeline, {
        "fit_seconds": elapsed,
        "checkpoint_load_seconds": classifier.checkpoint_load_seconds_,
        "context_rows": len(X),
        "encoded_feature_names": pipeline.named_steps["preprocessor"].get_feature_names_out().tolist(),
        "classes": classifier.classes_.tolist(),
    }


def _classes(classes):
    values = np.asarray(classes)
    if (values.shape != (2,) or values.dtype.kind not in "biuf"
            or np.count_nonzero(values == 0) != 1 or np.count_nonzero(values == 1) != 1):
        raise ValueError("Fitted classes must contain exactly one 0 and one 1")
    return values


def success_probabilities(classes, matrix, *, expected_rows: int) -> np.ndarray:
    """Select class 1 without clipping, renormalizing or replacing invalid output."""
    values = _classes(classes)
    if (isinstance(expected_rows, bool) or not isinstance(expected_rows, Integral)
            or expected_rows < 0):
        raise ValueError("expected_rows must be a nonnegative integer")
    probabilities = np.asarray(matrix)
    if probabilities.shape != (expected_rows, 2) or probabilities.dtype.kind not in "iuf":
        raise ValueError("Probability matrix must have one row per query and two numeric columns")
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or np.any(probabilities > 1)):
        raise ValueError("Probabilities must be finite values in [0, 1]")
    # Upstream returns float32; allow only accumulation-scale roundoff.
    if not np.allclose(probabilities.sum(axis=1, dtype=np.float64), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Each probability row must sum to one")
    return np.asarray(probabilities[:, int(np.flatnonzero(values == 1)[0])], dtype=np.float64)


def predict_success(pipeline, X, *, batch_size: int) -> np.ndarray:
    """Predict consecutive raw-query chunks; batch_size is not ensemble batching."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("Query batch_size must be a positive integer")
    count = len(X)
    result = np.empty(count, dtype=np.float64)
    if not count:
        return result
    with warnings.catch_warnings():
        _fatal_warnings()
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            matrix = pipeline.predict_proba(X[start:stop])
            result[start:stop] = success_probabilities(
                pipeline.classes_, matrix, expected_rows=stop - start)
    return result


def write_predictions(path: Path, partition: dict, probabilities) -> None:
    """Export original identities and split values, validating before opening CSV."""
    metadata = partition["metadata"]
    count = len(metadata)
    labels = _labels(partition["y"], expected_rows=count)
    values = np.asarray(probabilities)
    if (values.shape != (count,) or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
        raise ValueError("Prediction probabilities must match metadata and lie in [0, 1]")
    if len(partition["X"]) != count or len(partition["groups"]) != count:
        raise ValueError("Partition lengths differ")
    seen_trials, seen_rows = set(), set()
    for index, row in enumerate(metadata):
        if set(row) != {"row_index", "trial_id", "group_id", "split"}:
            raise ValueError("Prediction metadata must contain exactly the original identity fields")
        row_index = row["row_index"]
        if (isinstance(row_index, (bool, np.bool_)) or not isinstance(row_index, Integral)
                or row_index < 0 or row_index in seen_rows):
            raise ValueError("Original row indices must be unique nonnegative integers")
        for field in ("trial_id", "group_id", "split"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"Original {field} must be a nonempty string")
        if row["split"] not in {"train", "validation"}:
            raise ValueError("Only original development split values may be exported")
        if row["trial_id"] in seen_trials or row["group_id"] != partition["groups"][index]:
            raise ValueError("Duplicate trial identity or inconsistent original group")
        seen_trials.add(row["trial_id"])
        seen_rows.add(row_index)
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row, label, probability in zip(metadata, labels, values, strict=True):
            writer.writerow({**row, "success": int(label), "p_success": repr(float(probability)),
                             "predicted_success": int(probability >= 0.5)})


def _stream_hash(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _file_hash(path):
    with Path(path).open("rb") as stream:
        return _stream_hash(stream)


def _array_identity(values):
    array = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}:{array.shape}:".encode("ascii"))
    if array.flags.c_contiguous:
        digest.update(memoryview(array).cast("B"))
    else:
        for row in array:
            digest.update(memoryview(np.ascontiguousarray(row)).cast("B"))
    return digest.hexdigest()


def _identity(pipeline):
    classifier = pipeline.named_steps["classifier"]
    check_is_fitted(classifier)
    context = classifier.ensemble_generator_
    if (context.X_ is None or context.y_ is None or classifier.model_kv_cache_ is not None
            or classifier.kv_cache is not False):
        raise ValueError("Bundles require retained training context and disabled KV caching")
    return {
        "raw_features": list(FEATURES),
        "encoded_features": pipeline.named_steps["preprocessor"].get_feature_names_out().tolist(),
        "classes": _classes(classifier.classes_).tolist(),
        "context_rows": int(classifier.n_samples_in_),
        "context_features_sha256": _array_identity(context.X_),
        "context_labels_sha256": _array_identity(context.y_),
        "raw_context": pipeline.raw_context_identity_,
    }


def save_bundle(pipeline, path: Path, *, plan: dict, provenance: dict) -> dict:
    """Publish one new ZIP_STORED bundle, streaming weights through temporary files."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    identity = _identity(pipeline)
    with tempfile.TemporaryDirectory(prefix=".tabicl-bundle-", dir=path.parent) as directory:
        temporary = Path(directory)
        preprocessing = pipeline[:-1]
        preprocessing.raw_context_identity_ = pipeline.raw_context_identity_
        with (temporary / "preprocessing.pkl").open("xb") as stream:
            pickle.dump(preprocessing, stream, protocol=5)
        pipeline.named_steps["classifier"].save(
            temporary / "classifier.pkl", save_model_weights=True,
            save_training_data=True, save_kv_cache=False)
        manifest = {
            "schema_version": 1, "format": "trusted-tabicl-v2-bundle",
            "components": {name: {"sha256": _file_hash(temporary / name),
                                  "size_bytes": (temporary / name).stat().st_size}
                           for name in _COMPONENTS},
            "identity": identity, "plan": plan, "provenance": provenance,
            "persistence": {"save_model_weights": True, "save_training_data": True,
                            "save_kv_cache": False},
        }
        with zipfile.ZipFile(temporary / "bundle.zip", "x", compression=zipfile.ZIP_STORED) as archive:
            for name in _COMPONENTS:
                archive.write(temporary / name, arcname=name)
            archive.writestr("manifest.json", json.dumps(
                manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
        digest = _file_hash(temporary / "bundle.zip")
        size = (temporary / "bundle.zip").stat().st_size
        # Same-filesystem hard-link publication is atomic and never overwrites.
        os.link(temporary / "bundle.zip", path)
    return {"path": str(path), "sha256": digest, "size_bytes": size, "manifest": manifest}


def _manifest_json(content):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate manifest key: {key}")
            result[key] = value
        return result

    result = json.loads(content, object_pairs_hook=unique_pairs)
    json.dumps(result, allow_nan=False)
    if (not isinstance(result, dict) or result.get("schema_version") != 1
            or result.get("format") != "trusted-tabicl-v2-bundle"
            or result.get("persistence") != {"save_model_weights": True,
                                            "save_training_data": True, "save_kv_cache": False}
            or not isinstance(result.get("components"), dict)
            or set(result["components"]) != set(_COMPONENTS)):
        raise ValueError("Invalid TabICL bundle manifest")
    for component in result["components"].values():
        if (not isinstance(component, dict) or set(component) != {"sha256", "size_bytes"}
                or not isinstance(component["sha256"], str) or not _HASH.fullmatch(component["sha256"])
                or type(component["size_bytes"]) is not int or component["size_bytes"] < 1):
            raise ValueError("Invalid component identity")
    return result


def load_bundle(path: Path, *, expected_sha256: str) -> Pipeline:
    """Load ONLY independently trusted artifacts; a matching hash is not trust.

    Pickle can execute arbitrary code. This is not a safe generic model loader.
    Outer and every component hash are verified before either pickle is loaded.
    Embedded model weights reconstruct the CPU estimator without hub/cache access.
    """
    if not isinstance(expected_sha256, str) or not _HASH.fullmatch(expected_sha256):
        raise ValueError("A lowercase SHA-256 of the independently trusted bundle is required")
    with Path(path).open("rb") as source, tempfile.TemporaryDirectory(prefix="tabicl-load-") as directory:
        if _stream_hash(source) != expected_sha256:
            raise ValueError("Bundle SHA-256 mismatch")
        source.seek(0)
        temporary = Path(directory)
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            if (len(entries) != len(_ENTRIES) or {entry.filename for entry in entries} != _ENTRIES
                    or any(entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1
                           for entry in entries)):
                raise ValueError("Bundle must contain exactly the three unencrypted ZIP_STORED entries")
            if archive.getinfo("manifest.json").file_size > 1024 * 1024:
                raise ValueError("Bundle manifest exceeds one MiB")
            manifest = _manifest_json(archive.read("manifest.json"))
            for name in _COMPONENTS:
                expected = manifest["components"][name]
                if archive.getinfo(name).file_size != expected["size_bytes"]:
                    raise ValueError(f"Bundle component size mismatch: {name}")
                digest = hashlib.sha256()
                with archive.open(name) as component, (temporary / name).open("xb") as output:
                    for chunk in iter(lambda: component.read(1024 * 1024), b""):
                        output.write(chunk)
                        digest.update(chunk)
                if digest.hexdigest() != expected["sha256"]:
                    raise ValueError(f"Bundle component SHA-256 mismatch: {name}")
        _configure_threads(manifest["plan"])
        classifier_type = _classifier_type()
        with (temporary / "preprocessing.pkl").open("rb") as stream:
            preprocessing = pickle.load(stream)
        if (type(preprocessing) is not Pipeline
                or [name for name, _ in preprocessing.steps] != ["guard", "preprocessor"]
                or type(preprocessing.named_steps["guard"]) is not RawFeatureGuard):
            raise ValueError("Bundle does not contain the fitted guarded preprocessing pipeline")
        classifier = classifier_type.load(temporary / "classifier.pkl")
        if type(classifier) is not classifier_type:
            raise ValueError("Bundle classifier type differs from the trusted pipeline format")
        pipeline = Pipeline([*preprocessing.steps, ("classifier", classifier)])
        pipeline.raw_context_identity_ = preprocessing.raw_context_identity_
        if _identity(pipeline) != manifest["identity"]:
            raise ValueError("Bundle feature, class or context identity mismatch")
        return pipeline
