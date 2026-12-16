"""Copy the fixed reviewed-development asset bundle without executing its contents.

Integrity is not pickle safety or inference approval. The separate reviewed-model
registry remains the authority for any later deserialization. This module uses
only the standard library and never imports downloaded source.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "protocols/final_evaluation/lr_rf_development_assets.json"
REPOSITORY = "youseihuayu-wonderful/intelligent-grasping-course-project"
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_COMPONENT = re.compile(r"[A-Za-z0-9_.-]+\Z")
_RESERVED = frozenset(("CON", "PRN", "AUX", "NUL",
                       *(f"COM{i}" for i in range(1, 10)),
                       *(f"LPT{i}" for i in range(1, 10))))
_CHUNK = 1024 * 1024


def _relative_path(value, description):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{description} must be a portable relative path")
    parts = value.split("/")
    if any(not _COMPONENT.fullmatch(part) or part in {".", ".."}
           or part.endswith(".") or part.split(".", 1)[0].upper() in _RESERVED
           for part in parts):
        raise ValueError(f"{description} must be a portable relative path without traversal")
    return tuple(parts)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate asset-manifest key: {key}")
        result[key] = value
    return result


def _manifest():
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"),
                              object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Cannot read the fixed development asset manifest") from error
    if (not isinstance(manifest, dict)
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1
            or manifest.get("repository") != REPOSITORY
            or not isinstance(manifest.get("files"), list) or not manifest["files"]):
        raise ValueError("Invalid fixed development asset manifest")
    files = manifest["files"]
    paths = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("Asset entries must be objects")
        parts = _relative_path(entry.get("path"), "Asset path")
        _relative_path(entry.get("repository_path"), "Repository path")
        if len(parts) < 2 or parts[0] not in {"logistic_reference", "random_forest"}:
            raise ValueError("Asset path must belong to the fixed LR/RF bundle")
        revision, digest = entry.get("revision"), entry.get("sha256")
        if not isinstance(revision, str) or not _HEX40.fullmatch(revision):
            raise ValueError("Asset revision must be an immutable lowercase 40-hex commit")
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise ValueError("Asset SHA256 must be lowercase 64-hex")
        if type(entry.get("bytes")) is not int or entry["bytes"] <= 0:
            raise ValueError("Asset bytes must be a positive integer")
        expected_url = (f"https://raw.githubusercontent.com/{REPOSITORY}/"
                        f"{revision}/{entry['repository_path']}")
        if entry.get("url") != expected_url:
            raise ValueError("Asset URL must exactly identify the fixed repository/commit/path")
        folded = tuple(part.casefold() for part in parts)
        if folded in paths:
            raise ValueError("Duplicate or case-aliased asset path")
        paths.add(folded)
    for path in paths:
        if any(path[:length] in paths for length in range(1, len(path))):
            raise ValueError("Asset file/directory path collision")
    return files


def _cache_path(cache):
    try:
        supplied = Path(cache).expanduser().absolute()
        if supplied.is_symlink():
            raise ValueError("Cache root must not be a symlink")
        root = supplied.resolve()
    except (OSError, TypeError, RuntimeError) as error:
        raise ValueError("Cache must be an explicit external directory") from error
    checkout = ROOT.resolve()
    if root == checkout or checkout in root.parents or root in checkout.parents:
        raise ValueError("Cache must be outside the checkout and not its ancestor")
    if any((ancestor / ".git").exists() or (ancestor / ".git").is_symlink()
           for ancestor in (root, *root.parents)):
        raise ValueError("Cache must not be a checkout root or inside another checkout")
    return root


@contextmanager
def _directory(path, *, parent=None):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=parent)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _asset_parent(root, parts, *, create=False):
    current = os.dup(root)
    try:
        for part in parts[:-1]:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=current)
                except FileExistsError:
                    pass
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=current)
            os.close(current)
            current = following
        yield current
    finally:
        os.close(current)


def _inspect_cache(directory, allowed_files, allowed_directories, prefix=""):
    """Reject unrelated content and symlinks before downloading anything."""
    for name in os.listdir(directory):
        relative = f"{prefix}{name}"
        mode = os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode) and relative in allowed_directories:
            with _directory(name, parent=directory) as child:
                _inspect_cache(child, allowed_files, allowed_directories, relative + "/")
        elif not (stat.S_ISREG(mode) and relative in allowed_files):
            raise ValueError(f"Cache must be dedicated, with no symlinks or unrelated entries: {relative}")


def _verify(parent, entry):
    name = entry["path"].split("/")[-1]
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != entry["bytes"]:
            raise ValueError(f"Cached asset bytes mismatch: {entry['path']}")
        digest = hashlib.sha256()
        size = 0
        while chunk := stream.read(min(_CHUNK, entry["bytes"] + 1 - size)):
            size += len(chunk)
            digest.update(chunk)
            if size > entry["bytes"]:
                break
    if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Cached asset SHA256/bytes mismatch: {entry['path']}")
    return {"path": entry["path"], "sha256": digest.hexdigest(), "bytes": size}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        raise ValueError("Asset downloads must not redirect from their pinned URL")


def _open_url(url):
    request = Request(url, headers={"Accept-Encoding": "identity"})
    return build_opener(_NoRedirect()).open(request, timeout=30)


def _download(parent, entry):
    """Stage checked bytes, then publish with an exclusive, non-replacing link."""
    temporary = f".prepare-{secrets.token_hex(16)}"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=parent)
    try:
        with os.fdopen(descriptor, "wb") as output, _open_url(entry["url"]) as response:
            if response.geturl() != entry["url"] or response.status != 200:
                raise ValueError("Asset download did not return the pinned URL with HTTP 200")
            digest = hashlib.sha256()
            size = 0
            while chunk := response.read(min(_CHUNK, entry["bytes"] + 1 - size)):
                size += len(chunk)
                if size > entry["bytes"]:
                    raise ValueError(f"Downloaded asset bytes mismatch: {entry['path']}")
                digest.update(chunk)
                output.write(chunk)
            if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Downloaded asset SHA256/bytes mismatch: {entry['path']}")
        try:
            os.link(temporary, entry["path"].split("/")[-1], src_dir_fd=parent,
                    dst_dir_fd=parent, follow_symlinks=False)
        except FileExistsError:
            # Another writer wins only if its existing bytes pass the same checks.
            pass
        return _verify(parent, entry)
    finally:
        os.unlink(temporary, dir_fd=parent)


def prepare_models(cache, *, offline=False) -> dict:
    """Materialize fixed assets into an external dedicated cache, without approval.

    The cache parent must already exist. Existing files are verified before any
    download and are never overwritten, including on corruption. A failed new
    download leaves no final or staged file. Root ancestors are caller-controlled;
    root contents are traversed using no-follow directory descriptors.
    """
    required = ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")
    if not all(hasattr(os, name) for name in required) or os.open not in os.supports_dir_fd:
        raise ValueError("Asset preparation requires POSIX no-follow directory descriptors")
    files = _manifest()
    root = _cache_path(cache)
    allowed_files = {entry["path"] for entry in files}
    allowed_directories = {"/".join(parts[:length]) for path in allowed_files
                           for parts in (path.split("/"),)
                           for length in range(1, len(parts))}
    try:
        try:
            root.mkdir(mode=0o700)
        except FileExistsError:
            pass
        with _directory(root) as directory:
            _inspect_cache(directory, allowed_files, allowed_directories)
            records = {}
            missing = []
            for entry in files:
                try:
                    with _asset_parent(directory, entry["path"].split("/")) as parent:
                        records[entry["path"]] = _verify(parent, entry)
                except FileNotFoundError:
                    missing.append(entry)
            if missing and offline:
                raise ValueError(f"Offline cache is missing {len(missing)} pinned asset(s)")
            for entry in missing:
                with _asset_parent(directory, entry["path"].split("/"), create=True) as parent:
                    records[entry["path"]] = _download(parent, entry)
    except OSError as error:
        raise ValueError(f"Cannot prepare pinned assets in the dedicated cache: {error}") from error
    return {"model_root": str(root), "files": [records[entry["path"]] for entry in files],
            "file_count": len(files), "model_artifacts_deserialized": False,
            "inference_authorized_by_this_step": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path,
                        help="Dedicated external cache (parent directory must exist)")
    parser.add_argument("--offline", action="store_true", help="Verify cached bytes without network access")
    arguments = parser.parse_args(argv)
    try:
        result = prepare_models(arguments.cache_dir, offline=arguments.offline)
    except ValueError as error:
        parser.exit(1, f"Asset preparation failed: {error}\n")
    print(json.dumps({"file_count": result["file_count"],
                      "model_artifacts_deserialized": False,
                      "inference_authorized_by_this_step": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
