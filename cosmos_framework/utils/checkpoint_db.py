# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Database of released checkpoints.

The database maps checkpoint internal URIs to public URIs and associates metadata (e.g.
experiment name).

## Usage

Register a checkpoint:

```python
CheckpointConfig(
    uuid="0e8177cc-0db5-4cfd-a8a4-b820c772f4fc",
    s3=CheckpointDirS3(
        uri="s3://bucket/path/to/checkpoint",
    ),
    hf=CheckpointDirHf(
        repository="org/repo",
        revision="revision",
        subdirectory="path/to/checkpoint",
    ),
).register()
```

Checkpoints can be referenced by UUID, S3 URI, or local path. Optionally, use `get_checkpoint_uri` to validate and normalize the URI.

```python
# S3 URI
checkpoint_uri = get_checkpoint_uri("s3://bucket/path/to/checkpoint")
# UUID
checkpoint_uri = get_checkpoint_uri("0e8177cc-0db5-4cfd-a8a4-b820c772f4fc")
# Local path
checkpoint_uri = get_checkpoint_uri("/path/to/checkpoint", check_exists=True)
```

When the checkpoint is loaded, call 'download_checkpoint':

```python
from cosmos_framework.utils.flags import INTERNAL

if not INTERNAL:
    from cosmos_framework.utils.checkpoint_db import download_checkpoint

    checkpoint_uri = download_checkpoint(checkpoint_uri)

load_checkpoint(checkpoint_uri)
```
"""

import contextlib
import errno
import functools
import importlib
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Annotated, Callable, TypeAlias

import pydantic
from typing_extensions import Self, override

from cosmos_framework.utils import log
from cosmos_framework.utils.flags import EXPERIMENTAL_CHECKPOINTS, INTERNAL, StrEnum

_HF_CLI_PROJECT = Path(__file__).resolve().parents[1] / "checkpoint" / "hf_cli"
_COMMIT_HASH_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_DEFAULT_ENDPOINT = "https://huggingface.co"
_HF_STAGING_ENDPOINT = "https://hub-ci.huggingface.co"
_TREE_CACHE_FORMAT_VERSION = 1
_EXEC_SPAWN_ERRNOS = frozenset(
    {
        errno.ENOENT,
        errno.EACCES,
        errno.EPERM,
        errno.ENOEXEC,
        errno.ENOTDIR,
        errno.ELOOP,
    }
)
_HF_CLI_MARKER_ENTRY = (
    "import pathlib, sys; "
    "from huggingface_hub.cli.hf import main; "
    "pathlib.Path(sys.argv[1]).write_bytes(b'1'); "
    "sys.argv = ['hf', *sys.argv[2:]]; "
    "raise SystemExit(main())"
)


def _is_uuid(checkpoint_uri: str) -> bool:
    """Return True if the URI is a UUID."""
    try:
        uuid.UUID(str(checkpoint_uri))
        return True
    except ValueError:
        return False


def _is_path(checkpoint_uri: str) -> bool:
    """Return True if the URI is a local path."""
    return not ("://" in checkpoint_uri or _is_uuid(checkpoint_uri))


def normalize_uri(checkpoint_uri: str) -> str:
    """Normalize checkpoint URI."""
    checkpoint_uri = checkpoint_uri.rstrip("/")
    if checkpoint_uri.startswith("s3://"):
        checkpoint_uri = checkpoint_uri.removesuffix("/model")
    return checkpoint_uri


def sanitize_uri(checkpoint_uri: str) -> str:
    """Sanitize checkpoint URI."""
    checkpoint_uri = normalize_uri(checkpoint_uri)
    if checkpoint_uri.startswith("s3://"):
        checkpoint_uri = checkpoint_uri.removeprefix("s3://").split("/", 1)[1]
        checkpoint_uri = f"s3://bucket/{checkpoint_uri}"
    return checkpoint_uri


class _CheckpointUri(pydantic.BaseModel):
    """Config for checkpoint file/directory."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    metadata: dict = pydantic.Field(default_factory=dict)
    """File metadata.

    Only used for debugging.
    """


def _validate_s3_uri(uri: str) -> str:
    """Validate and normalize S3 URI."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}. Must start with 's3://'")
    return normalize_uri(uri)


S3Uri = Annotated[str, pydantic.AfterValidator(_validate_s3_uri)]


class _CheckpointS3(_CheckpointUri):
    """Config for checkpoint on S3."""

    uri: S3Uri
    """S3 URI."""


class CheckpointFileS3(_CheckpointS3):
    """Config for checkpoint file on S3."""


class CheckpointDirS3(_CheckpointS3):
    """Config for checkpoint directory on S3."""


CheckpointS3: TypeAlias = CheckpointFileS3 | CheckpointDirS3


def _is_env_true(value: str | None) -> bool:
    """Return True if an environment variable string represents an enabled boolean."""
    return value is not None and value.strip().upper() in {"1", "ON", "YES", "TRUE"}


def _is_hf_offline() -> bool:
    """Return True when Hugging Face offline mode is enabled in the live environment.

    Matches ``huggingface_hub.constants`` precedence: the first non-empty variable
    among ``HF_HUB_OFFLINE`` and ``TRANSFORMERS_OFFLINE`` determines offline mode.

    Note: If ``huggingface_hub`` was initially imported with ``HF_HUB_OFFLINE=1``,
    its process-global ``OfflineAdapter`` remains mounted on in-process HTTP sessions.
    """
    return _is_env_true(os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE"))


def _resolve_hf_cache_dir() -> str:
    """Resolve the Hugging Face Hub cache directory from the live environment.

    Matches ``huggingface_hub.constants`` precedence (``HF_HUB_CACHE`` ->
    ``HUGGINGFACE_HUB_CACHE`` -> ``<HF_HOME>/hub`` ->
    ``<XDG_CACHE_HOME>/huggingface/hub`` -> ``~/.cache/huggingface/hub``) without
    relying on constants frozen at initial ``huggingface_hub`` import time.
    """
    default_home = os.path.join(os.path.expanduser("~"), ".cache")
    hf_home = os.path.expandvars(
        os.path.expanduser(
            os.getenv(
                "HF_HOME",
                os.path.join(os.getenv("XDG_CACHE_HOME", default_home), "huggingface"),
            )
        )
    )
    default_cache_path = os.path.join(hf_home, "hub")
    legacy_cache = os.getenv("HUGGINGFACE_HUB_CACHE", default_cache_path)
    return os.path.expandvars(os.path.expanduser(os.getenv("HF_HUB_CACHE", legacy_cache)))


def _resolve_hf_endpoint() -> str:
    """Resolve the Hugging Face Hub endpoint URL from the live environment."""
    if _is_env_true(os.environ.get("HUGGINGFACE_CO_STAGING")):
        return _HF_STAGING_ENDPOINT
    endpoint = os.environ.get("HF_ENDPOINT")
    return endpoint.rstrip("/") if endpoint else _HF_DEFAULT_ENDPOINT


def _resolve_hf_token_arg() -> str | bool:
    """Resolve the ``token`` argument honoring live ``HF_HUB_DISABLE_IMPLICIT_TOKEN``.

    Note: When no token environment variable is set, ``huggingface_hub.utils.get_token``
    falls back to ``huggingface_hub.constants.HF_TOKEN_PATH`` resolved at import time.
    """
    if _is_env_true(os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN")):
        return False
    from huggingface_hub.utils import get_token

    cleaned_token = get_token()
    return cleaned_token if cleaned_token is not None else False


def _local_entry_not_found(message: str) -> FileNotFoundError:
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError

        return LocalEntryNotFoundError(message)
    except ImportError:
        return FileNotFoundError(message)


def _filter_paths(
    items: Iterable[str],
    *,
    allow_patterns: list[str] | None,
    ignore_patterns: list[str] | None,
) -> list[str]:
    try:
        from huggingface_hub.utils import filter_repo_objects

        return list(
            filter_repo_objects(
                items=items,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
            )
        )
    except ImportError:
        allow = [p + "*" if p.endswith("/") else p for p in allow_patterns] if allow_patterns is not None else None
        ignore = [p + "*" if p.endswith("/") else p for p in ignore_patterns] if ignore_patterns is not None else None
        out: list[str] = []
        for path in items:
            if allow is not None and not any(fnmatchcase(path, pat) for pat in allow):
                continue
            if ignore is not None and any(fnmatchcase(path, pat) for pat in ignore):
                continue
            out.append(path)
        return out


def _has_drive_prefix(segment: str) -> bool:
    return len(segment) >= 2 and segment[0].isalpha() and segment[1] == ":"


def _validate_hf_repository(repository: str) -> None:
    """Validate a Hugging Face repository ID before composing local cache paths."""
    if (
        not repository
        or repository.startswith("/")
        or repository.endswith("/")
        or "\\" in repository
        or "--" in repository
    ):
        raise ValueError(f"Invalid Hugging Face repository ID: {repository!r}")
    parts = repository.split("/")
    if not (1 <= len(parts) <= 2) or any(part in ("", ".", "..") or _has_drive_prefix(part) for part in parts):
        raise ValueError(f"Invalid Hugging Face repository ID: {repository!r}")
    with contextlib.suppress(ImportError):
        from huggingface_hub.utils import validate_repo_id

        validate_repo_id(repository)


def _normalize_repo_rel_path(
    raw: str,
    *,
    allow_empty: bool = False,
    strip_trailing_slash: bool = False,
    field_name: str = "path",
) -> str:
    """Validate and normalize a rooted POSIX relative path inside a repository."""
    if not isinstance(raw, str):
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    if raw == "" and allow_empty:
        return ""
    if not raw or raw.startswith("/") or "\\" in raw:
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    candidate = raw.rstrip("/") if strip_trailing_slash else raw
    if not candidate:
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    parts = candidate.split("/")
    if _has_drive_prefix(parts[0]) or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    return "/".join(parts)


def _validate_revision_parts(revision: str) -> list[str]:
    """Validate a git revision (SHA, branch, tag, or nested ref) into safe path segments."""
    if (
        not isinstance(revision, str)
        or not revision
        or revision.startswith("/")
        or revision.endswith("/")
        or "\\" in revision
    ):
        raise ValueError(f"Invalid Hugging Face revision: {revision!r}")
    parts = revision.split("/")
    if _has_drive_prefix(parts[0]) or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid Hugging Face revision: {revision!r}")
    return parts


def _validate_filter_pattern(pattern: str, *, field_name: str) -> str:
    """Validate an include/exclude glob pattern while preserving trailing slashes."""
    if not isinstance(pattern, str) or not pattern or pattern.startswith("/") or "\\" in pattern:
        raise ValueError(f"Invalid {field_name} pattern: {pattern!r}")
    stripped = pattern.rstrip("/")
    if not stripped:
        raise ValueError(f"Invalid {field_name} pattern: {pattern!r}")
    parts = stripped.split("/")
    if _has_drive_prefix(parts[0]) or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid {field_name} pattern: {pattern!r}")
    return pattern


def _is_literal_pattern(pattern: str) -> bool:
    """Return True if a filter pattern names a single literal file rather than a glob or directory."""
    return bool(pattern) and not pattern.endswith("/") and not any(ch in pattern for ch in ("*", "?", "["))


def _effective_dir_patterns(
    subdirectory: str,
    include: tuple[str, ...],
    exclude: tuple[str, ...],
) -> tuple[str, list[str], list[str]]:
    """Compute normalized ``subdirectory`` and effective repo-relative ``include``/``exclude`` patterns."""
    norm_subdir = _normalize_repo_rel_path(
        subdirectory,
        allow_empty=True,
        strip_trailing_slash=True,
        field_name="subdirectory",
    )
    raw_include = [_validate_filter_pattern(p, field_name="include") for p in include] or ["*"]
    raw_exclude = [_validate_filter_pattern(p, field_name="exclude") for p in exclude]
    if norm_subdir:
        eff_include = [posixpath.join(norm_subdir, p) for p in raw_include]
        eff_exclude = [posixpath.join(norm_subdir, p) for p in raw_exclude]
    else:
        eff_include = raw_include
        eff_exclude = raw_exclude
    return norm_subdir, eff_include, eff_exclude


def _repo_storage_folder(cache_dir: str, repository: str, repository_type: "RepositoryType") -> str:
    _validate_hf_repository(repository)
    try:
        from huggingface_hub.file_download import repo_folder_name

        folder_name = repo_folder_name(repo_id=repository, repo_type=repository_type.value)
    except ImportError:
        prefix = "datasets" if repository_type.value == "dataset" else "models"
        folder_name = "--".join([prefix, *repository.split("/")])
    return os.path.join(cache_dir, folder_name)


def _resolve_cached_commit_hash(
    storage_folder: str,
    revision: str,
    *,
    allow_mutable_refs: bool,
) -> str | None:
    """Resolve a cached commit SHA from an immutable hash or ``refs/<revision>``."""
    parts = _validate_revision_parts(revision)
    if _COMMIT_HASH_RE.fullmatch(revision):
        return revision
    if not allow_mutable_refs or os.path.islink(storage_folder):
        return None
    refs_root = os.path.join(storage_folder, "refs")
    cur = refs_root
    if os.path.islink(cur):
        return None
    for part in parts:
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return None
    if not os.path.isfile(cur):
        return None
    try:
        commit_hash = Path(cur).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return commit_hash if _COMMIT_HASH_RE.fullmatch(commit_hash) else None


def _write_cached_ref(storage_folder: str, revision: str, commit_hash: str) -> None:
    """Atomically record ``refs/<revision> -> commit_hash``, tolerating read-only caches."""
    if revision == commit_hash or _COMMIT_HASH_RE.fullmatch(revision) or os.path.islink(storage_folder):
        return
    parts = _validate_revision_parts(revision)
    refs_root = os.path.join(storage_folder, "refs")
    if os.path.islink(refs_root) or (os.path.lexists(refs_root) and not os.path.isdir(refs_root)):
        return
    cur = refs_root
    for part in parts[:-1]:
        cur = os.path.join(cur, part)
        if os.path.islink(cur) or (os.path.lexists(cur) and not os.path.isdir(cur)):
            return
    ref_path = os.path.join(cur, parts[-1])
    if os.path.islink(ref_path) or os.path.isdir(ref_path):
        return
    tmp_path: str | None = None
    try:
        os.makedirs(cur, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=cur, suffix=".tmp")
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
            handle.write(commit_hash)
        os.replace(tmp_path, ref_path)
        tmp_path = None
    except OSError as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
        log.debug(f"Ignored error updating Hugging Face ref {ref_path}: {exc}")


def _is_within_prefix(candidate_dir: str, prefix_dir: str) -> bool:
    try:
        abs_candidate = os.path.abspath(candidate_dir)
        abs_prefix = os.path.abspath(prefix_dir)
        return os.path.commonpath([abs_candidate, abs_prefix]) == abs_prefix
    except ValueError:
        return False


def _is_strictly_within_prefix(candidate_path: str, prefix_dir: str) -> bool:
    try:
        abs_candidate = os.path.abspath(candidate_path)
        abs_prefix = os.path.abspath(prefix_dir)
        return abs_candidate != abs_prefix and os.path.commonpath([abs_candidate, abs_prefix]) == abs_prefix
    except ValueError:
        return False


def _is_valid_snapshot_dir(storage_folder: str, commit_hash: str, norm_subdir: str = "") -> bool:
    """Verify ``snapshots/<commit_hash>[/<norm_subdir>]`` is a real directory inside ``storage_folder``."""
    if os.path.islink(storage_folder) or not os.path.isdir(storage_folder):
        return False
    snapshots_root = os.path.join(storage_folder, "snapshots")
    if os.path.islink(snapshots_root) or not os.path.isdir(snapshots_root):
        return False
    snapshot_folder = os.path.join(snapshots_root, commit_hash)
    if os.path.islink(snapshot_folder) or not os.path.isdir(snapshot_folder):
        return False
    real_storage = os.path.realpath(storage_folder)
    real_snapshot = os.path.realpath(snapshot_folder)
    if not _is_strictly_within_prefix(real_snapshot, os.path.join(real_storage, "snapshots")):
        return False
    if norm_subdir:
        cur = snapshot_folder
        for part in norm_subdir.split("/"):
            cur = os.path.join(cur, part)
            if os.path.islink(cur) or not os.path.isdir(cur):
                return False
        if not _is_strictly_within_prefix(os.path.realpath(cur), real_snapshot):
            return False
    return True


def _ensure_non_symlink_dir_if_exists(path: str, *, parent_realpath: str | None = None) -> None:
    if not os.path.lexists(path):
        return
    if os.path.islink(path) or not os.path.isdir(path):
        raise RuntimeError(f"Refusing to write into symlinked or non-directory Hugging Face cache path: {path!r}")
    if parent_realpath is not None and not _is_strictly_within_prefix(os.path.realpath(path), parent_realpath):
        raise RuntimeError(f"Hugging Face cache directory escapes parent root: {path!r}")


def _validate_cache_write_destination(
    *,
    cache_dir: str,
    storage_folder: str,
    commit_hash: str,
    revision: str,
    target_rel_files: Iterable[str],
    norm_subdir: str = "",
) -> None:
    """Validate existing cache containers and expected ancestors before running any transfer backend.

    Missing directories are valid on a cold cache; existing symlinks or non-directories along
    write destinations (``CACHEDIR.TAG``, ``storage_folder``, ``.locks``, ``blobs``, ``snapshots``,
    ``refs``, ``trees``, ``.no_exist``, or expected snapshot/negative-cache ancestors/entries)
    raise ``RuntimeError`` before transfer.
    """
    if os.path.lexists(cache_dir) and not os.path.isdir(cache_dir):
        raise RuntimeError(f"Hugging Face cache root is not a directory: {cache_dir!r}")
    real_cache_dir = os.path.realpath(cache_dir)

    cachedir_tag = os.path.join(cache_dir, "CACHEDIR.TAG")
    if os.path.lexists(cachedir_tag) and (os.path.islink(cachedir_tag) or os.path.isdir(cachedir_tag)):
        raise RuntimeError(f"Refusing to use invalid Hugging Face CACHEDIR.TAG entry: {cachedir_tag!r}")

    repo_folder = os.path.basename(os.path.abspath(storage_folder))
    locks_root = os.path.join(cache_dir, ".locks")
    _ensure_non_symlink_dir_if_exists(locks_root, parent_realpath=real_cache_dir)
    repo_locks = os.path.join(locks_root, repo_folder)
    _ensure_non_symlink_dir_if_exists(repo_locks, parent_realpath=os.path.join(real_cache_dir, ".locks"))
    if os.path.isdir(repo_locks):
        for lock_root, lock_dirs, lock_files in os.walk(repo_locks, followlinks=False):
            for entry_name in (*lock_dirs, *lock_files):
                candidate_lock = os.path.join(lock_root, entry_name)
                if os.path.islink(candidate_lock):
                    raise RuntimeError(f"Refusing to use symlinked Hugging Face lock entry: {candidate_lock!r}")

    if not os.path.lexists(storage_folder):
        return
    _ensure_non_symlink_dir_if_exists(storage_folder, parent_realpath=real_cache_dir)
    real_storage = os.path.realpath(storage_folder)

    for container in ("blobs", "snapshots", "refs", "trees", ".no_exist"):
        _ensure_non_symlink_dir_if_exists(os.path.join(storage_folder, container), parent_realpath=real_storage)

    blobs_dir = os.path.join(storage_folder, "blobs")
    real_blobs = os.path.join(real_storage, "blobs")
    if os.path.isdir(blobs_dir):
        with os.scandir(blobs_dir) as it:
            for entry in it:
                if entry.is_symlink() or entry.is_dir(follow_symlinks=False):
                    raise RuntimeError(
                        f"Refusing to write into Hugging Face cache with invalid blob entry: {entry.path!r}"
                    )

    trees_dir = os.path.join(storage_folder, "trees")
    if os.path.isdir(trees_dir):
        with os.scandir(trees_dir) as it:
            for entry in it:
                if entry.is_symlink() or entry.is_dir(follow_symlinks=False):
                    raise RuntimeError(
                        f"Refusing to write into Hugging Face cache with invalid tree entry: {entry.path!r}"
                    )

    refs_dir = os.path.join(storage_folder, "refs")
    if os.path.isdir(refs_dir):
        for ref_root, ref_dirs, ref_files in os.walk(refs_dir, followlinks=False):
            for entry_name in (*ref_dirs, *ref_files):
                candidate_ref = os.path.join(ref_root, entry_name)
                if os.path.islink(candidate_ref):
                    raise RuntimeError(f"Refusing to write into symlinked Hugging Face ref entry: {candidate_ref!r}")

    if revision != commit_hash and not _COMMIT_HASH_RE.fullmatch(revision):
        ref_parts = _validate_revision_parts(revision)
        cur_ref = refs_dir
        for part in ref_parts[:-1]:
            cur_ref = os.path.join(cur_ref, part)
            _ensure_non_symlink_dir_if_exists(cur_ref, parent_realpath=os.path.join(real_storage, "refs"))
        leaf_ref = os.path.join(cur_ref, ref_parts[-1])
        if os.path.lexists(leaf_ref) and (os.path.islink(leaf_ref) or os.path.isdir(leaf_ref)):
            raise RuntimeError(f"Refusing to write into invalid Hugging Face ref entry: {leaf_ref!r}")

    no_exist_dir = os.path.join(storage_folder, ".no_exist")
    if os.path.isdir(no_exist_dir):
        for ne_root, ne_dirs, ne_files in os.walk(no_exist_dir, followlinks=False):
            for entry_name in (*ne_dirs, *ne_files):
                candidate_ne = os.path.join(ne_root, entry_name)
                if os.path.islink(candidate_ne):
                    raise RuntimeError(
                        f"Refusing to write into Hugging Face negative cache with symlinked entry: {candidate_ne!r}"
                    )
        no_exist_commit = os.path.join(no_exist_dir, commit_hash)
        if os.path.lexists(no_exist_commit):
            _ensure_non_symlink_dir_if_exists(no_exist_commit, parent_realpath=os.path.join(real_storage, ".no_exist"))
            real_ne_commit = os.path.realpath(no_exist_commit)
            checked_ne_ancestors: set[str] = set()
            for rel_file in target_rel_files:
                parts = rel_file.split("/")
                cur_ne_dir = no_exist_commit
                for part in parts[:-1]:
                    cur_ne_dir = os.path.join(cur_ne_dir, part)
                    if cur_ne_dir not in checked_ne_ancestors:
                        _ensure_non_symlink_dir_if_exists(cur_ne_dir, parent_realpath=real_ne_commit)
                        checked_ne_ancestors.add(cur_ne_dir)
                ne_leaf = os.path.join(cur_ne_dir, parts[-1])
                if os.path.lexists(ne_leaf) and (os.path.islink(ne_leaf) or os.path.isdir(ne_leaf)):
                    raise RuntimeError(
                        f"Refusing to write into invalid Hugging Face negative-cache marker: {ne_leaf!r}"
                    )

    snapshot_folder = os.path.join(storage_folder, "snapshots", commit_hash)
    if not os.path.lexists(snapshot_folder):
        return
    _ensure_non_symlink_dir_if_exists(snapshot_folder, parent_realpath=os.path.join(real_storage, "snapshots"))
    real_snapshot = os.path.realpath(snapshot_folder)

    for snap_root, snap_dirs, snap_files in os.walk(snapshot_folder, followlinks=False):
        for dir_name in snap_dirs:
            candidate_dir = os.path.join(snap_root, dir_name)
            if os.path.islink(candidate_dir):
                raise RuntimeError(
                    f"Refusing to write into Hugging Face snapshot with symlinked directory: {candidate_dir!r}"
                )
        for file_name in snap_files:
            candidate_file = os.path.join(snap_root, file_name)
            if os.path.islink(candidate_file):
                real_target = os.path.realpath(candidate_file)
                if not (
                    _is_strictly_within_prefix(real_target, real_snapshot)
                    or _is_strictly_within_prefix(real_target, real_blobs)
                ):
                    raise RuntimeError(
                        f"Refusing to write into Hugging Face snapshot containing external symlink: {candidate_file!r}"
                    )

    if norm_subdir:
        cur_sub = snapshot_folder
        for part in norm_subdir.split("/"):
            cur_sub = os.path.join(cur_sub, part)
            _ensure_non_symlink_dir_if_exists(cur_sub, parent_realpath=real_snapshot)

    checked_ancestors: set[str] = set()
    for rel_file in target_rel_files:
        parts = rel_file.split("/")
        cur_dir = snapshot_folder
        for part in parts[:-1]:
            cur_dir = os.path.join(cur_dir, part)
            if cur_dir not in checked_ancestors:
                _ensure_non_symlink_dir_if_exists(cur_dir, parent_realpath=real_snapshot)
                checked_ancestors.add(cur_dir)
        leaf_path = os.path.join(cur_dir, parts[-1])
        if not os.path.lexists(leaf_path):
            continue
        if os.path.islink(leaf_path):
            real_target = os.path.realpath(leaf_path)
            if not (
                _is_strictly_within_prefix(real_target, real_snapshot)
                or _is_strictly_within_prefix(real_target, real_blobs)
            ):
                raise RuntimeError(f"Refusing to write over external symlink in Hugging Face snapshot: {leaf_path!r}")
        elif os.path.isdir(leaf_path):
            raise RuntimeError(f"Expected file path in Hugging Face snapshot is an existing directory: {leaf_path!r}")


def _is_valid_repo_cached_file(storage_folder: str, commit_hash: str, norm_rel_path: str) -> bool:
    """Verify ``snapshots/<commit_hash>/<norm_rel_path>`` resolves to a regular file inside this repo's cache."""
    parts = norm_rel_path.split("/")
    parent_subdir = "/".join(parts[:-1])
    if not _is_valid_snapshot_dir(storage_folder, commit_hash, parent_subdir):
        return False
    pointer_path = os.path.join(storage_folder, "snapshots", commit_hash, *parts)
    if not os.path.isfile(pointer_path):
        return False
    real_storage = os.path.realpath(storage_folder)
    real_snapshot = os.path.join(real_storage, "snapshots", commit_hash)
    real_target = os.path.realpath(pointer_path)
    if _is_strictly_within_prefix(real_target, real_snapshot):
        return True
    blobs_dir = os.path.join(storage_folder, "blobs")
    if os.path.islink(blobs_dir) or not os.path.isdir(blobs_dir):
        return False
    return _is_strictly_within_prefix(real_target, os.path.join(real_storage, "blobs"))


def _matches_expected_pointer_path(reported_path: str, expected_pointer_path: str) -> bool:
    """Verify a backend-returned file path identifies ``expected_pointer_path`` inside ``snapshots/<sha>``."""
    abs_reported = os.path.abspath(reported_path)
    abs_expected = os.path.abspath(expected_pointer_path)
    if os.path.basename(abs_reported) != os.path.basename(abs_expected):
        return False
    reported_parent = os.path.dirname(abs_reported)
    expected_parent = os.path.dirname(abs_expected)
    if not os.path.isdir(reported_parent) or not os.path.isdir(expected_parent):
        return False
    return os.path.realpath(reported_parent) == os.path.realpath(expected_parent)


def _matches_expected_snapshot_dir(reported_snapshot: str, expected_snapshot_folder: str) -> bool:
    """Verify a backend-returned snapshot directory identifies ``expected_snapshot_folder``."""
    abs_reported = os.path.abspath(reported_snapshot)
    abs_expected = os.path.abspath(expected_snapshot_folder)
    if os.path.islink(abs_reported) or os.path.islink(abs_expected):
        return False
    if not os.path.isdir(abs_reported) or not os.path.isdir(abs_expected):
        return False
    return os.path.realpath(abs_reported) == os.path.realpath(abs_expected)


def _read_cached_repo_tree(storage_folder: str, commit_hash: str) -> dict[str, int] | None:
    """Read and validate ``<storage_folder>/trees/<commit_hash>.json`` (format v1).

    Returns a mapping from normalized repo-relative POSIX paths to expected file sizes in bytes.
    """
    if os.path.islink(storage_folder):
        log.warning(f"Ignoring symlinked Hugging Face storage folder {storage_folder}")
        return None
    trees_dir = os.path.join(storage_folder, "trees")
    tree_path = os.path.join(trees_dir, f"{commit_hash}.json")
    if os.path.islink(trees_dir) or os.path.islink(tree_path):
        log.warning(f"Ignoring symlinked Hugging Face tree cache {tree_path}")
        return None
    try:
        with open(tree_path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning(f"Ignoring unreadable Hugging Face tree cache {tree_path}: {exc}")
        return None

    if (
        not isinstance(data, dict)
        or type(data.get("format_version")) is not int
        or data["format_version"] != _TREE_CACHE_FORMAT_VERSION
        or not isinstance(data.get("files"), dict)
    ):
        log.warning(f"Ignoring unsupported Hugging Face tree cache {tree_path}")
        return None

    validated_files: dict[str, int] = {}
    for raw_rel_path, info in data["files"].items():
        try:
            norm_path = _normalize_repo_rel_path(raw_rel_path, field_name="tree file")
        except ValueError as exc:
            log.warning(f"Ignoring invalid path in Hugging Face tree cache {tree_path}: {exc}")
            return None
        if (
            not isinstance(info, dict)
            or type(info.get("size")) is not int
            or info["size"] < 0
            or not isinstance(info.get("blob_id"), str)
            or not info["blob_id"]
        ):
            log.warning(f"Ignoring malformed entry for {norm_path!r} in Hugging Face tree cache {tree_path}")
            return None
        validated_files[norm_path] = info["size"]
    return validated_files


def _scan_snapshot_entries(storage_folder: str, commit_hash: str) -> tuple[list[str], list[str]]:
    """Return ``(valid_files, invalid_link_probes)`` as repo-relative POSIX paths."""
    if not _is_valid_snapshot_dir(storage_folder, commit_hash):
        return [], []
    snapshot_folder = os.path.join(storage_folder, "snapshots", commit_hash)
    real_storage = os.path.realpath(storage_folder)
    real_snapshot = os.path.join(real_storage, "snapshots", commit_hash)
    blobs_dir = os.path.join(storage_folder, "blobs")
    real_blobs = (
        os.path.join(real_storage, "blobs") if (not os.path.islink(blobs_dir) and os.path.isdir(blobs_dir)) else None
    )

    valid_files: list[str] = []
    invalid_probes: list[str] = []
    for root, dirnames, filenames in os.walk(snapshot_folder, followlinks=False):
        rel_root = os.path.relpath(root, snapshot_folder)
        posix_root = "" if rel_root == "." else rel_root.replace(os.sep, "/")
        kept_dirs: list[str] = []
        for dirname in dirnames:
            full_dir = os.path.join(root, dirname)
            rel_dir = f"{posix_root}/{dirname}" if posix_root else dirname
            if os.path.islink(full_dir):
                invalid_probes.append(rel_dir)
                invalid_probes.append(f"{rel_dir}/__invalid_symlink__")
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in filenames:
            full_file = os.path.join(root, filename)
            rel_file = f"{posix_root}/{filename}" if posix_root else filename
            if os.path.islink(full_file):
                if not os.path.isfile(full_file):
                    invalid_probes.append(rel_file)
                else:
                    real_target = os.path.realpath(full_file)
                    in_snapshot = _is_strictly_within_prefix(real_target, real_snapshot)
                    in_blobs = real_blobs is not None and _is_strictly_within_prefix(real_target, real_blobs)
                    if in_snapshot or in_blobs:
                        valid_files.append(rel_file)
                    else:
                        invalid_probes.append(rel_file)
            elif os.path.isfile(full_file):
                valid_files.append(rel_file)
    return valid_files, invalid_probes


def _selected_dangling_links(
    dangling_probes: list[str],
    *,
    eff_include: list[str],
    eff_exclude: list[str],
) -> list[str]:
    if not dangling_probes:
        return []
    return _filter_paths(
        dangling_probes,
        allow_patterns=eff_include,
        ignore_patterns=eff_exclude or None,
    )


def _find_size_mismatched_files(
    snapshot_folder: str,
    expected_files: Iterable[str],
    inventory_files: Mapping[str, int | None],
) -> list[str]:
    """Return selected files present in ``snapshot_folder`` whose actual byte size disagrees with ``inventory_files``."""
    mismatched: list[str] = []
    for rel_path in expected_files:
        expected_size = inventory_files.get(rel_path)
        if expected_size is None:
            continue
        file_path = os.path.join(snapshot_folder, *rel_path.split("/"))
        if not os.path.isfile(file_path):
            continue
        try:
            actual_size = os.path.getsize(file_path)
        except OSError:
            mismatched.append(rel_path)
            continue
        if actual_size != expected_size:
            mismatched.append(rel_path)
    return mismatched


def _verify_snapshot_against_inventory(
    *,
    storage_folder: str,
    commit_hash: str,
    norm_subdir: str,
    target_folder: str,
    inventory_files: Mapping[str, int | None] | Iterable[str],
    eff_include: list[str],
    eff_exclude: list[str],
) -> tuple[bool, str]:
    """Verify ``snapshots/<commit_hash>`` satisfies the selected files and expected sizes of ``inventory_files``."""
    size_map: Mapping[str, int | None] = inventory_files if isinstance(inventory_files, Mapping) else {}
    all_inventory_paths = (
        list(inventory_files.keys()) if isinstance(inventory_files, Mapping) else list(inventory_files)
    )
    expected_files = _filter_paths(
        all_inventory_paths,
        allow_patterns=eff_include,
        ignore_patterns=eff_exclude or None,
    )
    if not expected_files:
        return False, f"no files match include={eff_include!r} exclude={eff_exclude!r}"
    if not _is_valid_snapshot_dir(storage_folder, commit_hash, norm_subdir):
        return False, f"snapshot target directory {target_folder!r} is missing or invalid"
    valid_files, invalid_probes = _scan_snapshot_entries(storage_folder, commit_hash)
    bad_links = _selected_dangling_links(invalid_probes, eff_include=eff_include, eff_exclude=eff_exclude)
    if bad_links:
        return False, f"invalid or dangling cached symlink(s) detected: {bad_links[:3]!r}"
    valid_set = set(valid_files)
    missing = [rel_path for rel_path in expected_files if rel_path not in valid_set]
    if missing:
        return False, f"missing {len(missing)} expected file(s), e.g. {missing[:3]!r}"
    snapshot_folder = os.path.join(storage_folder, "snapshots", commit_hash)
    for rel_path in expected_files:
        expected_size = size_map.get(rel_path)
        if expected_size is None:
            continue
        file_path = os.path.join(snapshot_folder, *rel_path.split("/"))
        try:
            actual_size = os.path.getsize(file_path)
        except OSError as exc:
            return False, f"cannot stat cached file {rel_path!r}: {exc}"
        if actual_size != expected_size:
            return (
                False,
                f"size mismatch for {rel_path!r}: expected {expected_size} bytes, got {actual_size} bytes",
            )
    return True, ""


def _try_resolve_provably_complete_cached_dir(
    *,
    storage_folder: str,
    revision: str,
    allow_mutable_refs: bool,
    norm_subdir: str,
    eff_include: list[str],
    eff_exclude: list[str],
) -> str | None:
    """Return ``target_folder`` only when local cache completeness can be proven."""
    commit_hash = _resolve_cached_commit_hash(storage_folder, revision, allow_mutable_refs=allow_mutable_refs)
    if commit_hash is None:
        return None
    snapshot_folder = os.path.join(storage_folder, "snapshots", commit_hash)
    target_folder = os.path.join(snapshot_folder, *norm_subdir.split("/")) if norm_subdir else snapshot_folder
    tree_files = _read_cached_repo_tree(storage_folder, commit_hash)
    if tree_files is not None:
        ok, _ = _verify_snapshot_against_inventory(
            storage_folder=storage_folder,
            commit_hash=commit_hash,
            norm_subdir=norm_subdir,
            target_folder=target_folder,
            inventory_files=tree_files,
            eff_include=eff_include,
            eff_exclude=eff_exclude,
        )
        return target_folder if ok else None

    # Without a tree manifest, completeness is only provable when the effective
    # filter names a single unambiguous literal file (e.g. include=("config.json",)).
    if len(eff_include) == 1 and _is_literal_pattern(eff_include[0]):
        literal_path = _normalize_repo_rel_path(eff_include[0], field_name="include")
        selected_literal = _filter_paths(
            [literal_path],
            allow_patterns=eff_include,
            ignore_patterns=eff_exclude or None,
        )
        if not selected_literal:
            return None
        if not _is_valid_snapshot_dir(storage_folder, commit_hash, norm_subdir):
            return None
        valid_files, invalid_probes = _scan_snapshot_entries(storage_folder, commit_hash)
        if _selected_dangling_links(invalid_probes, eff_include=eff_include, eff_exclude=eff_exclude):
            return None
        if literal_path in set(valid_files):
            return target_folder
    return None


def _resolve_offline_cached_dir(
    *,
    repository: str,
    revision: str,
    cache_dir: str,
    storage_folder: str,
    norm_subdir: str,
    eff_include: list[str],
    eff_exclude: list[str],
) -> str:
    """Resolve a directory checkpoint strictly from local cache in explicit offline mode.

    When ``trees/<commit_hash>.json`` is absent (legacy caches), arbitrary remote
    wildcard completeness cannot be proven offline; we enforce directory existence,
    zero selected dangling/external symlinks, singleton literal presence, shard completeness
    for any selected ``*.safetensors.index.json``, and at least one selected file.
    """
    commit_hash = _resolve_cached_commit_hash(storage_folder, revision, allow_mutable_refs=True)
    if commit_hash is None:
        raise _local_entry_not_found(
            f"Cannot find cached revision {revision!r} for {repository!r} in {cache_dir!r} while offline."
        )
    snapshot_folder = os.path.join(storage_folder, "snapshots", commit_hash)
    target_folder = os.path.join(snapshot_folder, *norm_subdir.split("/")) if norm_subdir else snapshot_folder
    tree_files = _read_cached_repo_tree(storage_folder, commit_hash)
    if tree_files is not None:
        ok, reason = _verify_snapshot_against_inventory(
            storage_folder=storage_folder,
            commit_hash=commit_hash,
            norm_subdir=norm_subdir,
            target_folder=target_folder,
            inventory_files=tree_files,
            eff_include=eff_include,
            eff_exclude=eff_exclude,
        )
        if not ok:
            raise _local_entry_not_found(
                f"Cached snapshot {commit_hash} for {repository!r} is incomplete while offline: {reason}."
            )
        return target_folder

    if not _is_valid_snapshot_dir(storage_folder, commit_hash, norm_subdir):
        raise _local_entry_not_found(
            f"Cached snapshot directory {target_folder!r} for {repository!r}@{revision} is missing or invalid while offline."
        )
    valid_files, invalid_probes = _scan_snapshot_entries(storage_folder, commit_hash)
    bad_links = _selected_dangling_links(invalid_probes, eff_include=eff_include, eff_exclude=eff_exclude)
    if bad_links:
        raise _local_entry_not_found(
            f"Cached snapshot {commit_hash} for {repository!r} contains invalid or dangling symlink(s): {bad_links[:3]!r}."
        )
    valid_set = set(valid_files)
    if len(eff_include) == 1 and _is_literal_pattern(eff_include[0]):
        literal_path = _normalize_repo_rel_path(eff_include[0], field_name="include")
        selected_literal = _filter_paths(
            [literal_path],
            allow_patterns=eff_include,
            ignore_patterns=eff_exclude or None,
        )
        if not selected_literal or literal_path not in valid_set:
            raise _local_entry_not_found(
                f"Required file {literal_path!r} is missing from cached snapshot {commit_hash} for {repository!r}."
            )

    selected_valid = _filter_paths(
        valid_files,
        allow_patterns=eff_include,
        ignore_patterns=eff_exclude or None,
    )
    for rel_path in selected_valid:
        if not rel_path.endswith(".safetensors.index.json"):
            continue
        index_file = os.path.join(snapshot_folder, *rel_path.split("/"))
        try:
            with open(index_file, encoding="utf-8") as handle:
                index_data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise _local_entry_not_found(
                f"Corrupted safetensors index {rel_path!r} in cached snapshot {commit_hash} for {repository!r}: {exc}"
            ) from exc
        weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if not isinstance(weight_map, dict) or not all(isinstance(v, str) for v in weight_map.values()):
            raise _local_entry_not_found(
                f"Malformed weight_map in cached safetensors index {rel_path!r} for {repository!r}."
            )
        index_dir = posixpath.dirname(rel_path)
        for shard_name in sorted(set(weight_map.values())):
            try:
                norm_shard = _normalize_repo_rel_path(shard_name, field_name="safetensors shard")
            except ValueError as exc:
                raise _local_entry_not_found(
                    f"Invalid shard path {shard_name!r} in cached index {rel_path!r} for {repository!r}."
                ) from exc
            shard_rel = posixpath.join(index_dir, norm_shard) if index_dir else norm_shard
            if (
                _filter_paths(
                    [shard_rel],
                    allow_patterns=eff_include,
                    ignore_patterns=eff_exclude or None,
                )
                and shard_rel not in valid_set
            ):
                raise _local_entry_not_found(
                    f"Missing shard {shard_rel!r} referenced by {rel_path!r} in cached snapshot {commit_hash} for {repository!r}."
                )

    if not selected_valid:
        raise _local_entry_not_found(
            f"No cached files match include={eff_include!r} exclude={eff_exclude!r} in snapshot {commit_hash} for {repository!r}."
        )
    return target_folder


def _try_resolve_cached_file(
    *,
    storage_folder: str,
    revision: str,
    norm_filename: str,
    allow_mutable_refs: bool,
) -> str | None:
    commit_hash = _resolve_cached_commit_hash(storage_folder, revision, allow_mutable_refs=allow_mutable_refs)
    if commit_hash is None:
        return None
    if not _is_valid_repo_cached_file(storage_folder, commit_hash, norm_filename):
        return None
    pointer_path = os.path.join(storage_folder, "snapshots", commit_hash, *norm_filename.split("/"))
    tree_inventory = _read_cached_repo_tree(storage_folder, commit_hash)
    if tree_inventory is not None:
        expected_size = tree_inventory.get(norm_filename)
        if expected_size is None:
            return None
        try:
            actual_size = os.path.getsize(pointer_path)
        except OSError:
            return None
        if actual_size != expected_size:
            return None
    return pointer_path


def _is_pure_connectivity_error(err: BaseException) -> bool:
    import requests
    from huggingface_hub.errors import OfflineModeIsEnabled

    if isinstance(err, (requests.exceptions.SSLError, requests.exceptions.ProxyError)):
        return False
    return isinstance(err, (requests.exceptions.ConnectionError, requests.exceptions.Timeout, OfflineModeIsEnabled))


def _iter_uv_candidates() -> list[str]:
    """Return executable ``uv`` candidates in priority order (active interpreter -> uv pkg -> PATH)."""
    uv_exe = "uv.exe" if os.name == "nt" else "uv"
    raw_candidates: list[str] = []

    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    raw_candidates.append(os.path.join(exe_dir, uv_exe))

    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir and _is_within_prefix(scripts_dir, sys.prefix):
        raw_candidates.append(os.path.join(scripts_dir, uv_exe))

    try:
        uv_mod = importlib.import_module("uv")
        find_uv_bin = getattr(uv_mod, "find_uv_bin", None)
        if callable(find_uv_bin):
            found_uv = find_uv_bin()
            if isinstance(found_uv, str):
                raw_candidates.append(found_uv)
    except (ImportError, FileNotFoundError, OSError):
        pass

    path_uv = shutil.which("uv")
    path_uv_real = os.path.realpath(path_uv) if path_uv and os.path.isfile(path_uv) else None
    if path_uv:
        raw_candidates.append(path_uv)

    seen_realpaths: set[str] = set()
    resolved: list[str] = []
    for candidate in raw_candidates:
        if not candidate or not os.path.isfile(candidate) or not os.access(candidate, os.X_OK):
            continue
        real_candidate = os.path.realpath(candidate)
        if real_candidate in seen_realpaths:
            continue
        seen_realpaths.add(real_candidate)
        if path_uv_real is not None and real_candidate == path_uv_real:
            resolved.append("uv")
        else:
            resolved.append(candidate)
    return resolved


def _hf_download(cmd_args: list[str]) -> str:
    """Run Hugging Face CLI download command and return the local path.

    Uses a separately locked Hugging Face CLI because the dependency in the
    application environment is too old and not robust. By default, each call
    uses an isolated environment so this also works from read-only installs.
    Callers that make repeated downloads can set
    ``IMAGINAIRE_HF_CLI_ENVIRONMENT`` to reuse a dedicated environment.
    """
    is_rank0 = os.environ.get("RANK", "0") == "0"
    hf_cli_environment = os.environ.get("IMAGINAIRE_HF_CLI_ENVIRONMENT")
    candidates = _iter_uv_candidates()
    uv_bin = candidates[0] if candidates else "uv"
    cmd = [
        uv_bin,
        "run",
    ]
    if hf_cli_environment is None:
        cmd.append("--isolated")
    cmd.extend(
        [
            "--project",
            str(_HF_CLI_PROJECT),
            "--locked",
            "--no-default-groups",
            "hf",
            "download",
            "--format=json",
            *cmd_args,
        ]
    )
    log.info(f"{shlex.join(cmd)}")
    env = None
    if hf_cli_environment is not None:
        env = os.environ | {"UV_PROJECT_ENVIRONMENT": hf_cli_environment}
    output = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=None if is_rank0 else subprocess.PIPE,
        text=True,
        check=True,
        env=env,
    )
    return json.loads(output.stdout)["path"]


def _run_hf_cli_transfer(cmd_args: list[str], *, uv_executable: str) -> str:
    """Run locked HF CLI download with a same-invocation startup marker."""
    is_rank0 = os.environ.get("RANK", "0") == "0"
    hf_cli_environment = os.environ.get("IMAGINAIRE_HF_CLI_ENVIRONMENT")
    env = None
    if hf_cli_environment is not None:
        env = os.environ | {"UV_PROJECT_ENVIRONMENT": hf_cli_environment}

    with tempfile.TemporaryDirectory() as marker_dir:
        marker_path = os.path.join(marker_dir, "hf_started")
        cmd = [
            uv_executable,
            "run",
        ]
        if hf_cli_environment is None:
            cmd.append("--isolated")
        cmd.extend(
            [
                "--project",
                str(_HF_CLI_PROJECT),
                "--locked",
                "--no-default-groups",
                "python",
                "-c",
                _HF_CLI_MARKER_ENTRY,
                marker_path,
                "download",
                "--format=json",
                *cmd_args,
            ]
        )
        log.info(
            f"{shlex.join([uv_executable, 'run', *(['--isolated'] if hf_cli_environment is None else []), '--project', str(_HF_CLI_PROJECT), '--locked', '--no-default-groups', 'hf', 'download', '--format=json', *cmd_args])}"
        )
        try:
            output = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=None if is_rank0 else subprocess.PIPE,
                text=True,
                check=True,
                env=env,
            )
        except subprocess.CalledProcessError as err:
            err._hf_cli_started = os.path.isfile(marker_path)  # type: ignore[attr-defined]
            raise
    try:
        parsed = json.loads(output.stdout)
        path = parsed["path"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Invalid JSON output from Hugging Face CLI helper: {output.stdout!r}") from exc
    if not isinstance(path, str) or not path:
        raise RuntimeError(f"Invalid path returned by Hugging Face CLI helper: {output.stdout!r}")
    return path


def _transfer_with_cli_or_sdk(
    cmd_args: list[str],
    *,
    sdk_transfer: Callable[[], str],
) -> str:
    """Transfer using locked ``uv`` HF CLI when available, falling back to ``sdk_transfer`` on bootstrap/spawn failure."""
    if sys.platform == "win32":
        # The hf CLI is a Click program, and on Windows Click expands glob patterns in its own
        # argv. `--include *` then reaches the CLI as the file names of the working directory,
        # and a pattern such as `*.bin` is expanded whenever it matches a file there. The SDK
        # call takes the patterns as Python values, so Windows transfers with it directly.
        return sdk_transfer()
    for uv_bin in _iter_uv_candidates():
        try:
            return _run_hf_cli_transfer(cmd_args, uv_executable=uv_bin)
        except OSError as err:
            if err.errno not in _EXEC_SPAWN_ERRNOS:
                raise
            log.warning(f"Unable to execute uv binary {uv_bin!r} ({err}); trying fallback.")
        except subprocess.CalledProcessError as err:
            if getattr(err, "_hf_cli_started", False):
                raise
            log.warning(
                f"uv helper bootstrap failed before starting hf ({uv_bin!r}, exit code {err.returncode}); trying fallback."
            )
    return sdk_transfer()


class RepositoryType(StrEnum):
    """Repository type."""

    MODEL = "model"
    """Model repository."""
    DATASET = "dataset"
    """Dataset repository."""


class _CheckpointHf(_CheckpointUri, ABC):
    """Config for checkpoint on Hugging Face."""

    repository: str
    """Repository id (organization/repository)."""
    repository_type: RepositoryType = RepositoryType.MODEL
    """Repository type."""
    revision: str
    """Git revision id which can be a branch name, a tag, or a commit hash."""

    _path: str | None = None
    """Local path."""

    @abstractmethod
    def _download(self) -> str: ...

    def download(self) -> str:
        """Download checkpoint and return the local path."""
        if self._path is None:
            self._path = self._download()
        return self._path


class CheckpointFileHf(_CheckpointHf):
    """Config for checkpoint file on Hugging Face."""

    filename: str
    """File name."""

    @override
    def _download(self) -> str:
        """Download checkpoint and return the local path."""
        norm_filename = _normalize_repo_rel_path(self.filename, field_name="filename")
        _validate_revision_parts(self.revision)
        cache_dir = _resolve_hf_cache_dir()
        storage_folder = _repo_storage_folder(cache_dir, self.repository, self.repository_type)
        offline = _is_hf_offline()

        cached_file = _try_resolve_cached_file(
            storage_folder=storage_folder,
            revision=self.revision,
            norm_filename=norm_filename,
            allow_mutable_refs=offline,
        )
        if cached_file is not None:
            return cached_file
        if offline:
            raise _local_entry_not_found(
                f"Cannot find cached file {norm_filename!r} for {self.repository!r}@{self.revision} in {cache_dir!r} while offline."
            )

        from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

        endpoint = _resolve_hf_endpoint()
        token_arg = _resolve_hf_token_arg()
        file_url = hf_hub_url(
            repo_id=self.repository,
            filename=norm_filename,
            repo_type=self.repository_type.value,
            revision=self.revision,
            endpoint=endpoint,
        )
        try:
            meta = get_hf_file_metadata(url=file_url, token=token_arg, endpoint=endpoint)
        except Exception as err:
            if _is_pure_connectivity_error(err):
                fallback_file = _try_resolve_cached_file(
                    storage_folder=storage_folder,
                    revision=self.revision,
                    norm_filename=norm_filename,
                    allow_mutable_refs=True,
                )
                if fallback_file is not None:
                    log.warning(
                        f"Hugging Face Hub unreachable ({err}); using cached file for {self.repository!r}@{self.revision}."
                    )
                    return fallback_file
            raise

        commit_hash = meta.commit_hash
        if not isinstance(commit_hash, str) or not _COMMIT_HASH_RE.fullmatch(commit_hash):
            raise RuntimeError(
                f"Invalid or missing commit hash header {commit_hash!r} from Hugging Face Hub for {self.repository!r}@{self.revision}."
            )
        if _COMMIT_HASH_RE.fullmatch(self.revision) and commit_hash != self.revision:
            raise RuntimeError(
                f"Mismatched commit hash {commit_hash!r} returned for pinned revision {self.revision!r} of {self.repository!r}."
            )

        pointer_path = os.path.join(storage_folder, "snapshots", commit_hash, *norm_filename.split("/"))
        raw_meta_size = getattr(meta, "size", None)
        expected_size: int | None = raw_meta_size if type(raw_meta_size) is int and raw_meta_size >= 0 else None
        if expected_size is None:
            tree_inventory = _read_cached_repo_tree(storage_folder, commit_hash)
            if tree_inventory is not None:
                expected_size = tree_inventory.get(norm_filename)

        cached_valid = _is_valid_repo_cached_file(storage_folder, commit_hash, norm_filename)
        force_download = False
        if cached_valid:
            if expected_size is None:
                _write_cached_ref(storage_folder, self.revision, commit_hash)
                return pointer_path
            try:
                actual_size = os.path.getsize(pointer_path)
            except OSError:
                actual_size = -1
            if actual_size == expected_size:
                _write_cached_ref(storage_folder, self.revision, commit_hash)
                return pointer_path
            force_download = True

        _validate_cache_write_destination(
            cache_dir=cache_dir,
            storage_folder=storage_folder,
            commit_hash=commit_hash,
            revision=self.revision,
            target_rel_files=[norm_filename],
        )
        if force_download and os.path.lexists(pointer_path):
            os.unlink(pointer_path)

        cmd_args = [
            self.repository,
            "--repo-type",
            self.repository_type.value,
            "--revision",
            commit_hash,
            "--cache-dir",
            cache_dir,
            *(["--force-download"] if force_download else []),
            norm_filename,
        ]
        transferred_path = _transfer_with_cli_or_sdk(
            cmd_args,
            sdk_transfer=lambda: hf_hub_download(
                repo_id=self.repository,
                filename=norm_filename,
                repo_type=self.repository_type.value,
                revision=commit_hash,
                cache_dir=cache_dir,
                token=token_arg,
                endpoint=endpoint,
                force_download=force_download,
            ),
        )
        if not _matches_expected_pointer_path(transferred_path, pointer_path):
            raise FileNotFoundError(
                f"Backend returned unexpected file path {transferred_path!r} (expected {pointer_path!r}) for {self.repository!r}@{commit_hash}."
            )
        if not _is_valid_repo_cached_file(storage_folder, commit_hash, norm_filename):
            raise FileNotFoundError(
                f"Downloaded file {norm_filename!r} for {self.repository!r}@{commit_hash} is missing or invalid at {pointer_path!r}."
            )
        if expected_size is not None:
            try:
                actual_size = os.path.getsize(pointer_path)
            except OSError as exc:
                raise FileNotFoundError(
                    f"Cannot stat downloaded file {norm_filename!r} at {pointer_path!r}: {exc}"
                ) from exc
            if actual_size != expected_size:
                raise FileNotFoundError(
                    f"Downloaded file {norm_filename!r} for {self.repository!r}@{commit_hash} has size mismatch: "
                    f"expected {expected_size} bytes, got {actual_size} bytes."
                )
        _write_cached_ref(storage_folder, self.revision, commit_hash)
        return pointer_path


class CheckpointDirHf(_CheckpointHf):
    """Config for checkpoint directory on Hugging Face."""

    subdirectory: str = ""
    """Repository subdirectory."""
    include: tuple[str, ...] = ()
    """Include patterns.

    See https://huggingface.co/docs/huggingface_hub/en/guides/download#filter-files-to-download
    """
    exclude: tuple[str, ...] = ()
    """Exclude patterns.

    See https://huggingface.co/docs/huggingface_hub/en/guides/download#filter-files-to-download
    """

    @override
    def _download(self) -> str:
        """Download checkpoint and return the local path."""
        norm_subdir, eff_include, eff_exclude = _effective_dir_patterns(
            self.subdirectory,
            self.include,
            self.exclude,
        )
        _validate_revision_parts(self.revision)
        cache_dir = _resolve_hf_cache_dir()
        storage_folder = _repo_storage_folder(cache_dir, self.repository, self.repository_type)

        if _is_hf_offline():
            return _resolve_offline_cached_dir(
                repository=self.repository,
                revision=self.revision,
                cache_dir=cache_dir,
                storage_folder=storage_folder,
                norm_subdir=norm_subdir,
                eff_include=eff_include,
                eff_exclude=eff_exclude,
            )

        cached_dir = _try_resolve_provably_complete_cached_dir(
            storage_folder=storage_folder,
            revision=self.revision,
            allow_mutable_refs=False,
            norm_subdir=norm_subdir,
            eff_include=eff_include,
            eff_exclude=eff_exclude,
        )
        if cached_dir is not None:
            return cached_dir

        from huggingface_hub import HfApi, snapshot_download

        endpoint = _resolve_hf_endpoint()
        token_arg = _resolve_hf_token_arg()
        api = HfApi(endpoint=endpoint, token=token_arg)
        try:
            info = api.repo_info(
                repo_id=self.repository,
                repo_type=self.repository_type.value,
                revision=self.revision,
                files_metadata=False,
            )
        except Exception as err:
            if _is_pure_connectivity_error(err):
                fallback_dir = _try_resolve_provably_complete_cached_dir(
                    storage_folder=storage_folder,
                    revision=self.revision,
                    allow_mutable_refs=True,
                    norm_subdir=norm_subdir,
                    eff_include=eff_include,
                    eff_exclude=eff_exclude,
                )
                if fallback_dir is not None:
                    log.warning(
                        f"Hugging Face Hub unreachable ({err}); using verified cached snapshot for {self.repository!r}@{self.revision}."
                    )
                    return fallback_dir
            raise

        commit_hash = info.sha
        if not isinstance(commit_hash, str) or not _COMMIT_HASH_RE.fullmatch(commit_hash):
            raise RuntimeError(
                f"Invalid or missing commit SHA {commit_hash!r} from Hugging Face Hub for {self.repository!r}@{self.revision}."
            )
        if _COMMIT_HASH_RE.fullmatch(self.revision) and commit_hash != self.revision:
            raise RuntimeError(
                f"Mismatched commit SHA {commit_hash!r} returned for pinned revision {self.revision!r} of {self.repository!r}."
            )

        inventory_files: dict[str, int | None] | None = _read_cached_repo_tree(storage_folder, commit_hash)
        if inventory_files is None:
            try:
                raw_remote_files = api.list_repo_files(
                    repo_id=self.repository,
                    revision=commit_hash,
                    repo_type=self.repository_type.value,
                    token=token_arg,
                )
            except Exception as err:
                if _is_pure_connectivity_error(err):
                    fallback_resolved_dir = _try_resolve_provably_complete_cached_dir(
                        storage_folder=storage_folder,
                        revision=commit_hash,
                        allow_mutable_refs=False,
                        norm_subdir=norm_subdir,
                        eff_include=eff_include,
                        eff_exclude=eff_exclude,
                    )
                    if fallback_resolved_dir is not None:
                        _write_cached_ref(storage_folder, self.revision, commit_hash)
                        log.warning(
                            f"Hugging Face Hub tree listing unreachable ({err}); using verified cached snapshot {commit_hash} for {self.repository!r}@{self.revision}."
                        )
                        return fallback_resolved_dir
                raise
            inventory_files = {
                _normalize_repo_rel_path(rel_path, field_name="remote repo file"): None for rel_path in raw_remote_files
            }

        expected_files = _filter_paths(
            inventory_files.keys(),
            allow_patterns=eff_include,
            ignore_patterns=eff_exclude or None,
        )
        if not expected_files:
            raise FileNotFoundError(
                f"No files match include={eff_include!r} exclude={eff_exclude!r} in {self.repository!r}@{commit_hash}."
            )

        snapshot_folder = os.path.join(storage_folder, "snapshots", commit_hash)
        target_folder = os.path.join(snapshot_folder, *norm_subdir.split("/")) if norm_subdir else snapshot_folder
        ok, _ = _verify_snapshot_against_inventory(
            storage_folder=storage_folder,
            commit_hash=commit_hash,
            norm_subdir=norm_subdir,
            target_folder=target_folder,
            inventory_files=inventory_files,
            eff_include=eff_include,
            eff_exclude=eff_exclude,
        )
        if ok:
            _write_cached_ref(storage_folder, self.revision, commit_hash)
            return target_folder

        mismatched_files = _find_size_mismatched_files(snapshot_folder, expected_files, inventory_files)
        force_download = bool(mismatched_files)

        _validate_cache_write_destination(
            cache_dir=cache_dir,
            storage_folder=storage_folder,
            commit_hash=commit_hash,
            revision=self.revision,
            target_rel_files=expected_files,
            norm_subdir=norm_subdir,
        )
        for rel_path in mismatched_files:
            cand_path = os.path.join(snapshot_folder, *rel_path.split("/"))
            if os.path.lexists(cand_path):
                os.unlink(cand_path)

        cmd_args = [
            self.repository,
            "--repo-type",
            self.repository_type.value,
            "--revision",
            commit_hash,
            "--cache-dir",
            cache_dir,
            *(["--force-download"] if force_download else []),
        ]
        for pattern in eff_include:
            cmd_args.extend(["--include", pattern])
        for pattern in eff_exclude:
            cmd_args.extend(["--exclude", pattern])

        transferred_snapshot = _transfer_with_cli_or_sdk(
            cmd_args,
            sdk_transfer=lambda: snapshot_download(
                repo_id=self.repository,
                repo_type=self.repository_type.value,
                revision=commit_hash,
                cache_dir=cache_dir,
                allow_patterns=eff_include,
                ignore_patterns=eff_exclude or None,
                token=token_arg,
                endpoint=endpoint,
                force_download=force_download,
            ),
        )
        if not _matches_expected_snapshot_dir(transferred_snapshot, snapshot_folder) or not _is_valid_snapshot_dir(
            storage_folder, commit_hash, norm_subdir
        ):
            raise FileNotFoundError(
                f"Backend returned unexpected or invalid snapshot {transferred_snapshot!r} (expected {snapshot_folder!r}) for {self.repository!r}@{commit_hash}."
            )
        ok, reason = _verify_snapshot_against_inventory(
            storage_folder=storage_folder,
            commit_hash=commit_hash,
            norm_subdir=norm_subdir,
            target_folder=target_folder,
            inventory_files=inventory_files,
            eff_include=eff_include,
            eff_exclude=eff_exclude,
        )
        if not ok:
            raise FileNotFoundError(
                f"Incomplete snapshot after downloading {self.repository!r}@{commit_hash}: {reason}."
            )
        _write_cached_ref(storage_folder, self.revision, commit_hash)
        return target_folder


CheckpointHf: TypeAlias = CheckpointFileHf | CheckpointDirHf


class CheckpointConfig(pydantic.BaseModel):
    """Config for checkpoint."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    uuid: str
    """Checkpoint UUID."""
    name: str
    """Checkpoint name.

    Only used for debugging.
    """
    metadata: dict = pydantic.Field(default_factory=dict)
    """Checkpoint metadata.

    Only used for debugging.
    """
    experiment: str | None = None
    """Hydra experiment name."""
    config_file: str | None = None
    """Hydra config file."""

    s3: CheckpointS3
    """Config for checkpoint on S3."""
    hf: CheckpointHf
    """Config for checkpoint on Hugging Face."""
    post_download: Callable[[str], None] | None = pydantic.Field(default=None, exclude=True)
    """Optional callback invoked with the local path after a successful download.

    Used to materialize derived artifacts inside the cache directory so downstream
    loaders see the expected file layout (e.g. wrap a safetensors export back into
    a legacy ``.ckpt`` for loaders that only read ``torch.load`` checkpoints).
    Must be idempotent — invoked on every ``download()`` call.
    """

    @property
    def full_name(self) -> str:
        """Return full name for debugging."""
        return f"{self.name}({self.uuid})"

    def download(self) -> str:
        """Download checkpoint and return the local path."""
        if INTERNAL:
            return self.s3.uri

        include = getattr(self.hf, "include", ())
        if include:
            _config_patterns = {"*.json", "*.txt", "*.yaml", "*.yml", "*.md"}
            kind = "tokenizer/config files" if set(include).issubset(_config_patterns) else "files"
            log.info(f"Downloading {self.hf.repository} {kind} ({', '.join(include)})")
        else:
            log.info(f"Downloading checkpoint {self.full_name}")
        path = self.hf.download()
        if self.post_download is not None:
            self.post_download(path)
        return path

    @classmethod
    def maybe_from_uri(cls, uri: str) -> Self | None:
        """Return checkpoint config for URI if found, otherwise None."""
        uri = normalize_uri(uri)
        return _CHECKPOINTS.get(uri, None)

    @classmethod
    def from_uri(cls, uri: str) -> Self:
        """Return checkpoint config for URI if found, otherwise raise an error."""
        self = cls.maybe_from_uri(uri)
        if self is None:
            raise ValueError(
                f"Checkpoint '{uri}' not found. Set 'export COSMOS_EXPERIMENTAL_CHECKPOINTS=1' to include experimental checkpoints."
            )
        return self

    def register(self):
        """Register checkpoint config."""
        register_checkpoint(self)


_CHECKPOINTS: dict[str, CheckpointConfig] = {}
"""Mapping from checkpoint URI to checkpoint config."""


def register_checkpoint(checkpoint_config: CheckpointConfig):
    """Register checkpoint config.

    DEPRECATED: Use 'CheckpointConfig.register' instead.
    """
    if not EXPERIMENTAL_CHECKPOINTS:
        if checkpoint_config.metadata.get("experimental", False):
            # Don't register experimental checkpoints. An exception will be
            # raised in CI if the checkpoint is used without
            # EXPERIMENTAL_CHECKPOINTS.
            return
    for uri in [checkpoint_config.uuid, checkpoint_config.s3.uri]:
        if uri in _CHECKPOINTS:
            raise ValueError(f"Checkpoint '{uri}' already registered.")
        _CHECKPOINTS[uri] = checkpoint_config


def get_checkpoint_uri(checkpoint_uri: str, *, check_exists: bool = False) -> str:
    """Validate and normalize checkpoint URI."""
    checkpoint_uri = normalize_uri(checkpoint_uri)
    if (checkpoint := CheckpointConfig.maybe_from_uri(checkpoint_uri)) is not None:
        return checkpoint.s3.uri
    if checkpoint_uri.startswith("hf://"):
        return checkpoint_uri
    if _is_path(checkpoint_uri):
        if check_exists:
            checkpoint_path = Path(checkpoint_uri).expanduser().absolute()
            if not checkpoint_path.exists():
                raise ValueError(f"Checkpoint '{checkpoint_path}' does not exist.")
            checkpoint_uri = str(checkpoint_path)
        return checkpoint_uri
    if INTERNAL:
        return checkpoint_uri
    raise ValueError(
        f"Checkpoint '{checkpoint_uri}' not found. Set 'export COSMOS_EXPERIMENTAL_CHECKPOINTS=1' to include experimental checkpoints."
    )


@functools.lru_cache
def _download_hf_checkpoint(checkpoint_hf: str) -> str:
    # Parse hf://org/repo/path/to/file.pth
    assert checkpoint_hf.startswith("hf://"), f"Not a HuggingFace URI: {checkpoint_hf}"
    hf_path = checkpoint_hf.removeprefix("hf://")
    # Split into repo_id (org/repo) and filename (path/to/file.pth)
    parts = hf_path.split("/")
    if len(parts) < 3:
        raise ValueError(
            f"Invalid HuggingFace URI format: {checkpoint_hf}. Expected format: hf://org/repo/path/to/file.pth"
        )
    repo_id = "/".join(parts[:2])  # org/repo
    filename = "/".join(parts[2:])  # path/to/file.pth
    return CheckpointFileHf(
        repository=repo_id,
        revision="main",
        filename=filename,
    ).download()


@functools.lru_cache
def download_checkpoint(checkpoint_uri: str, *, check_exists: bool = True) -> str:
    """Download a checkpoint by URI and return the local path.

    DEPRECATED: Use 'download_checkpoint_v2' instead.

    This should only be used when the checkpoint is loaded. If you just need a
    URI, use 'get_checkpoint_uri' instead.

    Downloaded checkpoints are cached, so calling this multiple times will
    return the same path.

    Supports:
    - Checkpoint UUID: 0e8177cc-0db5-4cfd-a8a4-b820c772f4fc
    - S3 URI: s3://bucket/path/to/checkpoint
    - HuggingFace URI: hf://org/repo/path/to/file.pth
    - Local path: /path/to/checkpoint
    """
    # Local-path short-circuit: if the URI exists on disk, return it as-is
    # without consulting the registry. Prevents the registry from rewriting
    # a known basename (e.g. Wan2.2_VAE.pth) into an s3:// URI we can't open.
    if os.path.exists(checkpoint_uri):
        return checkpoint_uri
    if INTERNAL:
        return checkpoint_uri
    if (checkpoint := CheckpointConfig.maybe_from_uri(checkpoint_uri)) is not None:
        return checkpoint.download()
    if checkpoint_uri.startswith("hf://"):
        return _download_hf_checkpoint(checkpoint_uri)
    if check_exists and not os.path.exists(checkpoint_uri):
        raise ValueError(f"Checkpoint path {checkpoint_uri} does not exist.")
    return checkpoint_uri


@functools.lru_cache
def download_checkpoint_v2(checkpoint_uri: str, *, check_exists: bool = True) -> str:
    """Maybe download a checkpoint by URI and return the local path.

    Similar to 'download_checkpoint', but unknown S3 URIs are passed through.
    """
    if INTERNAL:
        return checkpoint_uri
    if (checkpoint := CheckpointConfig.maybe_from_uri(sanitize_uri(checkpoint_uri))) is not None:
        return checkpoint.download()
    if checkpoint_uri.startswith("s3://"):
        return checkpoint_uri
    if checkpoint_uri.startswith("hf://"):
        return _download_hf_checkpoint(checkpoint_uri)
    # Bare relative registry path produced by Cosmos3-Edge-Policy-DROID. Its checkpoint
    # conversion exports the Wan2.2 VAE tokenizer with an empty ``bucket_name`` (Nano
    # exports ``bucket_name="bucket"``), so ``Wan2pt2VAEInterface`` forwards the raw relative
    # ``vae_path`` ("pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth") here instead of the
    # ``s3://bucket/...`` key. Re-form that key so it resolves through the registry and
    # auto-downloads from HF, matching Nano's path. Local files still take precedence (below).
    if "://" not in checkpoint_uri and not os.path.exists(checkpoint_uri):
        registered = CheckpointConfig.maybe_from_uri(sanitize_uri(f"s3://bucket/{checkpoint_uri}"))
        if registered is not None:
            return registered.download()
    if check_exists and not os.path.exists(checkpoint_uri):
        raise ValueError(f"Checkpoint path {checkpoint_uri} does not exist.")
    return checkpoint_uri


get_checkpoint_path = download_checkpoint
"""DEPRECATED: Use 'download_checkpoint' instead."""
