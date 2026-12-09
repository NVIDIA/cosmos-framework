# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 CPU regression tests for in-process HF cache resolution and uv-optional fallback (#416)."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.server
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import types
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import requests

import cosmos_framework.utils.checkpoint_db as checkpoint_db
from cosmos_framework.utils.checkpoint_db import (
    CheckpointConfig,
    CheckpointDirHf,
    CheckpointFileHf,
    CheckpointFileS3,
    RepositoryType,
    download_checkpoint,
    download_checkpoint_v2,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SHA_A = "a" * 40
_SHA_B = "b" * 40
_PROCESSOR_INCLUDE = ("*.json", "*.jinja", "merges.txt", "vocab.json")


@pytest.fixture(autouse=True)
def _isolate_checkpoint_db_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved_registry = dict(checkpoint_db._CHECKPOINTS)
    download_checkpoint.cache_clear()
    download_checkpoint_v2.cache_clear()
    checkpoint_db._download_hf_checkpoint.cache_clear()
    monkeypatch.setattr(checkpoint_db, "INTERNAL", False)
    try:
        yield
    finally:
        checkpoint_db._CHECKPOINTS.clear()
        checkpoint_db._CHECKPOINTS.update(saved_registry)
        download_checkpoint.cache_clear()
        download_checkpoint_v2.cache_clear()
        checkpoint_db._download_hf_checkpoint.cache_clear()


def _write_hf_blob_symlink(repo_storage: Path, commit_hash: str, rel_path: str, content: bytes) -> Path:
    blob_id = hashlib.sha1(rel_path.encode("utf-8") + b":" + content).hexdigest()
    blob_path = repo_storage / "blobs" / blob_id
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(content)

    pointer_path = repo_storage / "snapshots" / commit_hash / Path(*rel_path.split("/"))
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    rel_target = os.path.relpath(blob_path, pointer_path.parent)
    pointer_path.symlink_to(rel_target)
    return pointer_path


def _write_tree_manifest(repo_storage: Path, commit_hash: str, files: dict[str, bytes]) -> Path:
    tree_path = repo_storage / "trees" / f"{commit_hash}.json"
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "files": {
            rel_path: {
                "size": len(data),
                "blob_id": hashlib.sha1(data).hexdigest(),
            }
            for rel_path, data in sorted(files.items())
        },
    }
    tree_path.write_text(json.dumps(payload), encoding="utf-8")
    return tree_path


def _forbid_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Unexpected subprocess.run invocation: {args!r}")

    monkeypatch.setattr(checkpoint_db.subprocess, "run", _fail)


@contextlib.contextmanager
def _online_hf_sdk_session(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure ``huggingface_hub`` uses live online HTTP sessions regardless of test import order."""
    import huggingface_hub.constants as hf_constants
    from huggingface_hub.utils import _http as hf_http

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    hf_http.reset_sessions()
    try:
        yield
    finally:
        hf_http.reset_sessions()


# ---------------------------------------------------------------------------
# 1. Issue #416 offline cached resolution without uv
# ---------------------------------------------------------------------------


def test_offline_resolves_cached_file_and_dir_without_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [])
    _forbid_subprocess(monkeypatch)

    # 1a. Pinned SHA file (Wan2.2 VAE layout) — preserves symlink pointer path (not realpath blob).
    vae_storage = cache_dir / "models--Wan-AI--Wan2.2-TI2V-5B"
    vae_pointer = _write_hf_blob_symlink(vae_storage, _SHA_A, "Wan2.2_VAE.pth", b"vae-weights")

    file_ckpt = CheckpointFileHf(
        repository="Wan-AI/Wan2.2-TI2V-5B",
        revision=_SHA_A,
        filename="Wan2.2_VAE.pth",
    )
    resolved_vae = file_ckpt.download()
    assert resolved_vae == str(vae_pointer)
    assert Path(resolved_vae).is_symlink()

    # 1b. Mutable ref with surrounding whitespace/newlines + nested ref (refs/pr/12).
    (vae_storage / "refs").mkdir(parents=True, exist_ok=True)
    (vae_storage / "refs" / "main").write_text(f"  {_SHA_A}\n", encoding="utf-8")
    pr_ref = vae_storage / "refs" / "refs" / "pr" / "12"
    pr_ref.parent.mkdir(parents=True, exist_ok=True)
    pr_ref.write_text(f"{_SHA_A}\r\n", encoding="utf-8")

    assert CheckpointFileHf(
        repository="Wan-AI/Wan2.2-TI2V-5B",
        revision="main",
        filename="Wan2.2_VAE.pth",
    ).download() == str(vae_pointer)
    assert CheckpointFileHf(
        repository="Wan-AI/Wan2.2-TI2V-5B",
        revision="refs/pr/12",
        filename="Wan2.2_VAE.pth",
    ).download() == str(vae_pointer)

    # 1c. Mutable ref directory (Cosmos3-Edge layout) + pinned SHA directory (Guardrail layout).
    edge_storage = cache_dir / "models--nvidia--Cosmos3-Edge"
    _write_hf_blob_symlink(edge_storage, _SHA_B, "config.json", b'{"model": {}}')
    _write_hf_blob_symlink(edge_storage, _SHA_B, "model.safetensors", b"edge-weights")
    (edge_storage / "refs").mkdir(parents=True, exist_ok=True)
    (edge_storage / "refs" / "main").write_text(f"{_SHA_B}\n", encoding="utf-8")

    edge_ckpt = CheckpointDirHf(repository="nvidia/Cosmos3-Edge", revision="main")
    assert edge_ckpt.download() == str(edge_storage / "snapshots" / _SHA_B)

    # 1d. Dataset namespace + subdirectory + include/exclude.
    ds_storage = cache_dir / "datasets--nvidia--BridgeData2-Subset"
    _write_hf_blob_symlink(ds_storage, _SHA_A, "sft_dataset_bridge/meta.json", b"{}")
    _write_hf_blob_symlink(ds_storage, _SHA_A, "sft_dataset_bridge/ignore.tmp", b"skip")
    ds_ckpt = CheckpointDirHf(
        repository="nvidia/BridgeData2-Subset",
        repository_type=RepositoryType.DATASET,
        revision=_SHA_A,
        subdirectory="sft_dataset_bridge",
        include=("*.json",),
        exclude=("*.tmp",),
    )
    assert ds_ckpt.download() == str(ds_storage / "snapshots" / _SHA_A / "sft_dataset_bridge")

    # 1e. End-to-end download_checkpoint_v2 via registered S3 URI.
    CheckpointConfig(
        uuid="11111111-2222-3333-4444-555555555555",
        name="Wan2.2/vae-test",
        s3=CheckpointFileS3(uri="s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE_test.pth"),
        hf=CheckpointFileHf(
            repository="Wan-AI/Wan2.2-TI2V-5B",
            revision=_SHA_A,
            filename="Wan2.2_VAE.pth",
        ),
    ).register()
    assert download_checkpoint_v2("s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE_test.pth") == str(
        vae_pointer
    )


# ---------------------------------------------------------------------------
# 2. Tree manifests, partial snapshots, dangling links, OR-filters, and index shards
# ---------------------------------------------------------------------------


def test_tree_manifest_completeness_and_zero_match_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _forbid_subprocess(monkeypatch)

    repo_storage = cache_dir / "models--org--tree-model"
    # Only config.json is on disk, while tree manifest declares both config.json and model.safetensors.
    _write_hf_blob_symlink(repo_storage, _SHA_A, "config.json", b"{}")
    _write_tree_manifest(
        repo_storage,
        _SHA_A,
        {"config.json": b"{}", "model.safetensors": b"weights"},
    )

    # Config-only request succeeds.
    assert CheckpointDirHf(
        repository="org/tree-model",
        revision=_SHA_A,
        include=("config.json",),
    ).download() == str(repo_storage / "snapshots" / _SHA_A)

    # Full-repo request rejects the partial snapshot.
    with pytest.raises(FileNotFoundError, match="missing 1 expected file"):
        CheckpointDirHf(repository="org/tree-model", revision=_SHA_A).download()

    # Zero-match pattern (all([]) trap) must NOT certify an unrelated existing snapshot.
    with pytest.raises(FileNotFoundError, match="no files match"):
        CheckpointDirHf(
            repository="org/tree-model",
            revision=_SHA_A,
            include=("*.onnx",),
        ).download()

    # Once model.safetensors is written, both offline and online pinned-SHA resolve in-process.
    _write_hf_blob_symlink(repo_storage, _SHA_A, "model.safetensors", b"weights")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert CheckpointDirHf(repository="org/tree-model", revision=_SHA_A).download() == str(
        repo_storage / "snapshots" / _SHA_A
    )


@pytest.mark.parametrize(
    "bad_tree_payload",
    [
        "{not-valid-json",
        json.dumps(["not", "a", "dict"]),
        json.dumps({"format_version": 2, "files": {}}),
        json.dumps({"format_version": True, "files": {}}),
        json.dumps({"format_version": 1, "files": {"../escape.json": {"size": 1, "blob_id": "abc"}}}),
        json.dumps({"format_version": 1, "files": {"config.json": {"size": -1, "blob_id": "abc"}}}),
        json.dumps({"format_version": 1, "files": {"config.json": {"size": 2, "blob_id": ""}}}),
    ],
)
def test_corrupt_or_unsupported_tree_manifest_is_treated_as_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_tree_payload: str,
) -> None:
    storage = tmp_path / "models--org--bad-tree"
    tree_path = storage / "trees" / f"{_SHA_A}.json"
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    tree_path.write_text(bad_tree_payload, encoding="utf-8")
    assert checkpoint_db._read_cached_repo_tree(str(storage), _SHA_A) is None

    # Online pinned-SHA wildcard request must NOT trust a snapshot with unusable tree metadata.
    _write_hf_blob_symlink(storage, _SHA_A, "config.json", b"{}")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert (
        checkpoint_db._try_resolve_provably_complete_cached_dir(
            storage_folder=str(storage),
            revision=_SHA_A,
            allow_mutable_refs=False,
            norm_subdir="",
            eff_include=["*"],
            eff_exclude=[],
        )
        is None
    )


def test_dangling_links_legacy_processor_alternatives_trailing_slash_and_index_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _forbid_subprocess(monkeypatch)

    # 2a. Selected vs excluded dangling symlink alongside valid matching files.
    dangling_repo = cache_dir / "models--org--dangling-test"
    _write_hf_blob_symlink(dangling_repo, _SHA_A, "config.json", b"{}")
    bad_link = dangling_repo / "snapshots" / _SHA_A / "pytorch_model.bin"
    bad_link.symlink_to("../../blobs/missing-blob")

    with pytest.raises(FileNotFoundError, match="dangling symlink"):
        CheckpointDirHf(repository="org/dangling-test", revision=_SHA_A).download()

    # Excluded dangling symlink is ignored.
    assert CheckpointDirHf(
        repository="org/dangling-test",
        revision=_SHA_A,
        exclude=("*.bin",),
    ).download() == str(dangling_repo / "snapshots" / _SHA_A)

    # Unselected dangling symlink outside include=("config.json",) is ignored, even online for singleton literal!
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert CheckpointDirHf(
        repository="org/dangling-test",
        revision=_SHA_A,
        include=("config.json",),
    ).download() == str(dangling_repo / "snapshots" / _SHA_A)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # 2b. Fast-tokenizer legacy snapshot without merges.txt/vocab.json succeeds with _PROCESSOR_INCLUDE.
    proc_repo = cache_dir / "models--org--fast-processor"
    _write_hf_blob_symlink(proc_repo, _SHA_A, "tokenizer.json", b"{}")
    _write_hf_blob_symlink(proc_repo, _SHA_A, "tokenizer_config.json", b"{}")
    assert CheckpointDirHf(
        repository="org/fast-processor",
        revision=_SHA_A,
        include=_PROCESSOR_INCLUDE,
    ).download() == str(proc_repo / "snapshots" / _SHA_A)

    # 2c. Trailing-slash directory patterns: online pinned-SHA without tree must NOT treat "transformer/" as literal,
    # while offline matches files beneath "transformer/" and ignores dangling links under excluded "unused/".
    slash_repo = cache_dir / "models--org--slash-test"
    _write_hf_blob_symlink(slash_repo, _SHA_A, "transformer/shard.safetensors", b"weights")
    unused_dir = slash_repo / "snapshots" / _SHA_A / "unused"
    unused_dir.mkdir(parents=True, exist_ok=True)
    (unused_dir / "broken.bin").symlink_to("../../../blobs/missing")

    assert CheckpointDirHf(
        repository="org/slash-test",
        revision=_SHA_A,
        include=("transformer/",),
        exclude=("unused/",),
    ).download() == str(slash_repo / "snapshots" / _SHA_A)

    assert (
        checkpoint_db._try_resolve_provably_complete_cached_dir(
            storage_folder=str(slash_repo),
            revision=_SHA_A,
            allow_mutable_refs=False,
            norm_subdir="",
            eff_include=["transformer/"],
            eff_exclude=[],
        )
        is None
    )

    # 2d. Legacy offline safetensors index shard check (root index referencing transformer/* shards).
    idx_repo = cache_dir / "models--org--indexed-edge"
    index_json = json.dumps(
        {
            "weight_map": {
                "blocks.0.weight": "transformer/model-00001-of-00002.safetensors",
                "blocks.1.weight": "transformer/model-00002-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    _write_hf_blob_symlink(idx_repo, _SHA_A, "model.safetensors.index.json", index_json)
    _write_hf_blob_symlink(idx_repo, _SHA_A, "transformer/model-00001-of-00002.safetensors", b"s1")

    with pytest.raises(FileNotFoundError, match="Missing shard 'transformer/model-00002-of-00002.safetensors'"):
        CheckpointDirHf(repository="org/indexed-edge", revision=_SHA_A).download()

    _write_hf_blob_symlink(idx_repo, _SHA_A, "transformer/model-00002-of-00002.safetensors", b"s2")
    assert CheckpointDirHf(repository="org/indexed-edge", revision=_SHA_A).download() == str(
        idx_repo / "snapshots" / _SHA_A
    )


def test_rejects_external_symlinks_and_symlinked_snapshot_roots_while_preserving_blob_pointers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "hf_hub"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True)
    outside_file = outside_dir / "secret.bin"
    outside_file.write_bytes(b"outside-payload")

    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [])
    _forbid_subprocess(monkeypatch)

    # 2e-1. Legitimate relative symlink into repo's blobs/ succeeds and returns the snapshot pointer path.
    good_repo = cache_dir / "models--org--good-links"
    good_ptr = _write_hf_blob_symlink(good_repo, _SHA_A, "sub/weights.safetensors", b"legit-blob")
    _write_tree_manifest(good_repo, _SHA_A, {"sub/weights.safetensors": b"legit-blob"})
    assert CheckpointFileHf(
        repository="org/good-links",
        revision=_SHA_A,
        filename="sub/weights.safetensors",
    ).download() == str(good_ptr)
    assert Path(good_ptr).is_symlink()
    assert CheckpointDirHf(
        repository="org/good-links",
        revision=_SHA_A,
        subdirectory="sub",
    ).download() == str(good_repo / "snapshots" / _SHA_A / "sub")

    # 2e-2. File symlink resolving outside repository (to /tmp outside file or to another repo's blobs/) is rejected
    # in offline file, offline dir (with and without tree manifest), and online pinned-SHA fast-paths.
    ext_repo = cache_dir / "models--org--external-file-link"
    _write_hf_blob_symlink(ext_repo, _SHA_A, "config.json", b"{}")
    evil_link = ext_repo / "snapshots" / _SHA_A / "evil.bin"
    evil_link.symlink_to(outside_file)
    cross_repo_link = ext_repo / "snapshots" / _SHA_A / "cross_repo.bin"
    cross_repo_link.symlink_to(good_ptr.resolve())

    with pytest.raises(FileNotFoundError):
        CheckpointFileHf(repository="org/external-file-link", revision=_SHA_A, filename="evil.bin").download()
    with pytest.raises(FileNotFoundError):
        CheckpointFileHf(repository="org/external-file-link", revision=_SHA_A, filename="cross_repo.bin").download()
    with pytest.raises(FileNotFoundError, match="invalid or dangling"):
        CheckpointDirHf(repository="org/external-file-link", revision=_SHA_A).download()

    # Excluded external symlinks do not break valid selected blob pointers.
    assert CheckpointDirHf(
        repository="org/external-file-link",
        revision=_SHA_A,
        include=("config.json",),
    ).download() == str(ext_repo / "snapshots" / _SHA_A)

    # With a tree manifest declaring evil.bin, both offline and online pinned-SHA reject it.
    _write_tree_manifest(ext_repo, _SHA_A, {"config.json": b"{}", "evil.bin": b"outside-payload"})
    with pytest.raises(FileNotFoundError, match="invalid or dangling"):
        CheckpointDirHf(repository="org/external-file-link", revision=_SHA_A).download()

    assert (
        checkpoint_db._try_resolve_cached_file(
            storage_folder=str(ext_repo),
            revision=_SHA_A,
            norm_filename="evil.bin",
            allow_mutable_refs=False,
        )
        is None
    )
    assert (
        checkpoint_db._try_resolve_provably_complete_cached_dir(
            storage_folder=str(ext_repo),
            revision=_SHA_A,
            allow_mutable_refs=False,
            norm_subdir="",
            eff_include=["*"],
            eff_exclude=[],
        )
        is None
    )

    # 2e-3. Symlinked snapshot root (snapshots/<sha> -> outside_dir) and symlinked blobs/ are rejected.
    sym_snap_repo = cache_dir / "models--org--symlink-snap"
    (sym_snap_repo / "snapshots").mkdir(parents=True)
    (outside_dir / "config.json").write_bytes(b"{}")
    (sym_snap_repo / "snapshots" / _SHA_A).symlink_to(outside_dir)
    _write_tree_manifest(sym_snap_repo, _SHA_A, {"config.json": b"{}"})

    with pytest.raises(FileNotFoundError):
        CheckpointFileHf(repository="org/symlink-snap", revision=_SHA_A, filename="config.json").download()
    with pytest.raises(FileNotFoundError):
        CheckpointDirHf(repository="org/symlink-snap", revision=_SHA_A).download()
    assert (
        checkpoint_db._try_resolve_provably_complete_cached_dir(
            storage_folder=str(sym_snap_repo),
            revision=_SHA_A,
            allow_mutable_refs=False,
            norm_subdir="",
            eff_include=["config.json"],
            eff_exclude=[],
        )
        is None
    )

    sym_blobs_repo = cache_dir / "models--org--symlink-blobs"
    sym_blobs_repo.mkdir(parents=True)
    (sym_blobs_repo / "blobs").symlink_to(outside_dir)
    (sym_blobs_repo / "snapshots" / _SHA_A).mkdir(parents=True)
    (sym_blobs_repo / "snapshots" / _SHA_A / "secret.bin").symlink_to("../../blobs/secret.bin")
    with pytest.raises(FileNotFoundError):
        CheckpointFileHf(repository="org/symlink-blobs", revision=_SHA_A, filename="secret.bin").download()
    with pytest.raises(FileNotFoundError):
        CheckpointDirHf(repository="org/symlink-blobs", revision=_SHA_A).download()


@pytest.mark.parametrize(
    ("repo", "revision", "filename", "subdir"),
    [
        ("../evil/repo", "main", "a.bin", ""),
        ("/abs/repo", "main", "a.bin", ""),
        ("org/repo", "../escape", "a.bin", ""),
        ("org/repo", "/absref", "a.bin", ""),
        ("org/repo", "main", "../escape.bin", ""),
        ("org/repo", "main", "/abs.bin", ""),
        ("org/repo", "main", "a\\b.bin", ""),
        ("org/repo", "main", "a.bin", "../escape"),
        ("org/repo", "main", "a.bin", "/abs"),
    ],
)
def test_rejects_traversal_and_unrooted_paths(
    repo: str,
    revision: str,
    filename: str,
    subdir: str,
) -> None:
    if subdir:
        with pytest.raises(ValueError):
            CheckpointDirHf(repository=repo, revision=revision, subdirectory=subdir).download()
    else:
        with pytest.raises(ValueError):
            CheckpointFileHf(repository=repo, revision=revision, filename=filename).download()


# ---------------------------------------------------------------------------
# 3. Environment precedence, removal semantics, and implicit token policy
# ---------------------------------------------------------------------------


def test_live_env_precedence_and_removal_semantics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Conflicting offline variables: first non-empty wins (HF_HUB_OFFLINE="0" beats TRANSFORMERS_OFFLINE="1").
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    assert checkpoint_db._is_hf_offline() is False

    monkeypatch.setenv("HF_HUB_OFFLINE", "")
    assert checkpoint_db._is_hf_offline() is True

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    assert checkpoint_db._is_hf_offline() is False

    # Cache precedence: HF_HUB_CACHE > HUGGINGFACE_HUB_CACHE > HF_HOME/hub > XDG_CACHE_HOME/huggingface/hub
    # and HUGGINGFACE_CO_STAGING does NOT override HF_HUB_CACHE.
    xdg = tmp_path / "xdg"
    hf_home = tmp_path / "hf_home"
    legacy = tmp_path / "legacy_hub"
    explicit = tmp_path / "explicit_hub"

    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(legacy))
    monkeypatch.setenv("HF_HUB_CACHE", str(explicit))
    monkeypatch.setenv("HUGGINGFACE_CO_STAGING", "1")

    assert checkpoint_db._resolve_hf_cache_dir() == str(explicit)
    assert checkpoint_db._resolve_hf_endpoint() == "https://hub-ci.huggingface.co"

    monkeypatch.delenv("HUGGINGFACE_CO_STAGING")
    monkeypatch.delenv("HF_HUB_CACHE")
    assert checkpoint_db._resolve_hf_cache_dir() == str(legacy)

    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE")
    assert checkpoint_db._resolve_hf_cache_dir() == str(hf_home / "hub")

    monkeypatch.delenv("HF_HOME")
    assert checkpoint_db._resolve_hf_cache_dir() == str(xdg / "huggingface" / "hub")

    # Endpoint removal reverts to default https://huggingface.co even if set earlier.
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9999/")
    assert checkpoint_db._resolve_hf_endpoint() == "http://127.0.0.1:9999"
    monkeypatch.delenv("HF_ENDPOINT")
    assert checkpoint_db._resolve_hf_endpoint() == "https://huggingface.co"

    # Implicit token cleanup and HF_HUB_DISABLE_IMPLICIT_TOKEN 0->1 and 1->0 transitions.
    monkeypatch.setenv("HF_TOKEN", "  hf_test_secret_token \r\n")
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    assert checkpoint_db._resolve_hf_token_arg() is False
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "0")
    assert checkpoint_db._resolve_hf_token_arg() == "hf_test_secret_token"


# ---------------------------------------------------------------------------
# 4. Localhost Hub mock server: real SDK + real locked CLI helper tests
# ---------------------------------------------------------------------------


@dataclass
class _MockHubState:
    commit_sha: str | None = _SHA_B
    head_commit_header: str | None = _SHA_B
    files: dict[str, bytes] = field(
        default_factory=lambda: {
            "config.json": b'{"ok": true}',
            "model.safetensors": b"safetensor-bytes",
        }
    )
    omit_siblings: bool = False
    page_size: int = 100
    repo_info_status: int = 200
    resolve_status: int = 200
    drop_tree_connection: bool = False
    entry_not_found_revisions: set[str] = field(default_factory=set)
    auth_headers: list[str | None] = field(default_factory=list)
    request_paths: list[tuple[str, str]] = field(default_factory=list)


@contextlib.contextmanager
def _mock_hub_server(state: _MockHubState) -> Iterator[str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def _record(self) -> None:
            state.auth_headers.append(self.headers.get("Authorization"))
            state.request_paths.append((self.command, self.path))

        def do_HEAD(self) -> None:
            self._record()
            self._handle_resolve(send_body=False)

        def do_GET(self) -> None:
            self._record()
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path.startswith("/api/models/") and "/tree/" in path:
                if state.drop_tree_connection:
                    self.close_connection = True
                    self.connection.close()
                    return
                items = [
                    {
                        "type": "file",
                        "oid": hashlib.sha1(data).hexdigest(),
                        "size": len(data),
                        "path": rel_path,
                    }
                    for rel_path, data in sorted(state.files.items())
                ]
                qs = urllib.parse.parse_qs(parsed.query)
                cursor = int(qs.get("cursor", ["0"])[0])
                chunk = items[cursor : cursor + state.page_size]
                body = json.dumps(chunk).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                if cursor + state.page_size < len(items):
                    base_url = f"http://127.0.0.1:{self.server.server_port}"
                    next_url = f"{base_url}{path}?recursive=True&cursor={cursor + state.page_size}"
                    self.send_header("Link", f'<{next_url}>; rel="next"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/api/models/"):
                if state.repo_info_status != 200:
                    err = json.dumps({"error": "hub error"}).encode("utf-8")
                    self.send_response(state.repo_info_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                siblings = [] if state.omit_siblings else [{"rfilename": rel_path} for rel_path in sorted(state.files)]
                payload = {
                    "id": "org/mock-model",
                    "sha": state.commit_sha,
                    "siblings": siblings,
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self._handle_resolve(send_body=True)

        def _handle_resolve(self, *, send_body: bool) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if "/resolve/" not in parsed.path:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if state.resolve_status != 200:
                msg = b'{"error": "resolve failed"}'
                self.send_response(state.resolve_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                if send_body:
                    self.wfile.write(msg)
                return
            _, after = parsed.path.split("/resolve/", 1)
            _rev, rel_file = after.split("/", 1)
            _rev = urllib.parse.unquote(_rev)
            rel_file = urllib.parse.unquote(rel_file)
            if _rev in state.entry_not_found_revisions or rel_file not in state.files:
                msg = b'{"error": "Entry not found"}'
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-Error-Code", "EntryNotFound")
                if state.head_commit_header is not None:
                    self.send_header("X-Repo-Commit", state.head_commit_header)
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                if send_body:
                    self.wfile.write(msg)
                return
            data = state.files[rel_file]
            etag = f'"{hashlib.sha1(data).hexdigest()}"'
            self.send_response(200)
            if state.head_commit_header is not None:
                self.send_header("X-Repo-Commit", state.head_commit_header)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if send_body:
                self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_sdk_online_route_rejects_partial_cache_handles_paginated_tree_and_validates_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [])

    with _online_hf_sdk_session(monkeypatch):
        # Seed a legacy config-only partial cache with refs/main -> _SHA_A.
        repo_storage = cache_dir / "models--org--mock-model"
        _write_hf_blob_symlink(repo_storage, _SHA_A, "config.json", b'{"partial": true}')
        (repo_storage / "refs").mkdir(parents=True, exist_ok=True)
        (repo_storage / "refs" / "main").write_text(_SHA_A, encoding="utf-8")

        # 4a. Connection failure when requesting *.safetensors MUST NOT return the config-only folder!
        monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:1")
        with pytest.raises(requests.exceptions.ConnectionError):
            CheckpointDirHf(
                repository="org/mock-model",
                revision="main",
                include=("*.safetensors",),
            ).download()

        # Whereas singleton literal include=("config.json",) IS provably complete and survives connection failure.
        assert CheckpointDirHf(
            repository="org/mock-model",
            revision="main",
            include=("config.json",),
        ).download() == str(repo_storage / "snapshots" / _SHA_A)

        # 4b. HTTP 401 from Hub MUST raise, not fall back to stale refs/main even for singleton literal!
        auth_fail_state = _MockHubState(repo_info_status=401)
        with _mock_hub_server(auth_fail_state) as endpoint:
            monkeypatch.setenv("HF_ENDPOINT", endpoint)
            monkeypatch.setenv("HF_TOKEN", "  hf_clean_me\n ")
            monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "0")
            with pytest.raises(requests.HTTPError):
                CheckpointDirHf(
                    repository="org/mock-model",
                    revision="main",
                    include=("config.json",),
                ).download()
            assert auth_fail_state.auth_headers == ["Bearer hf_clean_me"]

            # Turning on HF_HUB_DISABLE_IMPLICIT_TOKEN suppresses sending Authorization.
            auth_fail_state.auth_headers.clear()
            monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            with pytest.raises(requests.HTTPError):
                CheckpointDirHf(repository="org/mock-model", revision="main").download()
            assert auth_fail_state.auth_headers == [None]

        # 4c. Omitted siblings + paginated tree (page_size=1) + atomic ref update + read-only refs tolerance.
        paged_state = _MockHubState(
            commit_sha=_SHA_B,
            head_commit_header=_SHA_B,
            files={
                "config.json": b'{"v": 2}',
                "page2/model.safetensors": b"page2-weights",
                "page3/extra.safetensors": b"page3-weights",
            },
            omit_siblings=True,
            page_size=1,
        )
        with _mock_hub_server(paged_state) as endpoint:
            monkeypatch.setenv("HF_ENDPOINT", endpoint)
            resolved_dir = CheckpointDirHf(repository="org/mock-model", revision="main").download()
            assert resolved_dir == str(repo_storage / "snapshots" / _SHA_B)
            assert (Path(resolved_dir) / "page3" / "extra.safetensors").read_bytes() == b"page3-weights"
            assert (repo_storage / "refs" / "main").read_text(encoding="utf-8") == _SHA_B

            # File lookup on later-page entry + commit header checks (None, malformed nonempty, mismatched SHA).
            resolved_file = CheckpointFileHf(
                repository="org/mock-model",
                revision="main",
                filename="page3/extra.safetensors",
            ).download()
            assert Path(resolved_file).read_bytes() == b"page3-weights"

            # Missing X-Repo-Commit header rejected cleanly.
            paged_state.head_commit_header = None
            with pytest.raises(RuntimeError, match="Invalid or missing commit hash"):
                CheckpointFileHf(
                    repository="org/mock-model",
                    revision="dev",
                    filename="config.json",
                ).download()

            # Malformed nonempty X-Repo-Commit header rejected cleanly.
            paged_state.head_commit_header = "not-a-valid-40-hex-commit-sha"
            with pytest.raises(RuntimeError, match="Invalid or missing commit hash"):
                CheckpointFileHf(
                    repository="org/mock-model",
                    revision="dev",
                    filename="config.json",
                ).download()

            # Mismatched X-Repo-Commit for an explicitly pinned 40-char SHA rejected cleanly.
            paged_state.files["page2/noncached.safetensors"] = b"uncached-weights"
            paged_state.head_commit_header = _SHA_A
            with pytest.raises(RuntimeError, match="Mismatched commit hash"):
                CheckpointFileHf(
                    repository="org/mock-model",
                    revision=_SHA_B,
                    filename="page2/noncached.safetensors",
                ).download()

            # Read-only refs directory does not fail a verified download.
            paged_state.head_commit_header = _SHA_B
            refs_dir = repo_storage / "refs"
            refs_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                assert CheckpointDirHf(repository="org/mock-model", revision="readonly-tag").download() == str(
                    repo_storage / "snapshots" / _SHA_B
                )
            finally:
                refs_dir.chmod(stat.S_IRWXU)


def test_distinguishes_repo_info_vs_tree_connectivity_failures_with_mutable_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [])

    # Seed a provably complete _SHA_A snapshot (with trees/_SHA_A.json) and refs/main -> _SHA_A.
    repo_storage = cache_dir / "models--org--mock-model"
    _write_hf_blob_symlink(repo_storage, _SHA_A, "config.json", b'{"v": 1}')
    _write_hf_blob_symlink(repo_storage, _SHA_A, "model.safetensors", b"weights-v1")
    _write_tree_manifest(repo_storage, _SHA_A, {"config.json": b'{"v": 1}', "model.safetensors": b"weights-v1"})
    (repo_storage / "refs").mkdir(parents=True, exist_ok=True)
    (repo_storage / "refs" / "main").write_text(_SHA_A, encoding="utf-8")

    with _online_hf_sdk_session(monkeypatch):
        # 1. When commit resolution (repo_info) itself fails due to connectivity, verified _SHA_A fallback succeeds.
        monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:1")
        assert CheckpointDirHf(repository="org/mock-model", revision="main").download() == str(
            repo_storage / "snapshots" / _SHA_A
        )

        # 2. Once repo_info resolves main -> _SHA_B, a ConnectionError on list_repo_files(_SHA_B) MUST NOT
        # reread stale refs/main -> _SHA_A; it propagates ConnectionError when _SHA_B is uncached.
        tree_drop_state = _MockHubState(commit_sha=_SHA_B, head_commit_header=_SHA_B, drop_tree_connection=True)
        with _mock_hub_server(tree_drop_state) as endpoint:
            monkeypatch.setenv("HF_ENDPOINT", endpoint)
            with pytest.raises(requests.exceptions.ConnectionError):
                CheckpointDirHf(repository="org/mock-model", revision="main").download()
            assert (repo_storage / "refs" / "main").read_text(encoding="utf-8") == _SHA_A

            # 3. If _SHA_B IS provably complete locally (e.g. singleton literal config.json cached under _SHA_B),
            # fallback uses _SHA_B and advances refs/main -> _SHA_B.
            _write_hf_blob_symlink(repo_storage, _SHA_B, "config.json", b'{"v": 2}')
            assert CheckpointDirHf(
                repository="org/mock-model",
                revision="main",
                include=("config.json",),
            ).download() == str(repo_storage / "snapshots" / _SHA_B)
            assert (repo_storage / "refs" / "main").read_text(encoding="utf-8") == _SHA_B


def test_rejects_mismatched_backend_transfer_paths_without_updating_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("PATH", "")

    repo_storage = cache_dir / "models--org--mock-model"
    (repo_storage / "refs").mkdir(parents=True, exist_ok=True)
    (repo_storage / "refs" / "main").write_text(_SHA_A, encoding="utf-8")

    unrelated_dir = tmp_path / "unrelated_backend_dir"
    unrelated_dir.mkdir(parents=True)
    unrelated_cfg = unrelated_dir / "config.json"
    unrelated_cfg.write_bytes(b'{"ok": true}')
    (unrelated_dir / "model.safetensors").write_bytes(b"safetensor-bytes")

    state = _MockHubState(commit_sha=_SHA_B, head_commit_header=_SHA_B)
    with _online_hf_sdk_session(monkeypatch), _mock_hub_server(state) as endpoint:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)

        # File backend returning an existing file outside snapshots/_SHA_B is rejected and leaves refs/main unchanged.
        monkeypatch.setattr(checkpoint_db, "_transfer_with_cli_or_sdk", lambda *_a, **_kw: str(unrelated_cfg))
        with pytest.raises(FileNotFoundError, match="unexpected file path"):
            CheckpointFileHf(
                repository="org/mock-model",
                revision="main",
                filename="config.json",
            ).download()
        assert (repo_storage / "refs" / "main").read_text(encoding="utf-8") == _SHA_A

        # Directory backend returning an existing directory outside snapshots/_SHA_B is rejected and leaves refs/main unchanged.
        monkeypatch.setattr(checkpoint_db, "_transfer_with_cli_or_sdk", lambda *_a, **_kw: str(unrelated_dir))
        with pytest.raises(FileNotFoundError, match="unexpected or invalid snapshot"):
            CheckpointDirHf(repository="org/mock-model", revision="main").download()
        assert (repo_storage / "refs" / "main").read_text(encoding="utf-8") == _SHA_A


def test_online_transfer_rejects_symlinked_cache_destinations_without_writing_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside_dir = tmp_path / "external_sink"
    outside_dir.mkdir(parents=True)
    outside_victim = tmp_path / "victim_file.json"
    outside_victim.write_bytes(b'{"untouched": true}')

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [])

    state = _MockHubState(
        commit_sha=_SHA_B,
        head_commit_header=_SHA_B,
        files={
            "config.json": b'{"ok": true}',
            "sub/weights.safetensors": b"safetensor-bytes",
        },
    )
    with _online_hf_sdk_session(monkeypatch), _mock_hub_server(state) as endpoint:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)

        def _assert_both_online_transfers_blocked(cache_root: Path) -> None:
            monkeypatch.setenv("HF_HUB_CACHE", str(cache_root))
            with pytest.raises(RuntimeError, match="Refusing to"):
                CheckpointFileHf(
                    repository="org/mock-model",
                    revision="main",
                    filename="sub/weights.safetensors",
                ).download()
            assert list(outside_dir.iterdir()) == []
            assert outside_victim.read_bytes() == b'{"untouched": true}'

            with pytest.raises(RuntimeError, match="Refusing to"):
                CheckpointDirHf(repository="org/mock-model", revision="main").download()
            assert list(outside_dir.iterdir()) == []
            assert outside_victim.read_bytes() == b'{"untouched": true}'

        # 1. Symlinked snapshots/ container -> external_sink.
        c1 = tmp_path / "cache_sym_snapshots"
        r1 = c1 / "models--org--mock-model"
        r1.mkdir(parents=True)
        (r1 / "snapshots").symlink_to(outside_dir)
        _assert_both_online_transfers_blocked(c1)

        # 2. Symlinked blobs/ container -> external_sink.
        c2 = tmp_path / "cache_sym_blobs"
        r2 = c2 / "models--org--mock-model"
        r2.mkdir(parents=True)
        (r2 / "blobs").symlink_to(outside_dir)
        _assert_both_online_transfers_blocked(c2)

        # 3. Symlinked snapshots/<commit_hash> -> external_sink.
        c3 = tmp_path / "cache_sym_commit"
        r3 = c3 / "models--org--mock-model"
        (r3 / "snapshots").mkdir(parents=True)
        (r3 / "snapshots" / _SHA_B).symlink_to(outside_dir)
        _assert_both_online_transfers_blocked(c3)

        # 4. Symlinked storage_folder -> external_sink and symlinked .locks -> external_sink.
        c4 = tmp_path / "cache_sym_storage"
        c4.mkdir(parents=True)
        (c4 / "models--org--mock-model").symlink_to(outside_dir)
        _assert_both_online_transfers_blocked(c4)

        c5 = tmp_path / "cache_sym_locks"
        c5.mkdir(parents=True)
        (c5 / ".locks").symlink_to(outside_dir)
        _assert_both_online_transfers_blocked(c5)

        # 5. Symlinked nested ancestor (snapshots/<sha>/sub -> external_sink) and external leaf symlink.
        c6 = tmp_path / "cache_sym_subdir"
        r6 = c6 / "models--org--mock-model" / "snapshots" / _SHA_B
        r6.mkdir(parents=True)
        (r6 / "sub").symlink_to(outside_dir)
        _assert_both_online_transfers_blocked(c6)

        c7 = tmp_path / "cache_sym_leaf"
        r7 = c7 / "models--org--mock-model" / "snapshots" / _SHA_B
        r7.mkdir(parents=True)
        (r7 / "config.json").symlink_to(outside_victim)
        monkeypatch.setenv("HF_HUB_CACHE", str(c7))
        with pytest.raises(RuntimeError, match="Refusing to"):
            CheckpointFileHf(repository="org/mock-model", revision="main", filename="config.json").download()
        with pytest.raises(RuntimeError, match="Refusing to"):
            CheckpointDirHf(repository="org/mock-model", revision="main").download()
        assert list(outside_dir.iterdir()) == []
        assert outside_victim.read_bytes() == b'{"untouched": true}'

        # 6. Symlinked CACHEDIR.TAG -> victim_file.json.
        c8 = tmp_path / "cache_sym_tag"
        c8.mkdir(parents=True)
        (c8 / "CACHEDIR.TAG").symlink_to(outside_victim)
        _assert_both_online_transfers_blocked(c8)

        # 7. Staged 404 EntryNotFound on pinned SHA: HEAD/GET on main succeeds, HEAD on _SHA_B returns
        # 404 EntryNotFound with X-Repo-Commit=_SHA_B. Verify symlinked .no_exist root, commit dir,
        # nested dir, and leaf marker all fail BEFORE transfer without writing into external_sink,
        # while missing .no_exist and ordinary existing marker files remain valid.
        from huggingface_hub.errors import EntryNotFoundError

        state.entry_not_found_revisions = {_SHA_B}
        try:
            c_ne_root = tmp_path / "cache_sym_no_exist_root"
            (c_ne_root / "models--org--mock-model").mkdir(parents=True)
            (c_ne_root / "models--org--mock-model" / ".no_exist").symlink_to(outside_dir)
            _assert_both_online_transfers_blocked(c_ne_root)

            c_ne_commit = tmp_path / "cache_sym_no_exist_commit"
            (c_ne_commit / "models--org--mock-model" / ".no_exist").mkdir(parents=True)
            (c_ne_commit / "models--org--mock-model" / ".no_exist" / _SHA_B).symlink_to(outside_dir)
            _assert_both_online_transfers_blocked(c_ne_commit)

            c_ne_sub = tmp_path / "cache_sym_no_exist_sub"
            (c_ne_sub / "models--org--mock-model" / ".no_exist" / _SHA_B).mkdir(parents=True)
            (c_ne_sub / "models--org--mock-model" / ".no_exist" / _SHA_B / "sub").symlink_to(outside_dir)
            _assert_both_online_transfers_blocked(c_ne_sub)

            c_ne_leaf = tmp_path / "cache_sym_no_exist_leaf"
            ne_leaf_parent = c_ne_leaf / "models--org--mock-model" / ".no_exist" / _SHA_B / "sub"
            ne_leaf_parent.mkdir(parents=True)
            (ne_leaf_parent / "weights.safetensors").symlink_to(outside_victim)
            _assert_both_online_transfers_blocked(c_ne_leaf)

            # Ordinary cache with missing .no_exist (and then pre-existing regular marker file) reaches
            # the real SDK 404 EntryNotFound handler inside the repo cache without touching external_sink.
            c_ne_valid = tmp_path / "cache_valid_no_exist"
            monkeypatch.setenv("HF_HUB_CACHE", str(c_ne_valid))
            for _ in range(2):
                with pytest.raises(EntryNotFoundError):
                    CheckpointFileHf(
                        repository="org/mock-model",
                        revision="main",
                        filename="sub/weights.safetensors",
                    ).download()
            expected_marker = (
                c_ne_valid / "models--org--mock-model" / ".no_exist" / _SHA_B / "sub" / "weights.safetensors"
            )
            assert expected_marker.is_file() and not expected_marker.is_symlink()
            assert list(outside_dir.iterdir()) == []
        finally:
            state.entry_not_found_revisions = set()

        # 8. Positive control: cold cache + partially cached legitimate relative blob pointer continue to work.
        c_ok = tmp_path / "cache_valid"
        monkeypatch.setenv("HF_HUB_CACHE", str(c_ok))
        file_ptr = CheckpointFileHf(
            repository="org/mock-model",
            revision="main",
            filename="config.json",
        ).download()
        assert Path(file_ptr).is_symlink()
        assert Path(file_ptr).read_bytes() == b'{"ok": true}'

        snap_dir = CheckpointDirHf(repository="org/mock-model", revision="main").download()
        assert (Path(snap_dir) / "sub" / "weights.safetensors").read_bytes() == b"safetensor-bytes"
        assert list(outside_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 5. uv discovery, bootstrap vs executed-hf marker, and spawn errno filtering
# ---------------------------------------------------------------------------


def test_uv_candidate_order_startup_marker_and_spawn_errno_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))

    # 5a. Candidate discovery prefers active interpreter's scripts dir -> uv Python package -> PATH uv,
    # and collapses to "uv" when realpath matches PATH uv.
    fake_venv_bin = tmp_path / "venv" / "bin"
    fake_venv_bin.mkdir(parents=True)
    fake_python = fake_venv_bin / "python"
    fake_python.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_python.chmod(0o755)
    venv_uv = fake_venv_bin / "uv"
    venv_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    venv_uv.chmod(0o755)

    pkg_bin = tmp_path / "pkg_bin"
    pkg_bin.mkdir()
    pkg_uv = pkg_bin / "uv"
    pkg_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    pkg_uv.chmod(0o755)

    sys_bin = tmp_path / "sys_bin"
    sys_bin.mkdir()
    sys_uv = sys_bin / "uv"
    sys_uv.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    sys_uv.chmod(0o755)

    monkeypatch.setattr(checkpoint_db.sys, "executable", str(fake_python))
    monkeypatch.setattr(checkpoint_db.sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setitem(sys.modules, "uv", types.SimpleNamespace(find_uv_bin=lambda: str(pkg_uv)))
    monkeypatch.setenv("PATH", str(sys_bin))
    assert checkpoint_db._iter_uv_candidates() == [str(venv_uv), str(pkg_uv), "uv"]

    # Without the Python uv package installed, matching venv/bin on PATH deduplicates cleanly to ["uv"].
    monkeypatch.setitem(sys.modules, "uv", None)
    monkeypatch.setenv("PATH", str(fake_venv_bin))
    assert checkpoint_db._iter_uv_candidates() == ["uv"]

    # 5b. Bootstrap-failing uv shim (never touches marker) -> falls back to SDK on uncached download!
    broken_uv = tmp_path / "broken_uv"
    broken_uv.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    broken_uv.chmod(0o755)

    state = _MockHubState(commit_sha=_SHA_B, head_commit_header=_SHA_B)
    with _online_hf_sdk_session(monkeypatch), _mock_hub_server(state) as endpoint:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
        monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [str(broken_uv)])
        resolved = CheckpointFileHf(
            repository="org/mock-model",
            revision="main",
            filename="config.json",
        ).download()
        assert Path(resolved).read_bytes() == b'{"ok": true}'

    # 5c. Executed helper failure (marker IS written before exiting 1, e.g. under UV_NO_CACHE=1) ->
    # CalledProcessError propagates WITHOUT invoking SDK fallback!
    started_fail_uv = tmp_path / "started_fail_uv"
    started_fail_uv.write_text(
        "#!/bin/sh\n"
        "step=0\n"
        'for arg in "$@"; do\n'
        '  if [ "$step" = "2" ]; then\n'
        '    printf "1" > "$arg"\n'
        "    exit 1\n"
        "  fi\n"
        '  if [ "$step" = "1" ]; then\n'
        "    step=2\n"
        '  elif [ "$arg" = "-c" ]; then\n'
        "    step=1\n"
        "  fi\n"
        "done\n"
        "exit 2\n",
        encoding="utf-8",
    )
    started_fail_uv.chmod(0o755)

    sdk_called: bool = False

    def _forbid_sdk() -> str:
        nonlocal sdk_called
        sdk_called = True
        raise AssertionError("SDK fallback must not run when hf helper already started")

    monkeypatch.setenv("UV_NO_CACHE", "1")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [str(started_fail_uv)])
    with pytest.raises(subprocess.CalledProcessError):
        checkpoint_db._transfer_with_cli_or_sdk(["org/mock-model"], sdk_transfer=_forbid_sdk)
    assert not sdk_called
    monkeypatch.delenv("UV_NO_CACHE", raising=False)

    # 5d. Executable OSError (ENOEXEC) falls back to SDK, whereas non-exec OSError (EMFILE) propagates!
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: ["/fake/uv"])

    def _raise_enoexec(*_a: Any, **_kw: Any) -> str:
        raise OSError(errno.ENOEXEC, "Exec format error")

    monkeypatch.setattr(checkpoint_db, "_run_hf_cli_transfer", _raise_enoexec)
    assert checkpoint_db._transfer_with_cli_or_sdk(["org/mock-model"], sdk_transfer=lambda: "/sdk/ok") == "/sdk/ok"

    def _raise_emfile(*_a: Any, **_kw: Any) -> str:
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(checkpoint_db, "_run_hf_cli_transfer", _raise_emfile)
    with pytest.raises(OSError) as exc_info:
        checkpoint_db._transfer_with_cli_or_sdk(["org/mock-model"], sdk_transfer=lambda: "/sdk/ok")
    assert exc_info.value.errno == errno.EMFILE


# ---------------------------------------------------------------------------
# 6. Real locked hf==1.25.1 CLI helper staged partial-snapshot & transfer test
# ---------------------------------------------------------------------------


def _discover_uv_for_test() -> str | None:
    env_uv = os.environ.get("UV")
    if env_uv:
        resolved_env_uv = shutil.which(env_uv) if os.sep not in env_uv else env_uv
        if resolved_env_uv and os.path.isfile(resolved_env_uv) and os.access(resolved_env_uv, os.X_OK):
            return resolved_env_uv
    candidates = checkpoint_db._iter_uv_candidates()
    if not candidates:
        return None
    first = shutil.which(candidates[0]) if candidates[0] == "uv" else candidates[0]
    if first and os.path.isfile(first) and os.access(first, os.X_OK):
        return first
    return None


def _prepare_hf_cli_env(tmp_root: Path) -> tuple[str, str, bool] | None:
    """Locate or materialize an offline locked hf_cli environment if uv + cached wheels exist."""
    uv_bin = _discover_uv_for_test()
    if uv_bin is None:
        return None
    isolated_probe = subprocess.run(
        [
            uv_bin,
            "run",
            "--isolated",
            "--offline",
            "--project",
            str(checkpoint_db._HF_CLI_PROJECT),
            "--locked",
            "--no-default-groups",
            "python",
            "-c",
            "import huggingface_hub",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    has_offline_wheel_cache = isolated_probe.returncode == 0

    configured = os.environ.get("IMAGINAIRE_HF_CLI_ENVIRONMENT")
    if configured and os.path.isdir(configured):
        return uv_bin, configured, has_offline_wheel_cache
    if not has_offline_wheel_cache:
        return None
    env_dir = tmp_root / "hf_cli_venv"
    proc = subprocess.run(
        [
            uv_bin,
            "sync",
            "--project",
            str(checkpoint_db._HF_CLI_PROJECT),
            "--locked",
            "--no-default-groups",
            "--offline",
        ],
        env=os.environ | {"UV_PROJECT_ENVIRONMENT": str(env_dir)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return uv_bin, str(env_dir), has_offline_wheel_cache


def test_real_locked_hf_cli_staged_partial_cache_rejection_and_valid_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = _prepare_hf_cli_env(tmp_path)
    if prepared is None:
        pytest.skip("Requires uv and offline-cached hf_cli wheels or IMAGINAIRE_HF_CLI_ENVIRONMENT")
    uv_bin, hf_cli_env, has_offline_wheel_cache = prepared

    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    monkeypatch.setenv("IMAGINAIRE_HF_CLI_ENVIRONMENT", hf_cli_env)
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [uv_bin])

    # Seed legacy partial snapshot at _SHA_B (config.json only, no trees/) and refs/main -> _SHA_A.
    repo_storage = cache_dir / "models--org--mock-model"
    _write_hf_blob_symlink(repo_storage, _SHA_B, "config.json", b'{"ok": true}')
    (repo_storage / "refs").mkdir(parents=True, exist_ok=True)
    (repo_storage / "refs" / "main").write_text(_SHA_A, encoding="utf-8")

    # Stage 1: Preflight succeeds (repo_info + tree return config.json + model.safetensors),
    # then the locked CLI request receives HTTP 401 on its own repo_info call, causing hf==1.25.1
    # to exit 0 with the partial snapshots/_SHA_B directory!
    class StagedState(_MockHubState):
        pass

    staged = StagedState(commit_sha=_SHA_B, head_commit_header=_SHA_B, omit_siblings=True)
    cli_invocations: list[str] = []
    real_run_cli = checkpoint_db._run_hf_cli_transfer

    def _spy_run_cli(cmd_args: list[str], *, uv_executable: str) -> str:
        staged.repo_info_status = 401
        staged.resolve_status = 401
        out = real_run_cli(cmd_args, uv_executable=uv_executable)
        cli_invocations.append(out)
        return out

    monkeypatch.setattr(checkpoint_db, "_run_hf_cli_transfer", _spy_run_cli)

    with _online_hf_sdk_session(monkeypatch), _mock_hub_server(staged) as endpoint:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
        with pytest.raises(FileNotFoundError, match="Incomplete snapshot after downloading"):
            CheckpointDirHf(repository="org/mock-model", revision="main").download()

        # Real CLI ran and exited 0 returning the partial snapshot, post-transfer verification rejected it,
        # and refs/main remained untouched at _SHA_A!
        assert len(cli_invocations) == 1
        assert Path(cli_invocations[0]).resolve() == (repo_storage / "snapshots" / _SHA_B).resolve()
        assert (repo_storage / "refs" / "main").read_text(encoding="utf-8") == _SHA_A

        # Stage 2: Restore healthy Hub status -> real CLI transfers model.safetensors, verification passes,
        # and refs/main updates atomically to _SHA_B!
        monkeypatch.setattr(checkpoint_db, "_run_hf_cli_transfer", real_run_cli)
        staged.repo_info_status = 200
        staged.resolve_status = 200
        resolved = CheckpointDirHf(repository="org/mock-model", revision="main").download()
        assert resolved == str(repo_storage / "snapshots" / _SHA_B)
        assert (Path(resolved) / "model.safetensors").read_bytes() == b"safetensor-bytes"
        assert (repo_storage / "refs" / "main").read_text(encoding="utf-8") == _SHA_B

        # Stage 2b: Staged 404 EntryNotFound on pinned SHA with real locked hf CLI configured:
        # symlinked .no_exist is rejected BEFORE CLI runs, leaving external directory untouched.
        cli_ext_sink = tmp_path / "cli_external_no_exist"
        cli_ext_sink.mkdir(parents=True)
        cli_sym_cache = tmp_path / "cli_sym_no_exist_cache"
        (cli_sym_cache / "models--org--mock-model").mkdir(parents=True)
        (cli_sym_cache / "models--org--mock-model" / ".no_exist").symlink_to(cli_ext_sink)
        monkeypatch.setenv("HF_HUB_CACHE", str(cli_sym_cache))
        staged.entry_not_found_revisions = {_SHA_B}
        try:
            with pytest.raises(RuntimeError, match="Refusing to"):
                CheckpointFileHf(
                    repository="org/mock-model",
                    revision="main",
                    filename="model.safetensors",
                ).download()
            with pytest.raises(RuntimeError, match="Refusing to"):
                CheckpointDirHf(repository="org/mock-model", revision="main").download()
            assert list(cli_ext_sink.iterdir()) == []
        finally:
            staged.entry_not_found_revisions = set()
            monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))

        # Stage 3: Exercise true --isolated mode (IMAGINAIRE_HF_CLI_ENVIRONMENT unset).
        monkeypatch.delenv("IMAGINAIRE_HF_CLI_ENVIRONMENT", raising=False)
        staged.repo_info_status = 401
        staged.resolve_status = 401

        # 3a. In --isolated + UV_OFFLINE=1 + UV_NO_CACHE=1, uv cannot materialize the isolated env,
        # so the startup marker stays absent and _transfer_with_cli_or_sdk falls back to sdk_transfer.
        monkeypatch.setenv("UV_NO_CACHE", "1")
        assert (
            checkpoint_db._transfer_with_cli_or_sdk(
                ["org/uncached-401-repo", "--cache-dir", str(cache_dir), "missing.bin"],
                sdk_transfer=lambda: "/sdk/bootstrap-fallback",
            )
            == "/sdk/bootstrap-fallback"
        )
        monkeypatch.delenv("UV_NO_CACHE", raising=False)

        # 3b. When offline wheel cache is available for --isolated (or via prepared env otherwise),
        # real hf executes, hits HTTP 401, writes the startup marker, and propagates CalledProcessError!
        if not has_offline_wheel_cache:
            monkeypatch.setenv("IMAGINAIRE_HF_CLI_ENVIRONMENT", hf_cli_env)
        with pytest.raises(subprocess.CalledProcessError) as cpe_info:
            checkpoint_db._transfer_with_cli_or_sdk(
                ["org/uncached-401-repo", "--cache-dir", str(cache_dir), "missing.bin"],
                sdk_transfer=lambda: (_ for _ in ()).throw(AssertionError("SDK fallback must not run")),
            )
        assert getattr(cpe_info.value, "_hf_cli_started", False) is True


def test_truncated_cached_weights_rejected_offline_and_online_pinned_shortcut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Satish review witness: 0-byte / truncated weights vs 32-byte tree inventory must fail offline and bypass online pinned shortcut."""
    cache_dir = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [])

    weights_32 = b"W" * 32
    config_bytes = b'{"ok": true}'
    repo_storage = cache_dir / "models--org--mock-model"

    # Populate snapshot with valid config.json and a 0-byte weights file while trees/<sha>.json expects 32 bytes.
    _write_hf_blob_symlink(repo_storage, _SHA_B, "config.json", config_bytes)
    weights_ptr = _write_hf_blob_symlink(repo_storage, _SHA_B, "model.safetensors", b"")
    _write_tree_manifest(
        repo_storage,
        _SHA_B,
        {"config.json": config_bytes, "model.safetensors": weights_32},
    )
    assert weights_ptr.stat().st_size == 0

    # 1. Offline resolution MUST reject the 0-byte weights file for BOTH CheckpointDirHf and CheckpointFileHf.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _forbid_subprocess(monkeypatch)
    with pytest.raises(FileNotFoundError, match="size mismatch"):
        CheckpointDirHf(repository="org/mock-model", revision=_SHA_B).download()
    with pytest.raises(FileNotFoundError):
        CheckpointFileHf(
            repository="org/mock-model",
            revision=_SHA_B,
            filename="model.safetensors",
        ).download()

    # 2. Pinned-revision online cache shortcut MUST NOT return the 0-byte cached file (neither dir nor file);
    # when Hub is reachable it must re-download and repair to 32 bytes!
    state = _MockHubState(
        commit_sha=_SHA_B,
        head_commit_header=_SHA_B,
        files={"config.json": config_bytes, "model.safetensors": weights_32},
    )
    with _online_hf_sdk_session(monkeypatch), _mock_hub_server(state) as endpoint:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)

        # Direct shortcut helper returns None while file is 0 bytes (and also for partial 16-byte truncation).
        assert (
            checkpoint_db._try_resolve_provably_complete_cached_dir(
                storage_folder=str(repo_storage),
                revision=_SHA_B,
                allow_mutable_refs=False,
                norm_subdir="",
                eff_include=["*"],
                eff_exclude=[],
            )
            is None
        )
        assert (
            checkpoint_db._try_resolve_cached_file(
                storage_folder=str(repo_storage),
                revision=_SHA_B,
                norm_filename="model.safetensors",
                allow_mutable_refs=False,
            )
            is None
        )

        # 2a. CheckpointDirHf pinned-revision online call hits Hub, force-downloads, and repairs the 0-byte file!
        repaired_dir = CheckpointDirHf(repository="org/mock-model", revision=_SHA_B).download()
        assert repaired_dir == str(repo_storage / "snapshots" / _SHA_B)
        assert (Path(repaired_dir) / "model.safetensors").read_bytes() == weights_32
        assert any("/resolve/" in p for _, p in state.request_paths)

        # 2b. Truncate to 16 bytes (still != 32 bytes) and verify CheckpointFileHf pinned-revision online path repairs it!
        weights_ptr.resolve().write_bytes(b"W" * 16)
        assert weights_ptr.stat().st_size == 16
        state.request_paths.clear()
        repaired_file = CheckpointFileHf(
            repository="org/mock-model",
            revision=_SHA_B,
            filename="model.safetensors",
        ).download()
        assert Path(repaired_file).read_bytes() == weights_32
        assert any("/resolve/" in p for _, p in state.request_paths)

        # 2c. Once repaired to 32 bytes, BOTH offline and pinned-revision online shortcut succeed with ZERO network calls!
        state.request_paths.clear()
        assert CheckpointDirHf(repository="org/mock-model", revision=_SHA_B).download() == repaired_dir
        assert state.request_paths == []
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        assert CheckpointDirHf(repository="org/mock-model", revision=_SHA_B).download() == repaired_dir
        assert CheckpointFileHf(
            repository="org/mock-model",
            revision=_SHA_B,
            filename="model.safetensors",
        ).download() == str(weights_ptr)

        # 2d. Mixed partial snapshot (missing config.json + 0-byte model.safetensors) repairs BOTH files in a single online call!
        mixed_cache = tmp_path / "hf_hub_mixed"
        monkeypatch.setenv("HF_HUB_CACHE", str(mixed_cache))
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        mixed_storage = mixed_cache / "models--org--mock-model"
        _write_hf_blob_symlink(mixed_storage, _SHA_B, "model.safetensors", b"")
        _write_tree_manifest(
            mixed_storage,
            _SHA_B,
            {"config.json": config_bytes, "model.safetensors": weights_32},
        )
        state.request_paths.clear()
        repaired_mixed = CheckpointDirHf(repository="org/mock-model", revision=_SHA_B).download()
        assert (Path(repaired_mixed) / "config.json").read_bytes() == config_bytes
        assert (Path(repaired_mixed) / "model.safetensors").read_bytes() == weights_32
        monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))

        # 2e. Connectivity failure on truncated cache MUST NOT fall back to the truncated weights file!
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        weights_ptr.resolve().write_bytes(b"")
        monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:1")
        with pytest.raises(requests.exceptions.ConnectionError):
            CheckpointDirHf(repository="org/mock-model", revision=_SHA_B).download()


@pytest.mark.skipif(sys.platform == "win32", reason="exercises the hf CLI route, which Windows does not take")
def test_hf_cli_project_points_to_surviving_checkpoint_hf_cli_without_sdk_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_project = Path(checkpoint_db.__file__).resolve().parents[1] / "checkpoint" / "hf_cli"
    assert checkpoint_db._HF_CLI_PROJECT == expected_project
    assert (checkpoint_db._HF_CLI_PROJECT / "pyproject.toml").is_file()
    assert (checkpoint_db._HF_CLI_PROJECT / "uv.lock").is_file()

    fake_uv = tmp_path / "fake_uv"
    fake_uv.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "proj = pathlib.Path(args[args.index('--project') + 1])\n"
        "assert (proj / 'pyproject.toml').is_file(), f'missing {proj}/pyproject.toml'\n"
        "assert (proj / 'uv.lock').is_file(), f'missing {proj}/uv.lock'\n"
        "assert '--locked' in args\n"
        "c_idx = args.index('-c')\n"
        "marker = pathlib.Path(args[c_idx + 2])\n"
        "marker.write_bytes(b'1')\n"
        "print(json.dumps({'path': '/cli/downloaded'}))\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: [str(fake_uv)])
    result = checkpoint_db._transfer_with_cli_or_sdk(
        ["org/mock-model"],
        sdk_transfer=lambda: (_ for _ in ()).throw(AssertionError("SDK fallback must not mask missing hf_cli project")),
    )
    assert result == "/cli/downloaded"


def test_windows_transfers_with_the_sdk_and_never_runs_the_hf_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Click expands glob patterns in the hf CLI's argv on Windows, so the CLI is not used there."""

    def _forbid_cli(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("the hf CLI must not run on Windows")

    monkeypatch.setattr(checkpoint_db.sys, "platform", "win32")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: ["/fake/uv"])
    monkeypatch.setattr(checkpoint_db, "_run_hf_cli_transfer", _forbid_cli)
    cmd_args = ["org/mock-model", "--include", "*", "--exclude", "*.bin"]
    assert checkpoint_db._transfer_with_cli_or_sdk(cmd_args, sdk_transfer=lambda: "/sdk/ok") == "/sdk/ok"


def test_off_windows_the_hf_cli_still_runs_first(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_sdk() -> str:
        raise AssertionError("the SDK fallback must not run when the hf CLI succeeds")

    monkeypatch.setattr(checkpoint_db.sys, "platform", "linux")
    monkeypatch.setattr(checkpoint_db, "_iter_uv_candidates", lambda: ["/fake/uv"])
    monkeypatch.setattr(checkpoint_db, "_run_hf_cli_transfer", lambda cmd_args, *, uv_executable: "/cli/ok")
    assert checkpoint_db._transfer_with_cli_or_sdk(["org/mock-model"], sdk_transfer=_forbid_sdk) == "/cli/ok"
