# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Trainer cache validation and isolation without loading any serialized graph."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cosmos_framework.posttrain.workers.inductor_seed import cache_identity, restore_trainer_cache, seed_manifest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FX = f"fxgraph/aa/f{'a' * 51}/{'b' * 51}"
_AOT = f"aotautograd/a{'c' * 51}/{'d' * 51}"
_MESH = (1, 64)
_SM = (10, 3)


def _pin(root: Path, manifest: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / "manifest.json").write_bytes(manifest)
    monkeypatch.setenv("POSTTRAIN_TRAINER_CACHE_SHA256", hashlib.sha256(manifest).hexdigest())


@pytest.fixture
def seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "seed"
    for key in (_FX, _AOT, "triton/cuda/kernel.cubin", "fxgraph/partial.tmp"):
        entry = root / key
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(b"graph")
    (tmp_path / "config.json").write_bytes(b"{}")
    identity = cache_identity("a" * 64, tmp_path, "2.13.0", _SM, _MESH, 4)
    monkeypatch.setenv("POSTTRAIN_TRAINER_CACHE_SEED", str(root))
    monkeypatch.setenv("POSTTRAIN_IMAGE_SHA256", "a" * 64)
    monkeypatch.setenv("AGENT_GRPO_MODEL_PATH", str(tmp_path))
    _pin(root, seed_manifest(root, identity), monkeypatch)
    return root


def test_actors_own_disjoint_writable_graphs(seed: Path, tmp_path: Path) -> None:
    for rank in range(2):
        target = tmp_path / str(rank)
        target.mkdir()
        assert restore_trainer_cache(target, _MESH, 4, "2.13.0", _SM) == 2
        assert {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()} == {_AOT, _FX}
        (target / _FX).write_bytes(b"new")
        assert restore_trainer_cache(target, _MESH, 4, "2.13.0", _SM) == 0
        assert (target / _FX).read_bytes() == b"new"
    assert (seed / _FX).read_bytes() == b"graph"


@pytest.mark.parametrize("invalid", ["checksum", "escape", "link", "malformed"])
def test_invalid_seed_leaves_no_partial_installation(
    seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    target = tmp_path / "actor"
    target.mkdir()
    if invalid == "checksum":
        (seed / _FX).write_bytes(b"corrupt")
    elif invalid == "escape":
        data = json.loads((seed / "manifest.json").read_bytes())
        data["files"]["../escaped"] = data["files"][_FX]
        _pin(seed, json.dumps(data).encode(), monkeypatch)
    elif invalid == "link":
        (seed / _FX).unlink()
        (seed / _FX).symlink_to(seed / _AOT)
    elif invalid == "malformed":
        _pin(seed, b"{", monkeypatch)
    assert restore_trainer_cache(target, _MESH, 4, "2.13.0", _SM) == 0
    assert not list(target.iterdir())
    assert not (tmp_path / "escaped").exists()


def test_incompatible_or_missing_seed_starts_cold(seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "actor"
    target.mkdir()
    for name in ("POSTTRAIN_TRAINER_CACHE_SHA256", "POSTTRAIN_IMAGE_SHA256", "POSTTRAIN_TRAINER_CACHE_SEED"):
        with monkeypatch.context() as environment:
            environment.setenv(name, "0" * 64)
            assert restore_trainer_cache(target, _MESH, 4, "2.13.0", _SM) == 0
            environment.delenv(name)
            assert restore_trainer_cache(target, _MESH, 4, "2.13.0", _SM) == 0
    assert restore_trainer_cache(target, (2, 32), 4, "2.13.0", _SM) == 0
    assert restore_trainer_cache(target, _MESH, 2, "2.13.0", _SM) == 0
    assert restore_trainer_cache(target, _MESH, 4, "2.14.0", _SM) == 0
    assert restore_trainer_cache(target, _MESH, 4, "2.13.0", (10, 0)) == 0
    (tmp_path / "config.json").write_bytes(b'{"hidden_size": 2048}')
    assert restore_trainer_cache(target, _MESH, 4, "2.13.0", _SM) == 0
    assert not list(target.iterdir())
