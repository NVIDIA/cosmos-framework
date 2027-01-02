# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Snapshot checks require neither a Hub connection nor a materialized model."""

from __future__ import annotations

import json
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.runtime.backends.diffusers.snapshot import resolve_snapshot, validate_snapshot

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    index = {
        "_class_name": "TestPipeline",
        "text_encoder": ["transformers", "TestEncoder"],
        "scheduler": ["diffusers", "TestScheduler"],
        "tokenizer": ["transformers", "TestTokenizer"],
    }
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    model = tmp_path / "text_encoder"
    model.mkdir()
    (model / "config.json").write_text("{}")
    mapping = {"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}
    (model / "model.safetensors.index.json").write_text(json.dumps(mapping))
    for shard in ("a.safetensors", "b.safetensors"):
        (model / shard).write_bytes(b"fixture")
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tokenizer_config.json").write_text("{}")
    (tmp_path / "tokenizer" / "tokenizer.json").write_text("{}")
    return tmp_path


@pytest.mark.parametrize("offline", [True, False])
def test_pinned_hub_snapshot(snapshot: Path, monkeypatch: pytest.MonkeyPatch, offline: bool) -> None:
    import huggingface_hub

    calls: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.chdir(snapshot)
    Path("mock/model").mkdir(parents=True)
    revision = "a" * 40
    for local in (snapshot, str(snapshot), "./mock/model"):
        with pytest.raises(ValueError, match="local snapshot"):
            resolve_snapshot(local, revision=revision, local_files_only=offline)
    with pytest.raises(ValueError, match="commit SHA"):
        resolve_snapshot("mock/model", revision="main", local_files_only=offline)
    assert resolve_snapshot(snapshot, revision=None, local_files_only=True) == snapshot
    assert not calls
    assert resolve_snapshot("mock/model", revision=revision, local_files_only=offline) == snapshot
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "mock/model"
    assert calls[0]["local_files_only"] == offline
    assert calls[0]["revision"] == revision
    patterns = calls[0]["allow_patterns"]
    for name in ("model_index.json", "transformer/model.safetensors", "text_encoder/model-00001-of-00002.safetensors"):
        assert any(fnmatchcase(name, pattern) for pattern in patterns)
    assert not any(fnmatchcase("flux-2-klein-base-4b.safetensors", pattern) for pattern in patterns)
    assert "*.py" not in calls[0]["allow_patterns"]
    assert ".export-incomplete" in calls[0]["allow_patterns"]
    assert resolve_snapshot("hf://mock/model", revision="b" * 40, local_files_only=offline) == snapshot
    assert calls[-1]["revision"] == "b" * 40
    (snapshot / ".export-incomplete").touch()
    with pytest.raises(ValueError, match="Incomplete Diffusers export"):
        resolve_snapshot("mock/model", revision=revision, local_files_only=offline)


@pytest.mark.parametrize("revision", [None, "main", "abcd"])
def test_unpinned_hub_fails_early(revision: str | None) -> None:
    with pytest.raises(ValueError, match="commit SHA"):
        resolve_snapshot("mock/model", revision=revision, local_files_only=False)


@pytest.mark.parametrize(
    "relative",
    [
        "text_encoder/a.safetensors",
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/tokenizer.json",
        "model_index.json",
    ],
)
def test_reject_missing_or_empty_components(snapshot: Path, relative: str) -> None:
    (snapshot / relative).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        validate_snapshot(snapshot)


@pytest.mark.parametrize(
    ("relative", "contents"),
    [
        ("model_index.json", '{"_class_name": ["custom", "UnsafePipeline"]}'),
        ("model_index.json", '{"_class_name": "Test", "encoder": ["custom", "Encoder"]}'),
        ("text_encoder/model.safetensors.index.json", '{"weight_map":{"a":"../missing.safetensors"}}'),
        ("text_encoder/model.safetensors.index.json", '{"weight_map":{"a":"a.bin"}}'),
        ("text_encoder/model.safetensors.index.json", '{"weight_map":{}}'),
        ("text_encoder/config.json", '{"auto_map":{"AutoModel":"custom.Test"}}'),
        ("custom_pipeline.py", ""),
        ("scheduler/custom.py", ""),
    ],
)
def test_reject_unsafe_or_invalid_metadata(snapshot: Path, relative: str, contents: str) -> None:
    (snapshot / relative).write_text(contents)
    with pytest.raises(ValueError):
        validate_snapshot(snapshot)
