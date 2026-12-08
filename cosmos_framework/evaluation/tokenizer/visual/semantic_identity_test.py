# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for evaluation module.

Verifies that:
1. Metric computation functions work correctly
2. FIDComputer accumulates features properly
"""

import hashlib
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_semantic_siglip2_identity_hashes_every_required_model_and_tokenizer_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A partial shared cache must not satisfy the semantic dependency contract."""
    import cosmos_framework.evaluation.tokenizer.visual.semantic_identity as semantic_identity
    from cosmos_framework.evaluation.tokenizer.visual.protocol import SEMANTIC_SIGLIP2_REQUIRED_FILES

    monkeypatch.setattr(semantic_identity, "resolve_hf_snapshot_path", lambda *args, **kwargs: tmp_path)
    for index, relative_path in enumerate(SEMANTIC_SIGLIP2_REQUIRED_FILES):
        (tmp_path / relative_path).write_bytes(f"file-{index}".encode())
    test_file_identities = tuple(
        (path, (tmp_path / path).stat().st_size, hashlib.sha256((tmp_path / path).read_bytes()).hexdigest())
        for path in SEMANTIC_SIGLIP2_REQUIRED_FILES
    )
    monkeypatch.setattr(semantic_identity, "SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES", test_file_identities)

    identity = semantic_identity.resolve_semantic_siglip2_identity()
    required_files = identity["required_files"]
    assert isinstance(required_files, list)
    assert [entry["path"] for entry in required_files] == list(SEMANTIC_SIGLIP2_REQUIRED_FILES)
    assert len(str(identity["tree_sha256"])) == 64

    (tmp_path / SEMANTIC_SIGLIP2_REQUIRED_FILES[-1]).unlink()
    with pytest.raises(FileNotFoundError, match="missing required file"):
        semantic_identity.resolve_semantic_siglip2_identity()


def test_semantic_tokenizer_uses_private_verified_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Tokenizer loading must be insulated from later mutations of the shared HuggingFace cache."""
    import cosmos_framework.evaluation.tokenizer.visual.semantic_identity as semantic_identity

    source_snapshot = tmp_path / "source"
    source_snapshot.mkdir()
    source_files = {
        "config.json": b"config",
        "tokenizer.json": b"tokenizer",
    }
    for relative_path, payload in source_files.items():
        (source_snapshot / relative_path).write_bytes(payload)
    test_file_identities = tuple(
        (path, len(payload), hashlib.sha256(payload).hexdigest()) for path, payload in source_files.items()
    )
    monkeypatch.setattr(semantic_identity, "SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES", test_file_identities)
    monkeypatch.setattr(
        semantic_identity,
        "SEMANTIC_SIGLIP2_REQUIRED_FILES",
        tuple(source_files),
    )
    monkeypatch.setattr(semantic_identity, "resolve_hf_snapshot_path", lambda *args, **kwargs: source_snapshot)
    monkeypatch.setattr(semantic_identity, "_PRIVATE_TOKENIZER_SNAPSHOT", None)
    monkeypatch.setattr(semantic_identity, "_PRIVATE_TOKENIZER_SNAPSHOT_OWNER_PID", None)

    private_snapshot = semantic_identity.materialize_semantic_siglip2_tokenizer_snapshot()
    try:
        (source_snapshot / "tokenizer.json").write_bytes(b"mutated")
        assert private_snapshot != source_snapshot
        assert (private_snapshot / "tokenizer.json").read_bytes() == b"tokenizer"
        assert private_snapshot.stat().st_mode & 0o222 == 0
    finally:
        semantic_identity._cleanup_private_tokenizer_snapshot()
