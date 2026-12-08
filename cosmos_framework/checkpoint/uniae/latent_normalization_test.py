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

"""Tests for DeTok-style UniAE latent-denoising training."""

import hashlib
from pathlib import Path

import pytest
import torch

import cosmos_framework.checkpoint.uniae.latent_normalization as latent_denoising_module
from cosmos_framework.checkpoint.uniae.latent_normalization import load_latent_normalization

pytestmark = [pytest.mark.L0]


def test_load_latent_normalization_validates_sidecar(tmp_path: Path) -> None:
    sidecar_path = tmp_path / "latent_norm.pt"
    torch.save(
        {
            "z_dim": 2,
            "mean": torch.tensor([1.0, -2.0]),  # [2]
            "std": torch.tensor([0.5, 4.0]),  # [2]
        },
        sidecar_path,
    )

    mean, std = load_latent_normalization(str(sidecar_path), latent_channels=2)  # [2],[2]

    torch.testing.assert_close(mean, torch.tensor([1.0, -2.0]))
    torch.testing.assert_close(std, torch.tensor([0.5, 4.0]))


def test_load_latent_normalization_accepts_exact_sidecar_digest(tmp_path: Path) -> None:
    sidecar_path = tmp_path / "latent_norm.pt"
    torch.save(
        {
            "z_dim": 2,
            "mean": torch.tensor([1.0, -2.0]),  # [2]
            "std": torch.tensor([0.5, 4.0]),  # [2]
        },
        sidecar_path,
    )
    sidecar_digest = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()

    mean, std = load_latent_normalization(  # [2],[2]
        str(sidecar_path),
        latent_channels=2,
        expected_sidecar_sha256=sidecar_digest,
    )

    torch.testing.assert_close(mean, torch.tensor([1.0, -2.0]))
    torch.testing.assert_close(std, torch.tensor([0.5, 4.0]))


@pytest.mark.parametrize("expected_digest", ["0" * 64, "sha256:bad"])
def test_load_latent_normalization_rejects_wrong_or_malformed_sidecar_digest(
    tmp_path: Path,
    expected_digest: str,
) -> None:
    sidecar_path = tmp_path / "latent_norm.pt"
    torch.save(
        {
            "z_dim": 2,
            "mean": torch.zeros(2),  # [2]
            "std": torch.ones(2),  # [2]
        },
        sidecar_path,
    )

    with pytest.raises(ValueError, match="sidecar_sha256|SHA-256 mismatch"):
        load_latent_normalization(
            str(sidecar_path),
            latent_channels=2,
            expected_sidecar_sha256=expected_digest,
        )


def test_load_latent_normalization_accepts_matching_checkpoint_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = "s3://bucket/checkpoints/model.pt"
    checkpoint_identity = {"kind": "s3_object", "etag": "current"}
    sidecar_path = tmp_path / "latent_norm.pt"
    torch.save(
        {
            "z_dim": 2,
            "mean": torch.tensor([1.0, -2.0]),  # [2]
            "std": torch.tensor([0.5, 4.0]),  # [2]
            "source_checkpoint": checkpoint_path,
            "source_checkpoint_identity": checkpoint_identity,
        },
        sidecar_path,
    )
    monkeypatch.setattr(
        latent_denoising_module,
        "resolve_checkpoint_identity",
        lambda path, credentials_path: checkpoint_identity,
    )

    mean, std = load_latent_normalization(  # [2],[2]
        str(sidecar_path),
        latent_channels=2,
        expected_checkpoint_path=checkpoint_path,
        require_checkpoint_identity=True,
    )

    torch.testing.assert_close(mean, torch.tensor([1.0, -2.0]))
    torch.testing.assert_close(std, torch.tensor([0.5, 4.0]))


def test_load_latent_normalization_accepts_content_identical_relocated_local_checkpoint(tmp_path: Path) -> None:
    """A copied local checkpoint must match its sidecar by content rather than author-specific path."""
    original_checkpoint = tmp_path / "author-cache" / "model.pt"
    original_checkpoint.parent.mkdir(parents=True)
    original_checkpoint.write_bytes(b"portable checkpoint bytes")
    relocated_checkpoint = tmp_path / "reviewer-cache" / "model.pt"
    relocated_checkpoint.parent.mkdir(parents=True)
    relocated_checkpoint.write_bytes(original_checkpoint.read_bytes())
    original_identity = latent_denoising_module.resolve_checkpoint_identity(str(original_checkpoint), "")
    sidecar_path = tmp_path / "latent_norm.pt"
    torch.save(
        {
            "z_dim": 2,
            "mean": torch.tensor([1.0, -2.0]),  # [2]
            "std": torch.tensor([0.5, 4.0]),  # [2]
            "source_checkpoint": str(original_checkpoint),
            "source_checkpoint_identity": original_identity,
        },
        sidecar_path,
    )

    mean, std = load_latent_normalization(  # [2],[2]
        str(sidecar_path),
        latent_channels=2,
        expected_checkpoint_path=str(relocated_checkpoint),
        require_checkpoint_identity=True,
    )

    torch.testing.assert_close(mean, torch.tensor([1.0, -2.0]))
    torch.testing.assert_close(std, torch.tensor([0.5, 4.0]))


@pytest.mark.parametrize(
    ("source_checkpoint", "source_checkpoint_identity", "error_match"),
    [
        ("s3://bucket/checkpoints/model.pt", None, "must contain source_checkpoint_identity"),
        ("s3://bucket/checkpoints/stale.pt", {"kind": "s3_object", "etag": "current"}, "was computed for checkpoint"),
        ("s3://bucket/checkpoints/model.pt", {"kind": "s3_object", "etag": "stale"}, "identity does not match"),
    ],
)
def test_load_latent_normalization_rejects_stale_checkpoint_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_checkpoint: str | None,
    source_checkpoint_identity: dict[str, object] | None,
    error_match: str,
) -> None:
    checkpoint_path = "s3://bucket/checkpoints/model.pt"
    sidecar_path = tmp_path / "latent_norm.pt"
    payload: dict[str, object] = {
        "z_dim": 2,
        "mean": torch.tensor([1.0, -2.0]),  # [2]
        "std": torch.tensor([0.5, 4.0]),  # [2]
    }
    if source_checkpoint is not None:
        payload["source_checkpoint"] = source_checkpoint
    if source_checkpoint_identity is not None:
        payload["source_checkpoint_identity"] = source_checkpoint_identity
    torch.save(payload, sidecar_path)
    monkeypatch.setattr(
        latent_denoising_module,
        "resolve_checkpoint_identity",
        lambda path, credentials_path: {"kind": "s3_object", "etag": "current"},
    )

    with pytest.raises(ValueError, match=error_match):
        load_latent_normalization(
            str(sidecar_path),
            latent_channels=2,
            expected_checkpoint_path=checkpoint_path,
            require_checkpoint_identity=True,
        )


@pytest.mark.parametrize(
    ("payload", "error_match"),
    [
        ({"z_dim": True, "mean": [0.0, 0.0], "std": [1.0, 1.0]}, "z_dim must be an integer"),
        ({"z_dim": 2, "mean": torch.tensor([True, False]), "std": [1.0, 1.0]}, "not booleans"),
        ({"z_dim": 2, "mean": torch.tensor([1.0 + 1.0j, 0.0]), "std": [1.0, 1.0]}, "not complex"),
        ({"z_dim": 2, "mean": [0.0, 0.0], "std": [1.0, 0.0]}, "strictly positive"),
    ],
)
def test_load_latent_normalization_rejects_invalid_sidecar(
    tmp_path: Path,
    payload: dict[str, object],
    error_match: str,
) -> None:
    sidecar_path = tmp_path / "invalid_latent_norm.pt"
    torch.save(payload, sidecar_path)

    with pytest.raises(ValueError, match=error_match):
        load_latent_normalization(str(sidecar_path), latent_channels=2)
