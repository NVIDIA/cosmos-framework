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

from pathlib import Path

import pytest
import torch

from cosmos_framework.evaluation.tokenizer.model_runners import (
    KVAE_DEFAULT_PATCH_SHA256,
    KVAEEvalRunner,
    _resolve_kvae_source,
)


class _LatentDistribution:
    value: torch.Tensor

    def __init__(self, value: torch.Tensor) -> None:  # value: [B,C,T,H,W]
        self.value = value  # [B,C,T,H,W]

    def mode(self) -> torch.Tensor:  # returns [B,C,T,H,W]
        return self.value  # [B,C,T,H,W]


class _EncodeOutput:
    latent_dist: _LatentDistribution

    def __init__(self, value: torch.Tensor) -> None:  # value: [B,C,T,H,W]
        self.latent_dist = _LatentDistribution(value)


class _IdentityKVAE(torch.nn.Module):
    anchor: torch.nn.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))  # []

    def encode(self, media: torch.Tensor, *, seg_len: int) -> _EncodeOutput:  # media: [B,C,T,H,W]
        assert seg_len == 16
        return _EncodeOutput(media)

    def decode(self, latent: torch.Tensor, *, seg_len: int) -> torch.Tensor:  # latent: [B,C,T,H,W]
        assert seg_len == 16
        return latent  # [B,C,T,H,W]


def test_kvae_runner_preserves_quantized_pixels_and_shape() -> None:
    model = _IdentityKVAE()
    runner = KVAEEvalRunner(
        model,
        model_id="example/KVAE-3D-2.0-t4s16",
        revision="a" * 40,
        source_revision="b" * 40,
        patch_sha256=KVAE_DEFAULT_PATCH_SHA256,
    )
    pixels = torch.randint(0, 256, (2, 3, 5, 19, 35), generator=torch.Generator().manual_seed(0))  # [B,C,T,H,W]
    media = pixels.to(torch.float32).div(127.5).sub(1.0)  # [B,C,T,H,W]

    encoded = runner.encode(media)
    reconstruction = runner.decode(encoded)  # [B,C,T,H,W]

    assert runner.get_cds_latent(encoded) is encoded.latents
    assert tuple(encoded.latents.shape) == (2, 3, 5, 32, 48)
    torch.testing.assert_close(reconstruction, media, rtol=0.0, atol=0.0)


def test_kvae_runner_rejects_non_dense_media() -> None:
    runner = KVAEEvalRunner(
        _IdentityKVAE(),
        model_id="example/KVAE-3D-2.0-t4s16",
        revision="a" * 40,
        source_revision="b" * 40,
        patch_sha256=KVAE_DEFAULT_PATCH_SHA256,
    )

    try:
        runner.encode(torch.zeros(3, 16, 16))  # [C,H,W]
    except ValueError as error:
        assert "[B,C,T,H,W]" in str(error)
    else:
        raise AssertionError("Expected non-dense KVAE input to be rejected.")


def test_kvae_source_verifies_revision_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_revision = "a" * 40
    patch_sha256 = KVAE_DEFAULT_PATCH_SHA256
    monkeypatch.setenv("TOKENIZER_CACHE_DIR", str(tmp_path))
    source_path = tmp_path / "kvae_source" / f"{source_revision}-{patch_sha256}"
    model_source = source_path / "kvae" / "models" / "kvae_3d.py"
    model_source.parent.mkdir(parents=True)
    model_source.write_text("", encoding="utf-8")
    (source_path / "SOURCE_REVISION").write_text(f"{source_revision}\n", encoding="utf-8")
    (source_path / "PATCH_SHA256").write_text(f"{patch_sha256}\n", encoding="utf-8")

    assert _resolve_kvae_source(source_revision, patch_sha256) == source_path

    (source_path / "SOURCE_REVISION").write_text(f"{'b' * 40}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="KVAE source revision mismatch"):
        _resolve_kvae_source(source_revision, patch_sha256)

    (source_path / "SOURCE_REVISION").write_text(f"{source_revision}\n", encoding="utf-8")
    (source_path / "PATCH_SHA256").write_text(f"{'c' * 64}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="KVAE patch identity mismatch"):
        _resolve_kvae_source(source_revision, patch_sha256)


def test_kvae_source_rejects_revision_path_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOKENIZER_CACHE_DIR", str(tmp_path))

    with pytest.raises(ValueError, match="lowercase 40-character Git SHA"):
        _resolve_kvae_source("../../../shared/source", KVAE_DEFAULT_PATCH_SHA256)
