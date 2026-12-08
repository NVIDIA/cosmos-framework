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

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

pytestmark = [pytest.mark.L0]


def test_boundary_validation_reuses_each_encoded_chunk_for_noisy_decodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction as reconstruction_module

    encode_calls: list[torch.Tensor] = []
    decode_calls: list[torch.Tensor] = []
    observed_moments: list[tuple[torch.Tensor, int]] = []
    coords = torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32)  # [1,5]

    def fake_encode(
        model: object, dense_chunk: torch.Tensor, model_timing: object = None
    ) -> tuple[SparseTensor, SparseTensor]:
        del model, model_timing
        encode_calls.append(dense_chunk.clone())  # [1,16,H,W,3]
        feats = torch.tensor([[float(len(encode_calls))]])  # [1,1]
        latent = SparseTensor(feats=feats, coords=coords)  # [1,1]
        moments = SparseTensor(feats=torch.cat((feats, torch.zeros_like(feats)), dim=1), coords=coords)  # [1,2]
        return moments, latent

    def fake_decode(
        model: object,
        latent: SparseTensor,
        model_timing: object = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        del model, model_timing, device
        decode_calls.append(latent.feats.clone())  # [1,1]
        return torch.full((1, 16, 8, 8, 3), float(latent.feats[0, 0]))  # [1,16,8,8,3]

    monkeypatch.setattr(reconstruction_module, "_encode_sparse_eval_moments_and_latent_from_dense_media", fake_encode)
    monkeypatch.setattr(reconstruction_module, "_decode_sparse_eval_latent_to_dense_media", fake_decode)

    model = SimpleNamespace(network=SimpleNamespace(patch_size=(4, 16, 16), num_sample_frames_batch_size=16))
    dense_input = torch.zeros(1, 28, 8, 8, 3)  # [1,28,8,8,3]

    reconstruction, target, clean, variants = (
        reconstruction_module._reconstruct_video_with_boundary_padding_and_latent_variants(
            model=model,
            dense_input=dense_input,
            pad_frames=1,
            encode_chunk_size_before_padding=14,
            pixel_trim=True,
            latent_variant_builder=lambda latent, _chunk_start: {
                "noise0p05": latent.replace(latent.feats + 10.0),  # [1,1]
                "noise0p2": latent.replace(latent.feats + 20.0),  # [1,1]
            },
            latent_moments_observer=lambda moments, chunk_start: observed_moments.append(
                (moments.feats.clone(), chunk_start)
            ),
        )
    )

    assert len(encode_calls) == 2
    assert len(decode_calls) == 4
    assert tuple(reconstruction.shape) == (1, 28, 8, 8, 3)
    assert tuple(target.shape) == tuple(clean.shape) == (1, 14, 8, 8, 3)
    assert set(variants) == {"noise0p05", "noise0p2"}
    assert len(observed_moments) == 1
    torch.testing.assert_close(observed_moments[0][0], torch.tensor([[2.0, 0.0]]))
    assert observed_moments[0][1] == 14
