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


from __future__ import annotations

from typing import Any

import pytest
import torch

from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    MAX_RANGE_METERS,
    MIN_RANGE_METERS,
    RANGE_HEIGHT,
    TOKENIZER_WIDTH,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import V0_TRANSFER_RANGE_PROJECTION
from cosmos_framework.model.tokenizer.lidar.normalization import metric_lidar_to_network


class _StubTransformerVAE:
    """Record the temporal length of each call and pass frame values through."""

    mask_input_min_value = -1.0
    mask_input_eps = 0.02

    def __init__(self) -> None:
        self.encode_call_lengths: list[int] = []
        self.decode_call_lengths: list[int] = []
        self._input_T = 0

    def encode(self, model_input: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        self.encode_call_lengths.append(int(model_input.shape[2]))
        per_frame = model_input[:, :1, :, :1, :1]  # [B,1,T,1,1]
        latent = per_frame.expand(-1, 128, -1, 8, 64).clone()  # [B,128,T,8,64]
        return latent, (latent, torch.zeros_like(latent))

    def encode_streaming(
        self,
        model_input: torch.Tensor,
        *,
        chunk_frames: int,
        context_frames: int | None,
        sample_posterior: bool,
    ) -> torch.Tensor:
        del context_frames, sample_posterior
        return torch.cat(
            [
                self.encode(model_input[:, :, start : start + chunk_frames])[1][0]
                for start in range(0, model_input.shape[2], chunk_frames)
            ],
            dim=2,
        )

    def decode(self, latent: torch.Tensor, return_validity: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        del return_validity
        self.decode_call_lengths.append(int(latent.shape[2]))
        per_frame = latent[:, :1, :, :1, :1]  # [B,1,T,1,1]
        output = per_frame.expand(-1, 1, -1, RANGE_HEIGHT, TOKENIZER_WIDTH).clone()  # [B,1,T,128,1024]
        return output, torch.zeros_like(output)

    def decode_streaming(
        self,
        latent: torch.Tensor,
        *,
        chunk_frames: int,
        context_frames: int | None,
        return_validity: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del context_frames, return_validity
        chunks = [
            self.decode(latent[:, :, start : start + chunk_frames]) for start in range(0, latent.shape[2], chunk_frames)
        ]
        return torch.cat([chunk[0] for chunk in chunks], dim=2), torch.cat([chunk[1] for chunk in chunks], dim=2)


def _stub_tokenizer() -> Any:
    """Build an interface around a stub network, skipping the checkpoint load."""
    from cosmos_framework.runtime.manifests.lidar_tokenizer_v0 import LidarTokenizerV0Interface

    tokenizer = object.__new__(LidarTokenizerV0Interface)
    tokenizer.device = torch.device("cpu")
    tokenizer.dtype = torch.float32
    tokenizer.sample_posterior = False
    tokenizer.apply_validity_mask = False
    tokenizer.validity_threshold = 0.5
    tokenizer.streaming_chunk_frames = None
    tokenizer.streaming_context_frames = None
    tokenizer.range_projection = V0_TRANSFER_RANGE_PROJECTION
    tokenizer.min_range = V0_TRANSFER_RANGE_PROJECTION.min_range_m
    tokenizer.max_range = V0_TRANSFER_RANGE_PROJECTION.max_range_m
    tokenizer.model = _StubTransformerVAE()
    tokenizer.latent_mean = torch.zeros(1, 128, 1, 1, 1)  # [1,128,1,1,1]
    tokenizer.latent_std = torch.ones(1, 128, 1, 1, 1)  # [1,128,1,1,1]
    return tokenizer


@pytest.mark.L0
@pytest.mark.CPU
def test_encode_passes_the_whole_clip_in_one_call() -> None:
    """Chunking the clip would seam it: the bottleneck keeps no state across calls."""
    tokenizer = _stub_tokenizer()
    frames = torch.arange(96, dtype=torch.float32).reshape(1, 1, 96, 1, 1)  # [1,1,96,1,1]
    state = frames.expand(1, 1, 96, RANGE_HEIGHT, TOKENIZER_WIDTH).contiguous()  # [1,1,96,128,1024]

    latent = tokenizer.encode(state)  # [1,128,96,8,64]

    assert latent.shape == (1, 128, 96, 8, 64)
    assert tokenizer.model.encode_call_lengths == [96]
    torch.testing.assert_close(latent[0, 0, :, 0, 0], frames.reshape(-1))  # [96]


@pytest.mark.L0
@pytest.mark.CPU
def test_encode_ignores_an_empty_intensity_channel() -> None:
    tokenizer = _stub_tokenizer()
    frames = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4, 1, 1)
    range_only = frames.expand(1, 1, 4, RANGE_HEIGHT, TOKENIZER_WIDTH).contiguous()
    with_intensity = torch.cat((range_only, torch.full_like(range_only, 0.7)), dim=1)

    torch.testing.assert_close(tokenizer.encode(with_intensity), tokenizer.encode(range_only))


@pytest.mark.L0
@pytest.mark.CPU
def test_encode_metric_three_channel_uses_shared_normalization() -> None:
    """V0 encode must run the same range/intensity map as V1 before dropping intensity."""
    tokenizer = _stub_tokenizer()
    metric = torch.zeros(1, 3, 1, RANGE_HEIGHT, TOKENIZER_WIDTH)
    metric[0, 0, 0, 0, 0] = 52.5  # midpoint of [5, 100] m -> normalized 0
    metric[0, 1, 0, 0, 0] = 0.4
    metric[0, 2, 0, 0, 0] = 1.0

    expected, valid = metric_lidar_to_network(metric, min_range=MIN_RANGE_METERS, max_range=MAX_RANGE_METERS)
    prepared = tokenizer._prepare_encoder_input(metric)

    assert prepared.shape == (1, 2, 1, RANGE_HEIGHT, TOKENIZER_WIDTH)
    torch.testing.assert_close(prepared[:, :1], expected[:, :1])
    torch.testing.assert_close(prepared[:, 1:2], valid)
    assert expected.shape[1] == 3
    assert float(expected[0, 1, 0, 0, 0]) == pytest.approx(-0.2)  # 0.4 in [0, 1] -> [-1, 1]
    assert float(tokenizer.encode(metric)[0, 0, 0, 0, 0]) == pytest.approx(0.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_passes_the_whole_latent_in_one_call() -> None:
    """The normalized view is the one that shows the network's own values unchanged."""
    tokenizer = _stub_tokenizer()
    values = torch.arange(96, dtype=torch.float32).reshape(1, 1, 96, 1, 1)  # [1,1,96,1,1]
    latent = values.expand(1, 128, 96, 8, 64).contiguous()  # [1,128,96,8,64]

    reconstruction, validity = tokenizer.decode_normalized(latent, return_validity=True)  # [1,3,96,128,1024]

    assert reconstruction.shape == (1, 3, 96, RANGE_HEIGHT, TOKENIZER_WIDTH)
    assert validity.shape == (1, 1, 96, RANGE_HEIGHT, TOKENIZER_WIDTH)
    assert tokenizer.model.decode_call_lengths == [96]
    torch.testing.assert_close(reconstruction[0, 0, :, 0, 0], values.reshape(-1))  # [96]
    # V0 predicts no intensity, so the channel carries the shared absent fill.
    torch.testing.assert_close(reconstruction[0, 1], torch.full_like(reconstruction[0, 1], -1.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_takes_a_per_call_validity_threshold() -> None:
    """Sweeping the cut must not require rebuilding the tokenizer.

    The stub's zero logits sit exactly at probability 0.5, so the default cut
    keeps every ray and any stricter cut drops all of them.
    """
    tokenizer = _stub_tokenizer()
    tokenizer.apply_validity_mask = True
    latent = torch.full((1, 128, 2, 8, 64), 0.25)

    kept = tokenizer.decode(latent)
    dropped = tokenizer.decode(latent, validity_threshold=0.7)

    # 0.25 normalized, read back over the [5, 100] m span.
    assert float(kept[:, :1].min()) == pytest.approx(64.375)
    assert float(kept[:, 2:3].min()) == 1.0
    # A dropped ray is zeroed in metres and marked invalid, exactly as V1 reports one.
    assert float(dropped[:, :1].max()) == 0.0
    assert float(dropped[:, 2:3].max()) == 0.0
    with pytest.raises(ValueError, match="validity_threshold"):
        tokenizer.decode(latent, validity_threshold=1.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_configured_streaming_windows_long_clips() -> None:
    tokenizer = _stub_tokenizer()
    tokenizer.streaming_chunk_frames = 9
    tokenizer.streaming_context_frames = 9
    state = torch.zeros(1, 1, 20, RANGE_HEIGHT, TOKENIZER_WIDTH)

    latent = tokenizer.encode(state)
    reconstruction = tokenizer.decode(latent)

    assert tokenizer.model.encode_call_lengths == [9, 9, 2]
    assert tokenizer.model.decode_call_lengths == [9, 9, 2]
    assert reconstruction.shape == (1, 3, *state.shape[2:])


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_lidar_encode_decode_shapes_random_weights() -> None:
    """Construct LiDAR tokenizer with random weights and check encode/decode shapes."""
    pytest.importorskip("natten")
    from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import (
        DEFAULT_INPUT_RESOLUTION,
        DEFAULT_LATENT_SPATIAL,
        LidarTokenizerV1Interface,
    )

    tokenizer = LidarTokenizerV1Interface(
        vae_path=None,
        load_checkpoint=False,
        device="cuda",
        apply_validity_mask=True,
    )
    num_frames = 2
    state = torch.zeros(
        (1, 3, num_frames, *DEFAULT_INPUT_RESOLUTION),
        device="cuda",
        dtype=torch.float32,
    )
    # One valid ray with metric range, unit intensity, and mask=1.
    state[0, 0, :, 0, 0] = 150.0
    state[0, 1, :, 0, 0] = 0.5
    state[0, 2, :, 0, 0] = 1.0

    latent = tokenizer.encode(state)
    recon, validity = tokenizer.decode(latent, return_validity=True)

    assert latent.shape == (1, 128, num_frames, *DEFAULT_LATENT_SPATIAL)
    assert recon.shape == (1, 3, num_frames, *DEFAULT_INPUT_RESOLUTION)
    assert validity is not None and validity.shape == (1, 1, num_frames, *DEFAULT_INPUT_RESOLUTION)
    assert torch.isfinite(latent).all()
    assert torch.isfinite(recon).all()
    assert tokenizer.spatial_compression_factor == 8
    assert tokenizer.spatial_compression == (8, 16)
    assert tokenizer.temporal_compression_factor == 1


class _StubV1TransformerVAE:
    """Replay a fixed 3-channel decode (normalized range, intensity, mask logits)."""

    def __init__(self, output: torch.Tensor) -> None:
        self.output = output
        self._input_T = 0

    def decode(self, latent: torch.Tensor, return_validity: bool = False) -> torch.Tensor:
        del latent, return_validity
        return self.output


def _stub_v1_tokenizer(mask_logits: list[float]) -> Any:
    """Build a V1 interface over a stub network, skipping the checkpoint load.

    Range and intensity decode at normalized ``0.0``, which is 52.5 m and 0.5
    intensity over the ``[5, 100]`` m span the transfer recipes train on.
    """
    from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import LidarTokenizerV1Interface

    output = torch.zeros((1, 3, 1, 1, len(mask_logits)))
    output[0, 2, 0, 0] = torch.tensor(mask_logits)

    tokenizer = object.__new__(LidarTokenizerV1Interface)
    tokenizer.device = torch.device("cpu")
    tokenizer.dtype = torch.float32
    tokenizer.sample_posterior = False
    tokenizer.apply_validity_mask = True
    tokenizer.validity_threshold = 0.5
    tokenizer.streaming_chunk_frames = None
    tokenizer.streaming_context_frames = None
    tokenizer.min_range = 5.0
    tokenizer.max_range = 100.0
    tokenizer.model = _StubV1TransformerVAE(output)
    tokenizer.latent_mean = torch.zeros(1, 128, 1, 1, 1)  # [1,128,1,1,1]
    tokenizer.latent_std = torch.ones(1, 128, 1, 1, 1)  # [1,128,1,1,1]
    return tokenizer


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_resolves_the_mask_channel_to_the_dataloader_convention() -> None:
    """A decoded clip must carry ``{0, 1}`` in channel 2, like a dataloader clip.

    Handing out raw logits is what pushed the sigmoid into the display path,
    where it drifted out of step with the cut applied to range and intensity.
    """
    tokenizer = _stub_v1_tokenizer([2.0, -2.0])
    latent = torch.zeros((1, 128, 1, 1, 2))

    output = tokenizer.decode(latent)

    assert output.shape == (1, 3, 1, 1, 2)
    assert output[0, 2, 0, 0].tolist() == [1.0, 0.0]
    # The kept ray decodes to metric range; the dropped one is zeroed alongside.
    assert output[0, 0, 0, 0].tolist() == pytest.approx([52.5, 0.0])
    assert output[0, 1, 0, 0].tolist() == pytest.approx([0.5, 0.0])


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_without_a_cut_hands_out_probability_not_logits() -> None:
    """``apply_mask=False`` leaves nothing to resolve, so the probability passes through.

    A reader's own ``> 0.5`` then reproduces what the default cut would have done.
    """
    tokenizer = _stub_v1_tokenizer([2.0, -2.0])
    latent = torch.zeros((1, 128, 1, 1, 2))

    output = tokenizer.decode(latent, apply_mask=False)

    channel = output[0, 2, 0, 0]
    torch.testing.assert_close(channel, torch.sigmoid(torch.tensor([2.0, -2.0])))
    assert bool(((channel > 0.0) & (channel < 1.0)).all())


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_normalized_resolves_the_mask_channel_too() -> None:
    """The normalized path feeds the same visualizers, so it cannot disagree."""
    tokenizer = _stub_v1_tokenizer([2.0, -2.0])
    latent = torch.zeros((1, 128, 1, 1, 2))

    output = tokenizer.decode_normalized(latent)

    assert output[0, 2, 0, 0].tolist() == [1.0, 0.0]


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_validity_threshold_moves_the_resolved_mask() -> None:
    """Sweeping the cut must show up in the mask consumers read, not just in range."""
    tokenizer = _stub_v1_tokenizer([2.0])  # sigmoid ~0.881
    latent = torch.zeros((1, 128, 1, 1, 1))

    assert tokenizer.decode(latent)[0, 2, 0, 0].tolist() == [1.0]
    assert tokenizer.decode(latent, validity_threshold=0.95)[0, 2, 0, 0].tolist() == [0.0]
    with pytest.raises(ValueError, match="validity_threshold"):
        tokenizer.decode(latent, validity_threshold=1.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_decoded_mask_channel_survives_the_display_path() -> None:
    """End to end: what decode resolves is what the visualizer renders."""
    from cosmos_framework.data.tokenizer.lidar.postprocessing import prepare_range_for_display

    tokenizer = _stub_v1_tokenizer([2.0, -2.0])
    latent = torch.zeros((1, 128, 1, 1, 2))

    normalized, valid, lo, hi = prepare_range_for_display(tokenizer.decode(latent))

    assert (lo, hi) == (5.0, 100.0)
    assert valid is not None and valid.flatten().tolist() == [True, False]
    assert normalized.flatten()[0].item() == pytest.approx(0.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_v0_and_v1_decode_agree_on_the_public_contract() -> None:
    """Both versions hand out the same channels, in the same units, resolved the same way.

    A consumer that has to ask which tokenizer produced a clip is one refactor away
    from unnormalizing metres or colorizing a sentinel, and neither fails loudly:
    both are finite tensors of the right shape.
    """
    v0 = _stub_tokenizer()
    v0.apply_validity_mask = True
    v1 = _stub_v1_tokenizer([2.0, -2.0])

    # Both stubs decode range at normalized 0.0, the midpoint of the shared [5, 100] m span.
    v0_out = v0.decode(torch.zeros((1, 128, 1, 8, 64)))
    v1_out = v1.decode(torch.zeros((1, 128, 1, 1, 2)))

    assert v0_out.shape[1] == v1_out.shape[1] == 3
    # Channel 0 is metres on both, not one version's normalized sentinel.
    assert float(v0_out[0, 0, 0, 0, 0]) == pytest.approx(52.5)
    assert float(v1_out[0, 0, 0, 0, 0]) == pytest.approx(52.5)
    # Channel 2 is resolved to {0, 1} on both, never left as a logit.
    assert set(v0_out[0, 2].unique().tolist()) <= {0.0, 1.0}
    assert set(v1_out[0, 2].unique().tolist()) <= {0.0, 1.0}
    # V0 carries no intensity and reports that as zero, not as a missing channel.
    torch.testing.assert_close(v0_out[0, 1], torch.zeros_like(v0_out[0, 1]))


@pytest.mark.L0
@pytest.mark.CPU
def test_v0_decode_reaches_the_display_path_without_a_version_branch() -> None:
    """The renderer's metric branch has to read a V0 clip, since V0 now lands there.

    Previously a V0 clip took the ``< 3`` channel branch and the renderer recovered
    validity from the range sentinel; now it carries a resolved mask like any other.
    """
    from cosmos_framework.data.tokenizer.lidar.postprocessing import prepare_range_for_display

    tokenizer = _stub_tokenizer()
    tokenizer.apply_validity_mask = True

    normalized, valid, lo, hi = prepare_range_for_display(tokenizer.decode(torch.zeros((1, 128, 1, 8, 64))))

    assert (lo, hi) == (5.0, 100.0)
    # Read back off the metric channel, the midpoint returns to normalized 0.
    assert normalized.flatten()[0].item() == pytest.approx(0.0)
    assert valid is not None and bool(valid.all())
