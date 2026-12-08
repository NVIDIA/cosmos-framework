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

"""Unit coverage for decoder-only VideoMAE adversarial tuning."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.videomae_adversarial import (
    LocalBatchNorm1d,
    UniAEVideoMAEAdversary,
    VideoMAEAdversarialConfig,
    native_square_crop_from_shared_position,
    uniform_temporal_indices,
)


class _TinyVideoBackbone(nn.Module):
    """Small differentiable backbone exposing the VideoMAE hidden-state API."""

    def __init__(self, hidden_size: int = 8, depth: int = 2) -> None:
        super().__init__()
        self.config: SimpleNamespace = SimpleNamespace(hidden_size=hidden_size, num_frames=4)
        self.projection: nn.Linear = nn.Linear(3, hidden_size)
        self.blocks: nn.ModuleList = nn.ModuleList(nn.Linear(hidden_size, hidden_size) for _ in range(depth))
        self.last_pixel_values: torch.Tensor | None = None

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        output_hidden_states: bool,
        return_dict: bool,
    ) -> SimpleNamespace:
        assert output_hidden_states
        assert return_dict
        self.last_pixel_values = pixel_values.detach().clone()  # [B,T,3,H,W]
        pooled = pixel_values.mean(dim=(-2, -1))  # [B,T,3]
        hidden = self.projection(pooled)  # [B,T,D]
        hidden_states = [hidden]
        for block in self.blocks:
            hidden = hidden + torch.tanh(block(hidden))  # [B,T,D]
            hidden_states.append(hidden)
        return SimpleNamespace(hidden_states=tuple(hidden_states))


def _adversarial_config(**overrides: object) -> VideoMAEAdversarialConfig:
    values: dict[str, object] = {
        "enabled": True,
        "num_frames": 4,
        "preprocess_size": 16,
        "feature_taps": (0, 1),
        "head_kernel_size": 3,
        "local_batch_size": 2,
        "spectral_norm": False,
        "diff_augment_probability": 0.0,
    }
    values.update(overrides)
    return VideoMAEAdversarialConfig(**values)


@pytest.mark.L0
def test_uniform_temporal_indices_preserve_16_sample_96_and_repeat_4() -> None:
    device = torch.device("cpu")
    identity = uniform_temporal_indices(16, 16, device=device)  # [16]
    long_clip = uniform_temporal_indices(96, 16, device=device)  # [16]
    short_clip = uniform_temporal_indices(4, 16, device=device)  # [16]

    torch.testing.assert_close(identity, torch.arange(16))
    torch.testing.assert_close(long_clip, torch.arange(3, 96, 6))
    torch.testing.assert_close(short_clip, torch.arange(4).repeat_interleave(4))


@pytest.mark.L0
def test_prepare_paired_batches_accept_native_4_16_and_96_frame_clips() -> None:
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(num_frames=16),
        backbone=_TinyVideoBackbone(),
    )
    short = torch.linspace(-1.0, 1.0, 16 * 3 * 10 * 12).reshape(16, 3, 10, 12)  # [16,3,10,12]
    long = torch.linspace(-1.0, 1.0, 96 * 3 * 10 * 12).reshape(96, 3, 10, 12)  # [96,3,10,12]
    very_short = torch.linspace(-1.0, 1.0, 4 * 3 * 10 * 12).reshape(4, 3, 10, 12)  # [4,3,10,12]

    prepared_real, prepared_fake = adversary.prepare_paired_batches(
        [very_short, short, long],
        [very_short.clone(), short.clone(), long.clone()],
    )  # two [3,16,3,10,12]

    assert prepared_real.shape == (3, 16, 3, 10, 12)
    assert float(prepared_real.amin()) >= 0.0
    assert float(prepared_real.amax()) <= 1.0
    torch.testing.assert_close(prepared_fake, prepared_real)


@pytest.mark.L0
def test_preprocessing_resizes_after_native_input_and_uses_imagenet_normalization() -> None:
    backbone = _TinyVideoBackbone()
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(preprocess_size=16),
        backbone=backbone,
    )
    native = torch.linspace(-1.0, 1.0, 4 * 3 * 8 * 12).reshape(4, 3, 8, 12)  # [4,3,8,12]
    prepared, _prepared_fake = adversary.prepare_paired_batches([native], [native.clone()])  # [1,4,3,8,12]

    adversary.discriminator(prepared)  # [1,L]

    assert backbone.last_pixel_values is not None
    frames = prepared.reshape(4, 3, 8, 12)  # [B*T,3,H,W]
    resized = torch.nn.functional.interpolate(
        frames,
        size=(16, 16),
        mode="bicubic",
        align_corners=False,
    ).reshape(1, 4, 3, 16, 16)  # [B,T,3,R,R]
    mean = adversary.discriminator.image_mean  # [1,1,3,1,1]
    std = adversary.discriminator.image_std  # [1,1,3,1,1]
    expected = (resized - mean) / std  # [B,T,3,R,R]
    torch.testing.assert_close(backbone.last_pixel_values, expected)


@pytest.mark.L0
def test_native_direct_maps_positions_across_orientations_and_resolutions() -> None:
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(
            spatial_view_source="native_direct",
            shared_crop_size=4,
            preprocess_size=4,
        ),
        backbone=_TinyVideoBackbone(),
    )

    def make_video(height: int, width: int) -> torch.Tensor:
        pixels = torch.arange(height * width, dtype=torch.float32).reshape(1, 1, height, width) / 100.0 - 0.5
        return pixels.expand(4, 3, height, width).clone()  # [T,3,H,W]

    landscape = make_video(4, 8)
    portrait = make_video(8, 4)
    square = make_video(4, 4)
    large_square = make_video(6, 6)
    real_videos = [landscape, portrait, square, large_square]
    fake_videos = [video + 0.2 for video in real_videos]
    positions = [(0, 2), (2, 0), (0, 0), (0, 0)]

    prepared_real, prepared_fake = adversary.prepare_paired_batches(
        real_videos,
        fake_videos,
        shared_crop_positions=positions,
    )  # two [4,4,3,4,4]

    expected_inputs = (
        landscape[:, :, :, 2:6],
        portrait[:, :, 2:6, :],
        square,
        large_square,
    )
    expected_real = torch.stack(
        tuple(
            torch.nn.functional.interpolate(
                (video + 1.0) * 0.5,
                size=(4, 4),
                mode="bicubic",
                align_corners=False,
            )
            for video in expected_inputs
        ),
        dim=0,
    )
    assert prepared_real.shape == (4, 4, 3, 4, 4)
    torch.testing.assert_close(prepared_real, expected_real)
    torch.testing.assert_close(prepared_fake - prepared_real, torch.full_like(prepared_real, 0.1))


@pytest.mark.L0
def test_native_direct_replays_temporal_rng_and_preserves_fake_gradients() -> None:
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(
            num_frames=4,
            temporal_views=("global", "local"),
            spatial_view_source="native_direct",
            shared_crop_size=4,
            preprocess_size=4,
        ),
        backbone=_TinyVideoBackbone(),
    )
    real = torch.linspace(-0.5, 0.5, 8 * 3 * 4 * 8).reshape(8, 3, 4, 8)  # [T,3,H,W]
    fake = (real.detach().clone() + 0.1).requires_grad_(True)  # [T,3,H,W]
    torch.manual_seed(123)
    replay_state = torch.random.get_rng_state()

    first_real, first_fake = adversary.prepare_paired_batches(
        [real],
        [fake],
        shared_crop_positions=[(0, 2)],
    )
    torch.random.set_rng_state(replay_state)
    replay_real, replay_fake = adversary.prepare_paired_batches(
        [real],
        [fake],
        shared_crop_positions=[(0, 2)],
    )

    torch.testing.assert_close(replay_real, first_real)
    torch.testing.assert_close(replay_fake, first_fake)
    torch.testing.assert_close(first_fake - first_real, torch.full_like(first_real, 0.05))
    first_fake.sum().backward()
    assert fake.grad is not None and torch.count_nonzero(fake.grad) > 0


@pytest.mark.L0
def test_native_direct_requires_one_shared_position_per_pair() -> None:
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(spatial_view_source="native_direct"),
        backbone=_TinyVideoBackbone(),
    )
    video = torch.zeros(4, 3, 8, 12)  # [T,3,H,W]

    with pytest.raises(ValueError, match="one shared crop position"):
        adversary.prepare_paired_batches([video], [video.clone()])


@pytest.mark.L0
def test_native_square_crop_clips_out_of_range_shared_position() -> None:
    video = torch.arange(4 * 3 * 4 * 8, dtype=torch.float32).reshape(4, 3, 4, 8)  # [T,3,H,W]

    cropped = native_square_crop_from_shared_position(
        video,
        shared_crop_position=(-7, 99),
        shared_crop_size=4,
    )

    torch.testing.assert_close(cropped, video[:, :, :, 4:8])


@pytest.mark.L0
def test_local_batch_norm_uses_virtual_groups() -> None:
    normalization = LocalBatchNorm1d(channels=3, virtual_batch_size=2)
    features = torch.randn(4, 3, 7)  # [B,C,N]

    normalized = normalization(features)  # [B,C,N]
    grouped = normalized.reshape(2, 2, 3, 7)  # [G,b,C,N]

    torch.testing.assert_close(grouped.mean(dim=(1, 3)), torch.zeros(2, 3), atol=1.0e-5, rtol=0.0)
    torch.testing.assert_close(grouped.var(dim=(1, 3), unbiased=False), torch.ones(2, 3), atol=2.0e-5, rtol=0.0)


@pytest.mark.L0
def test_local_batch_norm_supports_uneven_final_group() -> None:
    normalization = LocalBatchNorm1d(channels=3, virtual_batch_size=8)
    features = torch.randn(9, 3, 7)  # [B,C,N]

    normalized = normalization(features)  # [B,C,N]
    first_group = normalized[:8]  # [8,C,N]
    final_group = normalized[8:]  # [1,C,N]

    torch.testing.assert_close(first_group.mean(dim=(0, 2)), torch.zeros(3), atol=1.0e-5, rtol=0.0)
    torch.testing.assert_close(first_group.var(dim=(0, 2), unbiased=False), torch.ones(3), atol=2.0e-5, rtol=0.0)
    torch.testing.assert_close(final_group.mean(dim=(0, 2)), torch.zeros(3), atol=1.0e-5, rtol=0.0)
    torch.testing.assert_close(final_group.var(dim=(0, 2), unbiased=False), torch.ones(3), atol=2.0e-5, rtol=0.0)


@pytest.mark.L0
def test_losses_isolate_generator_and_discriminator_gradients_and_checkpoint_lecam() -> None:
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(),
        backbone=_TinyVideoBackbone(),
    )
    real = torch.rand(2, 4, 3, 16, 16)  # [B,T,3,H,W]
    fake = torch.rand(2, 4, 3, 16, 16, requires_grad=True)  # [B,T,3,H,W]

    generator_loss, discriminator_loss, metrics = adversary.compute_losses(
        real,
        fake,
        update_discriminator=True,
    )
    assert discriminator_loss is not None
    total = 0.3 * generator_loss + discriminator_loss  # []
    total.backward()

    assert torch.isfinite(total)
    assert fake.grad is not None and torch.isfinite(fake.grad).all()
    assert any(parameter.grad is not None for parameter in adversary.discriminator.heads.parameters())
    assert all(parameter.grad is None for parameter in adversary.discriminator.backbone.parameters())
    assert int(adversary.lecam_updates.item()) == 1
    assert set(metrics) >= {"generator", "discriminator", "logit_gap"}

    restored = UniAEVideoMAEAdversary(
        _adversarial_config(),
        backbone=_TinyVideoBackbone(),
    )
    restored.load_state_dict(adversary.state_dict(), strict=True)
    torch.testing.assert_close(restored.lecam_real_ema, adversary.lecam_real_ema)
    torch.testing.assert_close(restored.lecam_fake_ema, adversary.lecam_fake_ema)
    torch.testing.assert_close(restored.lecam_updates, adversary.lecam_updates)


@pytest.mark.L0
def test_single_rank_process_group_skips_adversarial_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(),
        backbone=_TinyVideoBackbone(),
    )
    real = torch.rand(2, 4, 3, 16, 16)  # [B,T,3,H,W]
    fake = torch.rand(2, 4, 3, 16, 16, requires_grad=True)  # [B,T,3,H,W]

    def fail_all_reduce(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("A singleton process group must not issue an adversarial collective.")

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", fail_all_reduce)

    generator_loss, discriminator_loss, _metrics = adversary.compute_losses(
        real,
        fake,
        update_discriminator=True,
    )

    assert torch.isfinite(generator_loss)
    assert discriminator_loss is not None and torch.isfinite(discriminator_loss)
    assert int(adversary.lecam_updates.item()) == 1


@pytest.mark.L0
def test_non_update_window_leaves_discriminator_heads_without_gradients() -> None:
    adversary = UniAEVideoMAEAdversary(
        _adversarial_config(),
        backbone=_TinyVideoBackbone(),
    )
    real = torch.rand(2, 4, 3, 16, 16)  # [B,T,3,H,W]
    fake = torch.rand(2, 4, 3, 16, 16, requires_grad=True)  # [B,T,3,H,W]

    generator_loss, discriminator_loss, _metrics = adversary.compute_losses(
        real,
        fake,
        update_discriminator=False,
    )
    generator_loss.backward()

    assert discriminator_loss is None
    assert fake.grad is not None
    assert all(parameter.grad is None for parameter in adversary.discriminator.heads.parameters())


@pytest.mark.L0
def test_optimizer_keeps_reference_discriminator_adamw_group() -> None:
    from cosmos_framework.trainer.optimization.tokenizer.uniae import create_param_groups

    class _TrainingGraph(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder: nn.Linear = nn.Linear(8, 8)
            self.video_adversary: UniAEVideoMAEAdversary = UniAEVideoMAEAdversary(
                _adversarial_config(),
                backbone=_TinyVideoBackbone(),
            )

    graph = _TrainingGraph()
    groups = create_param_groups(
        graph,
        base_lr=5.0e-5,
        weight_decay=0.0,
        adversarial_discriminator_lr=2.0e-5,
        adversarial_discriminator_betas=OmegaConf.create([0.9, 0.95]),
        adversarial_discriminator_weight_decay=1.0e-4,
    )
    groups_by_name = {str(group["name"]): group for group in groups}

    discriminator_group = groups_by_name["adversarial_discriminator"]
    assert discriminator_group["lr"] == 2.0e-5
    assert discriminator_group["betas"] == (0.9, 0.95)
    assert isinstance(discriminator_group["betas"], tuple)
    assert discriminator_group["weight_decay"] == 1.0e-4
    assert {id(parameter) for parameter in discriminator_group["params"]} == {
        id(parameter) for parameter in graph.video_adversary.discriminator.heads.parameters()
    }
