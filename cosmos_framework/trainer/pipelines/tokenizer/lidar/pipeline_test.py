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

from pathlib import Path

import pytest
import torch

from cosmos_framework.configs.core.config import PowerEMAConfig
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.model.tokenizer.lidar.geometry import pandar128_ray_directions
from cosmos_framework.model.tokenizer.lidar.normalization import metric_lidar_to_network
from cosmos_framework.trainer.pipelines.tokenizer.lidar import pipeline as model_module
from cosmos_framework.trainer.pipelines.tokenizer.lidar.config import LidarTokenizerModelConfig
from cosmos_framework.trainer.pipelines.tokenizer.lidar.executor import LidarTokenizerExecutor
from cosmos_framework.trainer.pipelines.tokenizer.lidar.loss import LidarVAELoss
from cosmos_framework.trainer.pipelines.tokenizer.lidar.pipeline import LidarTokenizerPipeline


class _StubNetwork(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, video: torch.Tensor) -> dict[str, object]:
        batch, _, frames, _, _ = video.shape
        latent = self.anchor.expand(batch, 1, frames, 1, 1)
        posterior = torch.zeros_like(latent)
        return {
            "reconstructions": video,
            "latent": latent,
            "posteriors": (posterior, posterior),
        }


class _StubLoss(torch.nn.Module):
    needs_points = False

    def forward(self, **kwargs: object) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reconstructions = kwargs["reconstructions"]
        assert isinstance(reconstructions, torch.Tensor)
        zero = reconstructions.sum() * 0.0
        return zero, {
            "loss": zero,
            "loss_recon": zero,
            "loss_range_recon": zero,
            "loss_intensity_recon": zero,
            "range_mae_meters": zero,
            "loss_kl": zero,
            "loss_validity": zero,
            "loss_point": zero,
            "loss_gradient": zero,
        }


def _stub_model() -> LidarTokenizerPipeline:
    model = LidarTokenizerPipeline.__new__(LidarTokenizerPipeline)
    torch.nn.Module.__init__(model)
    model.network = _StubNetwork()
    model.loss_fn = _StubLoss()
    model._autocast_dtype = None
    model.semantic_width = 1
    model.register_buffer("min_range", torch.tensor(1.0), persistent=True)
    model.register_buffer("max_range", torch.tensor(100.0), persistent=True)
    return model


def _stub_model_with_latent_stats() -> LidarTokenizerPipeline:
    model = _stub_model()
    model.latent_stats_ema_momentum = 0.9
    model.register_buffer("latent_mean", torch.zeros(1, 1, 1, 1, 1), persistent=True)
    model.register_buffer("latent_std", torch.ones(1, 1, 1, 1, 1), persistent=True)
    model.register_buffer("_latent_stats_initialized", torch.tensor(False, dtype=torch.bool), persistent=True)
    return model


@pytest.mark.L0
@pytest.mark.CPU
def test_validation_does_not_update_training_latent_statistics() -> None:
    model = _stub_model()
    executor = LidarTokenizerExecutor(model)
    updates: list[torch.Tensor] = []
    executor._update_latent_stats_ema = lambda latent: updates.append(latent)
    model.train()
    batch = {"video": torch.zeros(1, 3, 2, 1, 1)}

    executor.validation_step(batch, iteration=0)

    assert updates == []
    assert model.network.training

    executor.training_step(batch, iteration=1)
    assert len(updates) == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_distributed_latent_stats_include_variance_between_rank_means(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _stub_model_with_latent_stats()
    latent = torch.tensor([0.0, 2.0]).reshape(1, 1, 2, 1, 1)
    all_reduce_calls = 0

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def fake_all_reduce(tensor: torch.Tensor, op: object) -> None:
        nonlocal all_reduce_calls
        assert op == torch.distributed.ReduceOp.SUM
        if tensor.ndim == 0:
            tensor.add_(2.0)
        else:
            tensor[0].add_(20.0)
            tensor[1].add_(200.0)
        all_reduce_calls += 1

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    LidarTokenizerExecutor(model)._update_latent_stats_ema(latent)

    assert all_reduce_calls == 2
    torch.testing.assert_close(model.latent_mean, torch.full_like(model.latent_mean, 5.5))
    torch.testing.assert_close(model.latent_std, torch.full_like(model.latent_std, (20.75 + 1e-6) ** 0.5))


@pytest.mark.L0
@pytest.mark.CPU
def test_training_step_excludes_circular_padding_from_loss_and_output() -> None:
    model = _stub_model()
    model.semantic_width = 4
    executor = LidarTokenizerExecutor(model)
    executor._update_latent_stats_ema = lambda latent: None
    video = torch.arange(8, dtype=torch.float32).reshape(1, 1, 1, 1, 8).expand(1, 3, 1, 1, 8).clone()
    batch = {
        "video": video,
        "target": video[:, :2, :, :, 2:6].clone(),
        "valid_mask": torch.ones(1, 1, 1, 1, 4),
    }

    output, _ = executor.training_step(batch, iteration=1)

    normalized_video, _ = metric_lidar_to_network(video, min_range=model.min_range, max_range=model.max_range)
    assert output["reconstructions"].shape == (1, 3, 1, 1, 4)
    torch.testing.assert_close(output["reconstructions"], normalized_video[..., 2:6])
    assert output["inputs"].shape == (1, 3, 1, 1, 4)


@pytest.mark.L0
@pytest.mark.CPU
def test_latent_stats_initialization_state_survives_checkpoint_round_trip() -> None:
    model = _stub_model_with_latent_stats()
    model.latent_mean.fill_(3.0)
    model.latent_std.fill_(4.0)
    model._latent_stats_initialized.fill_(True)

    restored = _stub_model_with_latent_stats()
    restored.load_state_dict(model.state_dict(), strict=True)
    LidarTokenizerExecutor(restored)._update_latent_stats_ema(torch.zeros(2, 1, 1, 1, 1))

    assert bool(restored._latent_stats_initialized.item())
    torch.testing.assert_close(restored.latent_mean, torch.full_like(restored.latent_mean, 2.7))
    torch.testing.assert_close(restored.latent_std, torch.full_like(restored.latent_std, 3.6001))


@pytest.mark.L0
@pytest.mark.CPU
def test_legacy_checkpoint_latent_stats_are_treated_as_initialized() -> None:
    model = _stub_model_with_latent_stats()
    model.latent_mean.fill_(3.0)
    model.latent_std.fill_(4.0)
    legacy_state = model.state_dict()
    del legacy_state["_latent_stats_initialized"]

    restored = _stub_model_with_latent_stats()
    restored.load_state_dict(legacy_state, strict=True)

    assert bool(restored._latent_stats_initialized.item())
    torch.testing.assert_close(restored.latent_mean, torch.full_like(restored.latent_mean, 3.0))
    torch.testing.assert_close(restored.latent_std, torch.full_like(restored.latent_std, 4.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_range_to_points_drops_rays_outside_the_sensor_band() -> None:
    """Only rays strictly inside the metric span become points.

    A prediction is clamped to the affine's ends before unprojection, so an
    overshoot lands exactly on the far edge and is then dropped rather than
    being scored as a 100 m return. Both band edges go too: the near edge is
    also where the normalization parks dropped rays, so a point there would be
    fill masquerading as geometry.
    """
    projection = LidarRangeProjectionConfig(semantic_width=4, model_width=4, min_range_m=5.0, max_range_m=100.0)
    model = _stub_model()
    model.min_range.fill_(projection.min_range_m)
    model.max_range.fill_(projection.max_range_m)
    rays = torch.from_numpy(pandar128_ray_directions(range_projection=projection))  # [128,4,3]
    model.register_buffer("ray_directions", rays[None, None], persistent=False)  # [1,1,128,4,3]
    normalized = torch.tensor([-1.0, 0.0, 1.0, 2.0]).reshape(1, 1, 1, 1, 4).expand(1, 1, 1, 128, 4)  # [1,1,1,128,4]

    points = model._range_to_points(normalized.contiguous())  # [1,1,128,4,3]

    assert points.shape == (1, 1, 128, 4, 3)
    # Directions are unit length, so a point's norm is the range it encodes.
    radius = points.norm(dim=-1)  # [1,1,128,4]
    torch.testing.assert_close(radius[..., 0], torch.zeros(1, 1, 128), msg="near edge")
    torch.testing.assert_close(radius[..., 1], torch.full((1, 1, 128), 52.5), msg="mid span")
    torch.testing.assert_close(radius[..., 2], torch.zeros(1, 1, 128), msg="far edge")
    torch.testing.assert_close(radius[..., 3], torch.zeros(1, 1, 128), msg="overshoot")


class _ScaledStubNetwork(torch.nn.Module):
    """A reconstruction that depends on a parameter, so gradients have a path."""

    def __init__(self) -> None:
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, video: torch.Tensor) -> dict[str, object]:
        batch, _, frames, _, _ = video.shape
        latent = self.gain.expand(batch, 1, frames, 1, 1)
        posterior = torch.zeros_like(latent)
        return {
            "reconstructions": video * self.gain,
            "latent": latent,
            "posteriors": (posterior, posterior),
        }


@pytest.mark.L0
@pytest.mark.CPU
def test_training_step_backpropagates_the_geometric_terms() -> None:
    """The V1.2 objective has to survive a whole step, not just a unit call.

    This covers the wiring the loss cannot check for itself: that the model
    unprojects both clouds on the semantic grid, and that a point term held in
    float32 still carries gradient back into the network.
    """
    projection = LidarRangeProjectionConfig(semantic_width=4, model_width=4, min_range_m=5.0, max_range_m=100.0)
    model = _stub_model()
    model.network = _ScaledStubNetwork()
    model.semantic_width = projection.semantic_width
    model.min_range.fill_(projection.min_range_m)
    model.max_range.fill_(projection.max_range_m)
    model.loss_fn = LidarVAELoss(kl_weight=0.0, validity_weight=0.0, point_weight=1.0, gradient_weight=1.0)
    rays = torch.from_numpy(pandar128_ray_directions(range_projection=projection))  # [128,4,3]
    model.register_buffer("ray_directions", rays[None, None], persistent=False)  # [1,1,128,4,3]
    executor = LidarTokenizerExecutor(model)
    executor._update_latent_stats_ema = lambda latent: None
    video = torch.zeros(1, 3, 1, 128, 4)  # [1,3,1,128,4]
    video[:, 0] = 30.0
    video[:, 1] = 0.5
    video[:, 2] = 1.0
    batch = {"video": video, "target": video[:, :2].clone(), "valid_mask": video[:, 2:3].clone()}

    output, loss = executor.training_step(batch, iteration=1)

    assert model.loss_fn.needs_points
    assert torch.isfinite(loss) and loss > 0.0
    # A 30 m target reconstructed at half its normalized value lands near 41 m.
    assert output["loss_point"] > 1.0, output["loss_point"]
    loss.backward()
    assert model.network.gain.grad is not None and model.network.gain.grad.abs() > 0.0


class _WarmStartableNetwork(torch.nn.Module):
    """A network whose one parameter a checkpoint can visibly overwrite."""

    def __init__(self, **kwargs: object) -> None:
        del kwargs  # The real TransformerVAE takes the recipe's network config.
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))


@pytest.mark.L0
@pytest.mark.CPU
def test_ema_tracks_the_warm_started_weights_rather_than_the_random_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Enabling EMA has to build a tracker, and build it in the right order.

    The tracker clones the parameters once at construction, so building it
    before the warm start would silently seed the average with the random
    initialization the checkpoint then replaced -- an error that surfaces only
    when someone evaluates the averaged weights thousands of steps later, by
    which point it looks like slow convergence rather than a wiring bug.
    """
    monkeypatch.setattr(model_module, "TransformerVAE", _WarmStartableNetwork)
    checkpoint = tmp_path / "warm_start.pt"
    torch.save({"model": {"network.weight": torch.tensor([3.0, 4.0])}}, checkpoint)

    model = LidarTokenizerPipeline(
        LidarTokenizerModelConfig(
            network={"z_dim": 1},
            loss=LidarVAELoss(),
            init_from_checkpoint=str(checkpoint),
            ema=PowerEMAConfig(enabled=True),
        )
    )

    assert model.ema is not None
    torch.testing.assert_close(model.ema.get_buffer("network-weight"), torch.tensor([3.0, 4.0]))
    # A submodule, so the default checkpointer carries the average without the
    # recipe having to opt into an EMA-aware checkpointer.
    assert "ema.network-weight" in model.state_dict()


@pytest.mark.L0
@pytest.mark.CPU
def test_ema_stops_carrying_the_warm_start_within_a_few_steps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The seed has to wash out fast, because it is a different tokenizer.

    A recipe that warm starts seeds the average with weights trained for
    another range view, so anything the average keeps of them is error. Under
    the fixed decay this recipe shipped with, the seed's weight falls only as
    ``beta ** iteration`` -- 0.999 of it survives ten steps at 0.9999, and 5%
    survives 30k -- which is what put V1.2's average behind its live weights
    for that entire run. The power schedule's retention telescopes to
    ``(iteration + 1) ** -(exp + 1)``, so ten steps leave about 1e-8.
    """
    monkeypatch.setattr(model_module, "TransformerVAE", _WarmStartableNetwork)
    checkpoint = tmp_path / "warm_start.pt"
    torch.save({"model": {"network.weight": torch.tensor([3.0, 4.0])}}, checkpoint)
    model = LidarTokenizerPipeline(
        LidarTokenizerModelConfig(
            network={"z_dim": 1},
            loss=LidarVAELoss(),
            init_from_checkpoint=str(checkpoint),
            ema=PowerEMAConfig(enabled=True),
        )
    )

    # Training moves somewhere the warm start never was, and stays there.
    with torch.no_grad():
        model.network.weight.copy_(torch.tensor([10.0, 10.0]))
    # Iteration is 1-based at ``on_training_step_end``, which is what drives this.
    for iteration in range(1, 11):
        model.ema.update_average(model, iteration)

    torch.testing.assert_close(model.ema.get_buffer("network-weight"), torch.tensor([10.0, 10.0]), atol=1e-5, rtol=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_ema_window_stays_proportionate_to_the_steps_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    """The averaging window has to scale with the schedule, not sit at a constant.

    A fixed 10k-step window is a third of V1.2's 30k schedule and lags whenever
    the weights are still improving; it is also wrong on any other
    ``max_iter``. At rate 0.1 the window is instead ``iteration / 7.9``
    throughout, so the same recipe is correctly averaged at 30k or at 300k.
    """
    monkeypatch.setattr(model_module, "TransformerVAE", _WarmStartableNetwork)
    model = LidarTokenizerPipeline(
        LidarTokenizerModelConfig(network={"z_dim": 1}, loss=LidarVAELoss(), ema=PowerEMAConfig(enabled=True))
    )

    windows = {}
    for iteration in (1_000, 10_000, 30_000):
        model.ema.update_average(model, iteration)
        windows[iteration] = 1.0 / (1.0 - model.ema.beta)

    for iteration, window in windows.items():
        assert window == pytest.approx(iteration / 7.937, rel=0.01)


@pytest.mark.L0
@pytest.mark.CPU
def test_ema_is_absent_unless_the_recipe_asks_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default stays off, and off means ``None`` rather than a stale tracker."""
    monkeypatch.setattr(model_module, "TransformerVAE", _WarmStartableNetwork)

    model = LidarTokenizerPipeline(LidarTokenizerModelConfig(network={"z_dim": 1}, loss=LidarVAELoss()))

    assert model.ema is None
    assert not any(key.startswith("ema.") for key in model.state_dict())


@pytest.mark.L0
@pytest.mark.CPU
def test_legacy_checkpoint_uses_configured_model_range_buffers() -> None:
    model = _stub_model_with_latent_stats()
    legacy_state = model.state_dict()
    del legacy_state["min_range"]
    del legacy_state["max_range"]

    restored = _stub_model_with_latent_stats()
    restored.load_state_dict(legacy_state, strict=True)

    torch.testing.assert_close(restored.min_range, torch.tensor(1.0))
    torch.testing.assert_close(restored.max_range, torch.tensor(100.0))
