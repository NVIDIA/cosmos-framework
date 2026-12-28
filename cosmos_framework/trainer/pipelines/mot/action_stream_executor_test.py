# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The executor's per-stream action loss and terminal-noise mass, through ``MoTPipelineExecutor``'s own methods bound onto
minimal hosts (as ``train_noise_level_original_test.py`` binds them)."""

import types
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.trainer.pipelines.mot.action_stream_loss import (
    action_stream_loss_items,
)
from cosmos_framework.trainer.pipelines.mot.config import (
    ActionStreamLossConfig,
    MoTPipelineConfig,
    make_executor_config,
)
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _RF:
    """``sample_train_time`` and the scheduler's step count: what the noise-level draws read."""

    def __init__(self) -> None:
        self.noise_scheduler = types.SimpleNamespace(config=types.SimpleNamespace(num_train_timesteps=1000))

    def sample_train_time(self, batch_size: int, iteration: int | None = None, shifts: torch.Tensor | None = None):
        return torch.rand(batch_size) * 0.5  # [B]: never at the terminal step on its own

    def train_time_weight(self, t: torch.Tensor, tensor_kwargs: dict[str, object]) -> torch.Tensor:
        return torch.ones_like(t)


def _noise_host(**rf: object) -> types.SimpleNamespace:
    host = types.SimpleNamespace(
        config=types.SimpleNamespace(
            causal_training_strategy="none",
            resolution="480",
            rectified_flow_training_config=types.SimpleNamespace(
                use_discrete_rf=False, shift=1, shift_image=None, shift_action=None, **rf
            ),
        ),
        rectified_flow_video=_RF(),
        rectified_flow_image=_RF(),
        rectified_flow_action=_RF(),
        tensor_kwargs_fp32={"dtype": torch.float32, "device": torch.device("cpu")},
    )
    host.pipeline = host
    host._get_train_noise_level_vision = MoTPipelineExecutor._get_train_noise_level_vision.__get__(host)
    host._get_train_noise_level_action = MoTPipelineExecutor._get_train_noise_level_action.__get__(host)
    return host


def test_without_terminal_noise_the_draws_are_unchanged() -> None:
    for probabilities in ({}, {"video_terminal_noise_prob": 0.0, "action_terminal_noise_prob": 0.0}):
        host = _noise_host(**probabilities)
        torch.manual_seed(0)
        vision = host._get_train_noise_level_vision(4, False, [2, 2, 2, 2])
        action = host._get_train_noise_level_action(4)
        torch.manual_seed(0)
        assert torch.equal(vision[1], (torch.rand(4) * 0.5).unsqueeze(1))
        assert torch.equal(action[1], (torch.rand(4) * 0.5).unsqueeze(1))


def test_terminal_noise_reaches_the_vision_and_action_draws() -> None:
    host = _noise_host(video_terminal_noise_prob=1.0, action_terminal_noise_prob=1.0)
    timesteps, sigmas = host._get_train_noise_level_vision(3, False, [2, 2, 2])
    assert torch.equal(sigmas, torch.ones(3, 1)) and torch.equal(timesteps, torch.full((3, 1), 1000.0))
    # A mixed image / video batch: each homogeneous subset places its own mass, once per sample.
    _, sigmas = host._get_train_noise_level_vision(3, False, [1, 2, 2], sample_is_image=[True, False, False])
    assert torch.equal(sigmas, torch.ones(3, 1))
    timesteps, sigmas = host._get_train_noise_level_action(5)
    assert torch.equal(sigmas, torch.ones(5, 1)) and torch.equal(timesteps, torch.full((5, 1), 1000.0))


T = 4  # steps per stream block


def _loss_host(action_stream_loss: ActionStreamLossConfig | None) -> types.SimpleNamespace:
    rf = _RF()
    host = types.SimpleNamespace(
        config=types.SimpleNamespace(
            vision_gen=True,
            action_gen=True,
            sound_gen=False,
            lidar_state_ch=None,
            radar_state_ch=None,
            causal_training_strategy="none",
            action_stream_loss=action_stream_loss,
            rectified_flow_training_config=types.SimpleNamespace(
                loss_scale=1.0,
                image_loss_scale=None,
                sound_loss_scale=None,
                lidar_loss_scale=None,
                radar_loss_scale=None,
                action_loss_weight=0.0,
                action_initial_state_loss_weight=1.0,
                normalize_loss_by_active=False,
                exclude_fully_conditioned_items=None,
                loss_reduction_mode="global_sample_mean",
                train_time_weight="uniform",
            ),
        ),
        rectified_flow_image=rf,
        rectified_flow_video=rf,
        rectified_flow_action=rf,
        rectified_flow_sound=rf,
        tensor_kwargs_fp32={"dtype": torch.float32, "device": torch.device("cpu")},
        _loss_averaging_group=mock.MagicMock(return_value=(None, 1)),
        _record_optimizer_window_modality_activity=mock.MagicMock(),
    )
    host.pipeline = host
    host.parallel_dims = None
    host._compute_losses = MoTPipelineExecutor._compute_losses.__get__(host)
    host._get_load_balancing_loss_meshes = MoTPipelineExecutor._get_load_balancing_loss_meshes.__get__(host)
    return host


def _stream_batch() -> tuple[dict, types.SimpleNamespace, types.SimpleNamespace]:
    torch.manual_seed(0)
    streams = [[0, 1], [0, 0, 1]]  # per sample: its streams' types, one block of T rows each
    preds = [torch.randn(len(types_) * T, 9) for types_ in streams]  # [S*T,9]
    targets = [torch.randn_like(pred) for pred in preds]
    masks = [torch.tensor([1.0] + [0.0] * (T - 1)).repeat(len(types_)).reshape(-1, 1) for types_ in streams]
    ids = [torch.tensor(types_).repeat_interleave(T) for types_ in streams]  # [S*T]
    out_net = {"preds_vision": [torch.randn(3, 2, 4, 4) for _ in streams], "preds_action": preds}
    noised = types.SimpleNamespace(
        vt_target_vision=[torch.randn(3, 2, 4, 4) for _ in streams], vt_target_action=targets
    )
    packed = types.SimpleNamespace(
        vision=types.SimpleNamespace(
            condition_mask=[torch.zeros(2, 1, 1) for _ in streams],
            tokens=[torch.zeros(3, 2, 4, 4) for _ in streams],
            mse_loss_indexes=torch.arange(4),
        ),
        action=types.SimpleNamespace(
            condition_mask=masks,
            domain_id=ids,
            raw_action_dim=None,
            action_valid_mask=None,
            tokens=[torch.zeros_like(pred) for pred in preds],
            mse_loss_indexes=torch.arange(sum(pred.shape[0] for pred in preds)),
        ),
        sound=None,
        lidar=None,
        radar=None,
        num_views_per_action_item=[len(types_) for types_ in streams],
        modality_sample_ids={"vision": [0, 1], "action": [0, 1]},
    )
    return out_net, noised, packed


def test_the_stream_terms_replace_the_uniform_action_term() -> None:
    out_net, noised, packed = _stream_batch()
    timesteps = torch.full((2, 1), 500.0)  # [B,1]
    base_total, base_losses = _loss_host(None)._compute_losses(out_net, packed, noised, timesteps, False)
    weights = ActionStreamLossConfig(camera_trajectory_loss_weight=10.0, gripper_width_loss_weight=1.0)
    total, losses = _loss_host(weights)._compute_losses(out_net, packed, noised, timesteps, False)

    expected = {}
    for name, stream_type, channels in (("camera_trajectory", 0, 9), ("gripper_width", 1, 1)):
        items = action_stream_loss_items(
            out_net["preds_action"],
            noised.vt_target_action,
            packed.action.condition_mask,
            packed.action.domain_id,
            packed.num_views_per_action_item,
            [0, 1],
            stream_type,
            channels,
        )
        sample_sum, sample_count = items.sample_sum_and_count()
        expected[name] = sample_sum / sample_count
    assert "flow_matching_loss_action" in base_losses and "global_sample_loss_action" in base_losses
    assert not {"flow_matching_loss_action", "global_sample_loss_action"} & set(losses)
    assert torch.allclose(losses["global_sample_loss_camera_trajectory"], expected["camera_trajectory"])
    assert torch.allclose(losses["global_sample_loss_gripper_width"], expected["gripper_width"])
    assert torch.allclose(total, base_total + 10.0 * expected["camera_trajectory"] + expected["gripper_width"])


def test_sample_row_objective_includes_separately_normalized_action_streams() -> None:
    out_net, noised, packed = _stream_batch()
    # Both samples train cameras, but only the second sample trains the gripper.
    packed.action.condition_mask[0][T:] = 1
    host = _loss_host(ActionStreamLossConfig(camera_trajectory_loss_weight=10.0, gripper_width_loss_weight=0.5))
    total, metrics = host._compute_losses(
        out_net, packed, noised, torch.full((2, 1), 500.0), False, collect_row_stats=True
    )
    sums, counts = metrics["_row_objective_stats"]
    torch.testing.assert_close(counts[-2:], torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(sums[-2], 20.0 * metrics["global_sample_loss_camera_trajectory"])
    torch.testing.assert_close(sums[-1], 0.5 * metrics["global_sample_loss_gripper_width"])
    torch.testing.assert_close((sums / counts.clamp_min(1)).sum(), total)


def test_the_stream_terms_refuse_a_live_uniform_action_term() -> None:
    out_net, noised, packed = _stream_batch()
    host = _loss_host(ActionStreamLossConfig())
    host.config.rectified_flow_training_config.action_loss_weight = 10.0
    with pytest.raises(ValueError, match="action_loss_weight"):
        MoTPipelineExecutor(host.pipeline, host.config)
    with pytest.raises(ValueError, match="action_loss_weight"):
        host._compute_losses(out_net, packed, noised, torch.full((2, 1), 500.0), False)


def test_the_executor_config_follows_the_models_stream_loss_and_terminal_noise() -> None:
    """``executor.config.*`` links every field to ``model.config.*``: the optional stream loss and the noise knobs too."""
    model = OmegaConf.structured(MoTPipelineConfig(), flags={"allow_objects": True})
    root = OmegaConf.create(
        {"model": {"config": model}, "executor": make_executor_config()}, flags={"allow_objects": True}
    )
    assert root.executor.action_stream_loss is None
    root.model.config.action_stream_loss = ActionStreamLossConfig(camera_trajectory_loss_weight=10.0)
    root.model.config.rectified_flow_training_config.action_terminal_noise_prob = 0.02
    assert root.executor.action_stream_loss.camera_trajectory_loss_weight == 10.0
    assert root.executor.action_stream_loss.gripper_width_loss_weight == 0.1
    assert root.executor.rectified_flow_training_config.action_terminal_noise_prob == 0.02
    assert root.executor.rectified_flow_training_config.video_terminal_noise_prob == 0.0


@pytest.mark.parametrize("trajectory,gripper", [(10.0, 1.0), (0.0, 1.0), (10.0, 0.0), (0.0, 0.0)])
def test_global_token_mean_shares_the_video_denominator_and_ignores_padding(trajectory: float, gripper: float) -> None:
    host = _loss_host(
        ActionStreamLossConfig(camera_trajectory_loss_weight=trajectory, gripper_width_loss_weight=gripper)
    )
    host.config.rectified_flow_training_config.loss_reduction_mode = "global_token_mean"
    out_net, noised, packed = _stream_batch()
    packed.action.token_shapes = [(len(x),) for x in packed.action.tokens]
    packed.vision.token_shapes = [(2, 2, 2)] * 2
    for pred in out_net["preds_action"]:
        pred.requires_grad_()
    total, metrics = host._compute_losses(out_net, packed, noised, torch.full((2, 1), 500.0), False)
    # Compute the objective directly from the supervised rows. The two video samples have eight tokens each.
    vision = sum(
        (x - y).square().mean() * 8 for x, y in zip(out_net["preds_vision"], noised.vt_target_vision, strict=True)
    )
    rows = torch.cat(out_net["preds_action"]) - torch.cat(noised.vt_target_action)
    noisy = ~torch.cat(packed.action.condition_mask).flatten().bool()
    ids = torch.cat(packed.action.domain_id)
    camera = rows[noisy & (ids == 0), :9].square().mean(dim=1)
    width = rows[noisy & (ids == 1), 0].square()
    active = (trajectory != 0) * len(camera) + (gripper != 0) * len(width)
    action = trajectory * camera.sum() + gripper * width.sum()
    expected = (vision + action) / (16 + active)
    torch.testing.assert_close(total, expected)
    actual_grad = torch.autograd.grad(total, out_net["preds_action"])
    expected_grad = torch.autograd.grad(expected, out_net["preds_action"])
    torch.testing.assert_close(actual_grad, expected_grad)
    torch.testing.assert_close(metrics["global_token_loss_camera_trajectory"], camera.mean())
    torch.testing.assert_close(metrics["global_token_loss_gripper_width"], width.mean())
    torch.testing.assert_close(metrics["global_token_scaled_loss_action"], action / max(1, active))
    assert (
        not {"flow_matching_loss_action", "global_token_loss_action", "global_sample_loss_camera_trajectory"}
        & metrics.keys()
    )


@pytest.mark.parametrize("mode", ["global_sample_mean", "global_token_mean"])
def test_conditioned_scalar_camera_does_not_change_the_supervised_objective(mode: str) -> None:
    host = _loss_host(ActionStreamLossConfig())
    host.config.rectified_flow_training_config.loss_reduction_mode = mode
    out_net, noised, packed = _stream_batch()
    packed.action.token_shapes = [(len(x),) for x in packed.action.tokens]
    packed.vision.token_shapes = [(2, 2, 2)] * 2
    packed.action.condition_mask[1].fill_(1)
    timesteps = torch.full((2, 1), 500.0)
    reference, _ = host._compute_losses(out_net, packed, noised, timesteps, False)
    packed.action.domain_id[1] = torch.tensor(2)
    out_net["preds_action"][1].requires_grad_()
    result, _ = host._compute_losses(out_net, packed, noised, timesteps, False)
    torch.testing.assert_close(result, reference)
    result.backward()
    assert torch.equal(out_net["preds_action"][1].grad, torch.zeros_like(out_net["preds_action"][1]))


def test_global_token_mean_keeps_the_action_probe_without_local_supervision() -> None:
    host = _loss_host(ActionStreamLossConfig())
    host.config.rectified_flow_training_config.loss_reduction_mode = "global_token_mean"
    out_net, noised, packed = _stream_batch()
    packed.vision.token_shapes = [(2, 2, 2)] * 2
    packed.action = None
    packed.modality_sample_ids["action"] = []
    noised.vt_target_action = None
    probe = torch.ones(1, 9, requires_grad=True)
    out_net["preds_action"] = [probe]
    result, metrics = host._compute_losses(out_net, packed, noised, torch.full((2, 1), 500.0), False)
    result.backward()
    assert torch.equal(probe.grad, torch.zeros_like(probe))
    assert metrics["global_token_scaled_loss_action"] == 0
    assert metrics["global_token_loss_camera_trajectory"] == 0
    assert metrics["global_token_loss_gripper_width"] == 0
