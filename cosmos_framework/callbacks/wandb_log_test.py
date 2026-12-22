# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for the per-stream losses the training W&B callback logs."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.callbacks import wandb_log
from cosmos_framework.callbacks.wandb_log import WandbCallback
from cosmos_framework.runtime.testing import RunIf
from cosmos_framework.trainer.pipelines.mot.modality_reduction import (
    ModalityLossItems,
    reduce_global_modality_means_with_activity,
)

pytestmark = [pytest.mark.usefixtures("frozen_roots_forbidden")]


def _step(
    vision: float | None = None,
    lidar: float | None = None,
    radar: float | None = None,
    *,
    image: bool = False,
    video: bool | None = None,
    action: float | None = None,
    sound: float | None = None,
) -> dict[str, Any]:
    """One step's output: a stream without loss targets reports the model's exact-zero placeholder."""
    video_present = (vision is not None and not image) if video is None else video
    output: dict[str, Any] = {
        "flow_matching_loss_vision": torch.tensor(vision or 0.0, device="cuda"),  # []
        "flow_matching_loss_lidar": torch.tensor(lidar or 0.0, device="cuda"),  # []
        "flow_matching_loss_radar": torch.tensor(radar or 0.0, device="cuda"),  # []
        "_modality_target_presence": {
            "image": image,
            "video": video_present,
            "action": action is not None,
            "sound": sound is not None,
            "lidar": lidar is not None,
            "radar": radar is not None,
        },
    }
    if action is not None:
        output["flow_matching_loss_action"] = torch.tensor(action, device="cuda")  # []
    if sound is not None:
        output["flow_matching_loss_sound"] = torch.tensor(sound, device="cuda")  # []
    return output


def _logged_ga_windows(
    optimizer_steps: list[list[dict[str, Any]]], *, logging_iter: int | None = None
) -> list[dict[str, Any]]:
    callback = WandbCallback()
    callback.config = MagicMock()
    callback.config.trainer.logging_iter = len(optimizer_steps) if logging_iter is None else logging_iter
    with (
        patch("cosmos_framework.callbacks.wandb_log.distributed.is_rank0", return_value=True),
        patch("cosmos_framework.callbacks.wandb_log.wandb.run", MagicMock()),
        patch("cosmos_framework.callbacks.wandb_log.wandb.log") as wandb_log,
    ):
        for iteration, microbatches in enumerate(optimizer_steps, start=1):
            assert microbatches
            for microbatch in microbatches:
                callback.on_training_step_batch_end(
                    MagicMock(), {}, microbatch, torch.tensor(1.0, device="cuda"), iteration=iteration - 1
                )
            callback.on_training_step_end(
                MagicMock(), {}, microbatches[-1], torch.tensor(1.0, device="cuda"), iteration=iteration
            )
    return [call.args[0] for call in wandb_log.call_args_list]


def _logged_windows(steps: list[dict[str, Any]], *, logging_iter: int | None = None) -> list[dict[str, Any]]:
    return _logged_ga_windows([[step] for step in steps], logging_iter=logging_iter)


def _logged(steps: list[dict[str, Any]]) -> dict[str, Any]:
    windows = _logged_windows(steps)
    assert len(windows) == 1
    return windows[0]


@pytest.mark.L0
@pytest.mark.GPU
@RunIf(min_gpus=1)
def test_stream_losses_are_also_averaged_over_only_the_steps_that_trained_them() -> None:
    info = _logged(
        [
            _step(0.1, 0.2, 0.6, action=1.0, sound=2.0),
            _step(0.3, None, None, image=True, video=False),
            _step(0.1, None, 0.4, action=3.0),
            _step(0.3, None, None),
        ]
    )

    # Over every step, a rare stream reads as small as it is rare.
    assert info["train_detail/flow_matching_loss_radar"] == pytest.approx(0.25)
    assert info["train_detail/flow_matching_loss_lidar"] == pytest.approx(0.05)
    assert info["train_detail/flow_matching_loss_radar_when_trained"] == pytest.approx(0.5)
    assert info["train_detail/flow_matching_loss_lidar_when_trained"] == pytest.approx(0.2)
    # Vision covers both image and video loss targets.
    assert info["train_detail/flow_matching_loss_vision_when_trained"] == pytest.approx(0.2)
    assert info["train_detail/flow_matching_loss_action_when_trained"] == pytest.approx(2.0)
    assert info["train_detail/flow_matching_loss_sound_when_trained"] == pytest.approx(2.0)


@pytest.mark.L0
@pytest.mark.GPU
@RunIf(min_gpus=1)
def test_a_stream_no_step_trained_is_left_out() -> None:
    info = _logged([_step(0.1, None, None), _step(0.3, None, None)])

    assert "train_detail/flow_matching_loss_radar_when_trained" not in info
    assert "train_detail/flow_matching_loss_lidar_when_trained" not in info
    assert info["train_detail/flow_matching_loss_radar"] == 0.0


@pytest.mark.L0
@pytest.mark.GPU
@RunIf(min_gpus=1)
def test_trained_stream_accumulators_reset_between_logging_windows() -> None:
    windows = _logged_windows(
        [
            # Window 1: radar trained once (2.0), lidar trained once (6.0).
            _step(0.1, 6.0, 2.0),
            _step(0.3, None, None),
            # Window 2: radar trained once (8.0), lidar absent.
            _step(0.5, None, 8.0),
            _step(0.7, None, None),
        ],
        logging_iter=2,
    )

    assert len(windows) == 2
    assert windows[0]["train_detail/flow_matching_loss_radar_when_trained"] == pytest.approx(2.0)
    assert windows[0]["train_detail/flow_matching_loss_lidar_when_trained"] == pytest.approx(6.0)
    assert windows[1]["train_detail/flow_matching_loss_radar_when_trained"] == pytest.approx(8.0)
    assert "train_detail/flow_matching_loss_lidar_when_trained" not in windows[1]


@pytest.mark.L0
@pytest.mark.GPU
@RunIf(min_gpus=1)
def test_stream_losses_piggyback_on_single_batched_all_reduce() -> None:
    callback = WandbCallback()
    callback.config = MagicMock()
    callback.config.trainer.logging_iter = 2

    with (
        patch("cosmos_framework.callbacks.wandb_log.distributed.is_rank0", return_value=True),
        patch("cosmos_framework.callbacks.wandb_log.wandb.run", MagicMock()),
        patch("cosmos_framework.callbacks.wandb_log.wandb.log") as wandb_log,
        patch("cosmos_framework.callbacks.wandb_log.dist.is_available", return_value=True),
        patch("cosmos_framework.callbacks.wandb_log.dist.is_initialized", return_value=True),
        patch("cosmos_framework.callbacks.wandb_log.dist.get_world_size", return_value=1),
        patch("cosmos_framework.callbacks.wandb_log.dist.all_gather_object") as all_gather_object,
        patch("cosmos_framework.callbacks.wandb_log.dist.all_reduce") as all_reduce,
    ):
        all_gather_object.side_effect = lambda gathered, local: gathered.__setitem__(0, local)
        # Window 1 warms up _union_names_across_ranks (1 vote all_reduce + 1 batched all_reduce).
        for iteration, output in enumerate((_step(0.1, None, 2.0), _step(0.3, None, None)), start=1):
            callback.on_training_step_batch_end(
                MagicMock(), {}, output, torch.tensor(1.0, device="cuda"), iteration=iteration - 1
            )
            callback.on_training_step_end(
                MagicMock(), {}, output, torch.tensor(1.0, device="cuda"), iteration=iteration
            )
        # Window 2 sees no new names: 1 vote all_reduce + 1 batched all_reduce (no extra collectives for streams).
        all_reduce.reset_mock()
        for iteration, output in enumerate((_step(0.2, None, 4.0), _step(0.4, None, None)), start=3):
            callback.on_training_step_batch_end(
                MagicMock(), {}, output, torch.tensor(1.0, device="cuda"), iteration=iteration - 1
            )
            callback.on_training_step_end(
                MagicMock(), {}, output, torch.tensor(1.0, device="cuda"), iteration=iteration
            )

    assert all_reduce.call_count == 2
    assert wandb_log.call_args.args[0]["train_detail/flow_matching_loss_radar_when_trained"] == pytest.approx(4.0)


@pytest.mark.L0
@pytest.mark.GPU
@RunIf(min_gpus=1)
def test_stream_losses_accumulate_across_grad_accum_microbatches() -> None:
    """With grad_accum_iter > 1, earlier microbatches never reach on_training_step_end."""
    windows = _logged_ga_windows(
        [
            # Window 1, step 1: lidar and radar only train in microbatch 0 (dropped before on_training_step_end).
            [_step(0.2, 0.6, 1.0), _step(0.4, None, None)],
            # Window 1, step 2: action only trains in microbatch 0; radar trains in both microbatches.
            [_step(0.6, None, 3.0, action=5.0), _step(0.8, None, 5.0)],
            # Window 2, step 3: radar only trains in microbatch 0; lidar and action absent.
            [_step(1.0, None, 7.0), _step(1.2, None, None)],
            # Window 2, step 4: only vision trains.
            [_step(1.4, None, None), _step(1.6, None, None)],
        ],
        logging_iter=2,
    )

    assert len(windows) == 2
    # Window 1: streams trained only in earlier microbatches are preserved, and multi-microbatch averages include all.
    assert windows[0]["train_detail/flow_matching_loss_vision_when_trained"] == pytest.approx(0.5)
    assert windows[0]["train_detail/flow_matching_loss_lidar_when_trained"] == pytest.approx(0.6)
    assert windows[0]["train_detail/flow_matching_loss_action_when_trained"] == pytest.approx(5.0)
    assert windows[0]["train_detail/flow_matching_loss_radar_when_trained"] == pytest.approx(3.0)
    assert "train_detail/flow_matching_loss_sound_when_trained" not in windows[0]
    # Window 2: accumulators reset between windows and still capture earlier microbatches.
    assert windows[1]["train_detail/flow_matching_loss_vision_when_trained"] == pytest.approx(1.3)
    assert windows[1]["train_detail/flow_matching_loss_radar_when_trained"] == pytest.approx(7.0)
    assert "train_detail/flow_matching_loss_lidar_when_trained" not in windows[1]
    assert "train_detail/flow_matching_loss_action_when_trained" not in windows[1]


def _log_radar_on_two_ranks(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        # Rank 0 trains radar on one of nine steps at loss 2, rank 1 on all nine at loss 4.
        steps = [_step(0.1, None, 2.0)] + [_step(0.1, None, None)] * 8 if rank == 0 else [_step(0.1, None, 4.0)] * 9
        info = _logged(steps)
        # The mean over the ten steps that trained radar, not the mean 3.0 of the two ranks' means.
        assert info["train_detail/flow_matching_loss_radar_when_trained"] == pytest.approx(3.8)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.GPU
@RunIf(min_gpus=1)
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Two-rank logging regression requires Gloo")
def test_stream_losses_weigh_each_rank_by_the_steps_that_trained_them(tmp_path: Path) -> None:
    mp.spawn(_log_radar_on_two_ranks, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


def _log_two_microbatches(rank: int, init_method: str, token_mean: bool) -> None:
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        # The production callback starts on CUDA. All reductions in this test use CPU Gloo.
        cpu_zeros = torch.zeros
        with patch.object(torch, "zeros", side_effect=lambda size, *, device: cpu_zeros(size, device="cpu")):
            callback = WandbCallback(use_outer_row=True)
        callback.config = MagicMock()
        callback.config.trainer.logging_iter = 1
        model = MagicMock()
        local_batch = {"dataset_name": ["ordinary_video", "video_editing"]}
        # Distinct rows on the first microstep, one shared row with unequal token counts on the second.
        draws = [("image", 1.0, 1), ("shared", 3.0, 1)] if rank == 0 else [("video", 9.0, 1), ("shared", 7.0, 3)]
        modality = "image" if rank == 0 else "video"
        for row, value, tokens in draws:
            output = {}
            loss, _, _, _ = reduce_global_modality_means_with_activity(
                {
                    modality: ModalityLossItems(
                        torch.tensor([value]),
                        torch.tensor([0]),
                        torch.tensor([True]),
                        token_counts=torch.tensor([tokens]),
                    )
                },
                {"image": 1.0, "video": 1.0},
                gradient_average_size=2,
                token_mean=token_mean,
                row_metrics=output,
            )
            if not token_mean and row == "shared":
                # Camera contributes on both ranks, gripper only on rank 1. Pool their counts separately.
                # Rank 0 has no gripper column. The logger must still agree on one collective shape.
                streams = [[4.0], [2.0]] if rank == 0 else [[8.0, 5.0], [1.0, 1.0]]
                output["_row_objective_stats"] = torch.cat(
                    (output["_row_objective_stats"], torch.tensor(streams)), dim=1
                )
            output["_outer_dataloader_row"] = row
            output["_modality_target_presence"] = {"radar": rank == 1}
            output["flow_matching_loss_radar"] = torch.tensor(value)
            callback.on_training_step_batch_end(model, local_batch, output, loss, iteration=1)

        with (
            patch.object(wandb_log, "wandb") as wandb,
            patch.object(wandb_log.distributed, "is_rank0", return_value=rank == 0),
        ):
            callback.on_training_step_end(model, local_batch, output, loss, iteration=1)
            if rank == 0:
                metrics = wandb.log.call_args.args[0]
                assert {key: val for key, val in metrics.items() if "_per_data/" in key} == {
                    "train_per_data/image": 1.0,
                    "train_per_data/video": 9.0,
                    "train_per_data/shared": 6.0 if token_mean else 10.0 + 12.0 / 3 + 5.0,
                }
                assert metrics["train/loss"] == loss.item()
                assert metrics["train_detail/flow_matching_loss_radar_when_trained"] == 8.0
            assert not callback._row_totals
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("token_mean", [True, False])
def test_mixed_pack_loss_is_recorded_once_under_the_trained_row(tmp_path: Path, token_mean: bool) -> None:
    mp.spawn(_log_two_microbatches, args=((tmp_path / "gloo").as_uri(), token_mean), nprocs=2, join=True)
