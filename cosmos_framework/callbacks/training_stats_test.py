# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------


from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.callbacks.training_stats import TrainingStatsCallback
from cosmos_framework.datasets.generator.action.utils.domain_utils import EMBODIMENT_TO_DOMAIN_ID
from cosmos_framework.trainer.pipelines.mot.losses import (
    ACTION_SLOT_SAMPLE_COUNT_KEY,
    ACTION_SLOT_SAMPLE_LOSS_KEY,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _slot_output(losses: list[float], dataset_names: list[str | None] | None = None) -> dict[str, object]:
    sample_loss = torch.zeros(len(losses), 7)
    sample_count = torch.zeros_like(sample_loss)
    sample_loss[:, 1] = torch.tensor(losses)
    sample_count[:, 1] = 1
    output: dict[str, object] = {
        ACTION_SLOT_SAMPLE_LOSS_KEY: sample_loss,
        ACTION_SLOT_SAMPLE_COUNT_KEY: sample_count,
    }
    if dataset_names is not None:
        output["_action_family"] = dataset_names
    return output


def test_action_slot_stats_ignore_missing_batches_before_valid_batch() -> None:
    callback = TrainingStatsCallback(log_freq=100)

    callback._accumulate_action_slot_stats(
        {
            ACTION_SLOT_SAMPLE_LOSS_KEY: torch.zeros(1, 7),
            ACTION_SLOT_SAMPLE_COUNT_KEY: torch.zeros(1, 7),
            "_action_family": ["fractal_20260716"],
        },
    )
    callback._accumulate_action_slot_stats(
        {
            ACTION_SLOT_SAMPLE_LOSS_KEY: torch.tensor(
                [
                    [0.0, 9.0, 0.0, 4.0, 0.0, 0.0, 0.0],
                    [0.0, 9.0, 0.0, 4.0, 0.0, 0.0, 0.0],
                ]
            ),
            ACTION_SLOT_SAMPLE_COUNT_KEY: torch.tensor(
                [
                    [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                ]
            ),
            "_action_family": ["fractal_20260716", "fractal_20260716"],
        },
    )

    result = callback._compute_action_slot_loss_stats("train")

    assert result == {
        "train_stats_loss_action_slot/right_openness": 4.0,
        "train_stats_loss_action_slot/right_wrist_pose": 9.0,
        "train_stats_action_slot_count/fractal_20260716/right_openness": 2.0,
        "train_stats_action_slot_count/fractal_20260716/right_wrist_pose": 2.0,
        "train_stats_action_slot_loss/fractal_20260716/right_openness": 4.0,
        "train_stats_action_slot_loss/fractal_20260716/right_wrist_pose": 9.0,
    }


def test_action_slot_stats_separate_datasets_that_share_a_domain_id() -> None:
    callback = TrainingStatsCallback(log_freq=100)
    shared_domain = EMBODIMENT_TO_DOMAIN_ID["embodiment_c_gripper"]
    assert shared_domain == EMBODIMENT_TO_DOMAIN_ID["geniesim3_g2a"]

    callback._accumulate_action_slot_stats(
        _slot_output([9.0, 25.0], ["embodiment_c_v2", "geniesim3_g2a_v1"]),
    )

    result = callback._compute_action_slot_loss_stats("train")

    assert result == pytest.approx(
        {
            "train_stats_loss_action_slot/right_wrist_pose": 17.0,
            "train_stats_action_slot_count/embodiment_c_v2/right_wrist_pose": 1.0,
            "train_stats_action_slot_count/geniesim3_g2a_v1/right_wrist_pose": 1.0,
            "train_stats_action_slot_loss/embodiment_c_v2/right_wrist_pose": 9.0,
            "train_stats_action_slot_loss/geniesim3_g2a_v1/right_wrist_pose": 25.0,
        }
    )


def test_action_slot_stats_use_processed_action_row_families() -> None:
    callback = TrainingStatsCallback(log_freq=100)

    callback._accumulate_action_slot_stats(
        _slot_output([9.0, 25.0], ["dataset_a", "dataset_b"]),
    )

    result = callback._compute_action_slot_loss_stats("train")

    assert result == {
        "train_stats_loss_action_slot/right_wrist_pose": 17.0,
        "train_stats_action_slot_count/dataset_a/right_wrist_pose": 1.0,
        "train_stats_action_slot_count/dataset_b/right_wrist_pose": 1.0,
        "train_stats_action_slot_loss/dataset_a/right_wrist_pose": 9.0,
        "train_stats_action_slot_loss/dataset_b/right_wrist_pose": 25.0,
    }


@pytest.mark.parametrize(
    ("output_batch", "expected"),
    [
        ({}, {}),
        (_slot_output([9.0]), {"train_stats_loss_action_slot/right_wrist_pose": 9.0}),
        (_slot_output([9.0], []), {"train_stats_loss_action_slot/right_wrist_pose": 9.0}),
        (_slot_output([9.0], [None]), {"train_stats_loss_action_slot/right_wrist_pose": 9.0}),
    ],
)
def test_action_slot_stats_ignore_missing_or_misaligned_dataset_identity(
    output_batch: dict[str, object], expected: dict[str, float]
) -> None:
    callback = TrainingStatsCallback(log_freq=100)

    callback._accumulate_action_slot_stats(output_batch)

    result = callback._compute_action_slot_loss_stats("train")
    assert result == expected


def test_action_slot_stats_accumulate_every_gradient_microbatch() -> None:
    callback = TrainingStatsCallback(log_freq=100)

    callback.on_training_step_batch_end(
        None, {}, _slot_output([4.0], ["fractal_20260716"]), torch.tensor(0.0), iteration=0
    )
    callback.on_training_step_batch_end(
        None, {}, _slot_output([16.0], ["fractal_20260716"]), torch.tensor(0.0), iteration=0
    )
    callback.on_training_step_end(None, {}, {}, torch.tensor(0.0), iteration=1)

    result = callback._compute_action_slot_loss_stats("train")

    assert result == {
        "train_stats_loss_action_slot/right_wrist_pose": 10.0,
        "train_stats_action_slot_count/fractal_20260716/right_wrist_pose": 2.0,
        "train_stats_action_slot_loss/fractal_20260716/right_wrist_pose": 10.0,
    }


def test_global_action_slot_loss_matches_rank_microbatch_averaging() -> None:
    callback = TrainingStatsCallback(log_freq=100)
    callback._accumulate_action_slot_stats(_slot_output([1.0], ["fractal"]))
    callback._accumulate_action_slot_stats(_slot_output([9.0, 9.0, 9.0], ["gear", "gear", "gear"]))

    result = callback._compute_action_slot_loss_stats("train")

    assert result["train_stats_loss_action_slot/right_wrist_pose"] == 5.0
    assert result["train_stats_action_slot_loss/fractal/right_wrist_pose"] == 1.0
    assert result["train_stats_action_slot_loss/gear/right_wrist_pose"] == 9.0


def test_action_slot_stats_count_only_cp_rank_zero() -> None:
    callback = TrainingStatsCallback(log_freq=100)
    output = _slot_output([9.0], ["owner_dataset"])

    non_owner = SimpleNamespace(parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=1))
    callback.on_training_step_batch_end(non_owner, {}, output, torch.tensor(0.0), iteration=0)
    assert callback._compute_action_slot_loss_stats("train") == {}

    owner = SimpleNamespace(parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=0))
    callback.on_training_step_batch_end(owner, {}, output, torch.tensor(0.0), iteration=0)
    assert callback._compute_action_slot_loss_stats("train") == {
        "train_stats_loss_action_slot/right_wrist_pose": 9.0,
        "train_stats_action_slot_count/owner_dataset/right_wrist_pose": 1.0,
        "train_stats_action_slot_loss/owner_dataset/right_wrist_pose": 9.0,
    }


def test_private_slot_payload_is_not_a_generic_sub_loss() -> None:
    callback = TrainingStatsCallback(log_freq=100)
    callback._accumulate_per_embodiment_loss(
        {"domain_id": torch.tensor(EMBODIMENT_TO_DOMAIN_ID["embodiment_c_gripper"])},
        {
            ACTION_SLOT_SAMPLE_LOSS_KEY: torch.ones(1, 7),
            "flow_matching_loss_action": torch.tensor(2.0),
        },
        torch.tensor(2.0),
    )

    sub_losses = next(iter(callback._per_embodiment_sub_loss.values()))
    assert set(sub_losses) == {"flow_matching_loss_action"}
