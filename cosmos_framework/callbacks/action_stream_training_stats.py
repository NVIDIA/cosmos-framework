# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Training statistics (``TrainingStatsCallback``: mode and embodiment shares, per-embodiment losses) on a run with a CAM UVA
Action child.

``TrainingStatsCallback`` reads a batch's ``domain_id`` as one EMBODIMENT id per sample. A CAM UVA batch's ``domain_id`` is
the per-row STREAM type of each sample's action item (0 camera trajectory, 1 gripper width; ``action_stream_projector.py``),
so the base callback would refuse it (a multi-element tensor per sample) or, read as embodiments, mislabel it. CAM UVA
action plans start at frame zero; these batches are counted as :data:`ACTION_STREAM_EMBODIMENT`, with their losses logged
under it. Multiview FDM plans start at frame one and retain their camera-pose embodiment, including when they carry explicit
gripper stream bindings.
"""

from __future__ import annotations

from typing import Any

from typing_extensions import override

from cosmos_framework.callbacks.training_stats import TrainingStatsCallback
from cosmos_framework.data.generator.conditioning.action_stream_views import (
    ACTION_STREAM_VIEW_KEY as ACTION_STREAM_VIEW_KEY,
)

# CAM UVA action plans start at frame zero; multiview FDM plans start at frame one and share ACTION_STREAM_VIEW_KEY.
ACTION_START_FRAME_OFFSET = 0
ACTION_STREAM_EMBODIMENT = "cam_uva"


def is_action_stream_batch(data_batch: dict[str, Any]) -> bool:
    """Identify CAM UVA's frame-zero action plans; multiview FDM shares the stream-view key."""
    return ACTION_STREAM_VIEW_KEY in data_batch and {
        plan.action_start_frame_offset for plan in data_batch["sequence_plan"] if plan.has_action
    } == {ACTION_START_FRAME_OFFSET}


def _multiview_embodiment_batch(data_batch: dict[str, Any]) -> dict[str, Any]:
    """Keep one embodiment per sample while leaving the model's per-token routing IDs intact."""
    if ACTION_STREAM_VIEW_KEY not in data_batch:
        return data_batch
    # Multiview FDM places pose rows first, followed by optional gripper rows. Its
    # first routing ID is the original camera-pose embodiment; None marks an unposed sample.
    return {
        **data_batch,
        "domain_id": [
            domain_id.reshape(-1)[0] if domain_id is not None else None for domain_id in data_batch["domain_id"]
        ],
    }


class ActionStreamTrainingStatsCallback(TrainingStatsCallback):
    """The base training statistics with every action-stream batch counted as :data:`ACTION_STREAM_EMBODIMENT` (module
    docstring)."""

    @override
    def _accumulate_embodiment_counts(self, data_batch: dict[str, Any]) -> None:
        if not is_action_stream_batch(data_batch):
            super()._accumulate_embodiment_counts(_multiview_embodiment_batch(data_batch))
            return
        samples = len(data_batch[ACTION_STREAM_VIEW_KEY])
        self._embodiment_total_count += samples
        self._embodiment_counts[ACTION_STREAM_EMBODIMENT] = (
            self._embodiment_counts.get(ACTION_STREAM_EMBODIMENT, 0) + samples
        )

    @override
    def _get_batch_embodiment(self, data_batch: dict[str, Any]) -> str | None:
        if is_action_stream_batch(data_batch):
            return ACTION_STREAM_EMBODIMENT
        return super()._get_batch_embodiment(_multiview_embodiment_batch(data_batch))
