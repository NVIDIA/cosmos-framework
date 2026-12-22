# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Training statistics (``TrainingStatsCallback``: mode and embodiment shares, per-embodiment losses) on a run with a CAM UVA
Action child.

``TrainingStatsCallback`` reads a batch's ``domain_id`` as one EMBODIMENT id per sample. A CAM UVA batch's ``domain_id`` is
the per-row STREAM type of each sample's action item (0 camera trajectory, 1 gripper width; ``action_stream_projector.py``),
so the base callback would refuse it (a multi-element tensor per sample) or, read as embodiments, mislabel it. A CAM UVA
batch, the one carrying ``action_stream_view_index`` (each stream's mount view, written by the CAM UVA loader and by no
other), is therefore counted as the one embodiment :data:`ACTION_STREAM_EMBODIMENT`, its losses logged under it; every
other batch is the base callback's, unchanged.
"""

from typing import Any

from typing_extensions import override

from cosmos_framework.callbacks.training_stats import TrainingStatsCallback

# The batch key of each action stream's mount view: present on CAM UVA batches only.
ACTION_STREAM_VIEW_KEY = "action_stream_view_index"
ACTION_STREAM_EMBODIMENT = "cam_uva"


def is_action_stream_batch(data_batch: dict[str, Any]) -> bool:
    """A batch whose action items are typed streams (the CAM UVA loader's)."""
    return ACTION_STREAM_VIEW_KEY in data_batch


class ActionStreamTrainingStatsCallback(TrainingStatsCallback):
    """The base training statistics with every action-stream batch counted as :data:`ACTION_STREAM_EMBODIMENT` (module
    docstring)."""

    @override
    def _accumulate_embodiment_counts(self, data_batch: dict[str, Any]) -> None:
        if not is_action_stream_batch(data_batch):
            super()._accumulate_embodiment_counts(data_batch)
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
        return super()._get_batch_embodiment(data_batch)
