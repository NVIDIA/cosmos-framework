# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The mount view of each action stream, from the batch to the packed sequence.

A sample whose action item packs several streams in camera-major blocks (CAM UVA: one block per stream, e.g. DROID's
right-wrist trajectory then its gripper) names, per stream, the view of its vision item the stream is mounted on
(``action_stream_view_index``). Block ``k`` is a STREAM, not camera ``k``: two streams may share a mount and a static camera
carries none. The multiview mask binds each stream's tokens to its mount (``model/mot/attention/action_stream_binding.py``);
the views ride ``GenerationDataClean.action_stream_views`` and ``PackedSequence.action_stream_views`` to the network.
"""

from typing import Any

import torch

ACTION_STREAM_VIEW_KEY = "action_stream_view_index"


def stream_views_from_batch(data_batch: dict[str, Any], batch_size: int) -> list[tuple[int, ...]] | None:
    """Per sample, the mount view of each action stream (``()`` for a sample without streams), or ``None`` for a batch
    without the key (another loader's pack)."""
    value = data_batch.get(ACTION_STREAM_VIEW_KEY)
    if value is None:
        return None
    entries = list(value.unbind(0)) if isinstance(value, torch.Tensor) else list(value)
    if len(entries) != batch_size:
        raise ValueError(f"{ACTION_STREAM_VIEW_KEY}: {len(entries)} entries for {batch_size} samples")
    return [stream_mounts(entry) for entry in entries]


def stream_mounts(entry: Any) -> tuple[int, ...]:
    """Read optional per-stream integer camera indices in block order."""
    if entry is None:
        return ()
    mounts = torch.as_tensor(entry).reshape(-1)
    if mounts.numel() and mounts.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer action stream camera indices")
    return tuple(mounts.tolist())
