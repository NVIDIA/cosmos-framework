# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Action streams bound to their mount cameras on the multiview mask (``mask.action_pattern`` ``cross_view`` / ``own_view``).

A sample whose action item packs several typed streams (CAM UVA: one camera-major block of ``T`` steps per stream; DROID:
the right wrist's trajectory, then its gripper) is described to the mask by default as ONE action control item whose block
``k`` would be read as camera ``k``. Block ``k`` is a STREAM, not a camera: DROID's gripper would land on an exterior
camera. :func:`bind_stream_items` replaces that item by one action item per stream on the view axis of the stream's mount
camera (``PackedSequence.action_stream_views``), with the stream's own physical timestamps (``frame_timestamps``, the packed
action clock) and the ``"action"`` token role, so the A / B action rules apply to each stream as to its camera's actions.
The visual controls and camera target keep their original order. A pack without stream views is left as described.

This binding supports the A and B action patterns. The latent-clock ``legacy`` pattern is not supported.
"""

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

from cosmos_framework.model.mot.attention.multiview_mask import SensorMaskItem


def bind_stream_items(
    packed_seq: Any,
    sample_items: Sequence[Sequence[SensorMaskItem]],
    stream_views: Sequence[Sequence[int]],
    *,
    action_pattern: str,
) -> list[list[SensorMaskItem]]:
    """Keep visual controls and their target intact, binding each action block to its target camera."""
    if action_pattern == "legacy" and any(stream_views):
        raise ValueError(
            "action streams bound to mount cameras need mask.action_pattern 'cross_view' or 'own_view' (physical action "
            "timestamps); the latent-clock 'legacy' binding is not available in the framework"
        )
    num_samples = len(packed_seq.sample_lens)
    if len(stream_views) != num_samples or len(sample_items) != num_samples:
        raise ValueError(
            f"{len(stream_views)} stream view lists and {len(sample_items)} item lists for {num_samples} samples"
        )
    action = packed_seq.action
    action_owner = list(packed_seq.modality_sample_ids["action"]) if action is not None else []
    if action is not None and (
        packed_seq.num_views_per_action_item is None
        or len(packed_seq.num_views_per_action_item) != len(action.token_shapes)
    ):
        raise ValueError("num_views_per_action_item (the stream count) must have one entry per action item")
    if action_owner != sorted(action_owner):
        raise ValueError("the packer's action items are not in sample order")

    bound: list[list[SensorMaskItem]] = []
    for sample, items in enumerate(sample_items):
        views = [int(view) for view in stream_views[sample]]
        action_items = [index for index, owner in enumerate(action_owner) if owner == sample]
        if not views:
            # Ordinary camera FDM has one action block per view and already has the correct mask.
            bound.append(list(items))
            continue
        if len(action_items) > 1:
            raise ValueError(f"sample {sample} owns {len(action_items)} action items; a typed-stream pack has one")
        if not action_items:
            raise ValueError(f"sample {sample} lists {len(views)} stream views but owns no action item")
        # The packer puts all visual controls before the target, followed by the action item.
        camera_items, control = items[:-1], items[-1]
        if (
            not control.is_control
            or control.token_role != "action"
            or not camera_items
            or camera_items[-1].is_control
            or any(not item.is_control for item in camera_items[:-1])
            or any(item.caption_access != "camera" or item.token_role != "sensor" for item in camera_items)
        ):
            raise ValueError(f"sample {sample}: expected optional visual controls, a camera target and an action item")
        if any(item.frame_offset != 0 or item.camera_ids is not None for item in camera_items):
            raise ValueError(
                f"sample {sample}: a typed-stream camera item starts at frame 0 and carries no radar flags"
            )
        camera = camera_items[-1]
        item = action_items[0]
        streams = int(packed_seq.num_views_per_action_item[item])
        rows = math.prod(int(x) for x in action.token_shapes[item])
        if len(views) != streams or rows % streams:
            raise ValueError(
                f"sample {sample}: {rows} action rows in {streams} stream blocks, {len(views)} stream views"
            )
        if any(not 0 <= view < camera.num_views for view in views):
            raise ValueError(
                f"sample {sample}: stream mount views {views} outside the sample's {camera.num_views} views"
            )
        steps = rows // streams
        conditions = control.condition_mask.reshape(streams, steps)  # [S,T]
        times = action.frame_timestamps[item]  # [T] or None
        if times is None:
            raise ValueError("bound action streams need the packed physical action timestamps")
        bound.append(
            [
                *camera_items,
                *[
                    dataclasses.replace(
                        control,
                        token_shape=(steps, 1, 1),
                        condition_mask=conditions[block],  # [T]
                        num_views=1,
                        view_offset=camera.view_offset + view,
                        token_role="action",
                        frame_timestamps=times,  # [T]
                    )
                    for block, view in enumerate(views)
                ],
            ]
        )
    return bound
