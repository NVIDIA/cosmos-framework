# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Joint CaPE/trajectory conditioning for RGB generation with two or more selected cameras."""

from __future__ import annotations

import copy
import random
from dataclasses import replace
from typing import Any

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.exposure import with_exposure_selection
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    CAMERA_ACTION_SLOTS_KEY,
    SOURCE_STREAM_ID_KEY,
)
from cosmos_framework.datasets.generator.multiview.caption_format import format_camera_pose_caption


def _unavailable_caption(caption: str) -> str:
    for available in (True, False):
        # The geometry augmentor has already formatted the rig and prefixed its status.
        prefix = format_camera_pose_caption("", available=available)
        if caption.startswith(prefix):
            return format_camera_pose_caption(caption[len(prefix) :], available=False)
    raise ValueError("Joint camera conditioning expects the per-view geometry caption before text tokenization")


class JointCameraConditioning:
    """Wrap the existing camera action builder inside the sample's seeded augmentation context."""

    def __init__(
        self,
        action_builder: Any,
        fdm_probability: float,
        *,
        format_pose_captions: bool,
        i2v_cape_probability: float = 0.0,
    ) -> None:
        if not 0 <= fdm_probability <= 1:
            raise ValueError("fdm_probability must be between zero and one")
        if not 0 <= i2v_cape_probability <= 1:
            raise ValueError("i2v_cape_probability must be between zero and one")
        self.i2v_cape_probability = i2v_cape_probability
        self.format_pose_captions = format_pose_captions
        self.action_builder = action_builder
        self.multiview_action_builder = copy.copy(action_builder)
        # A missing trajectory may fall back on an otherwise valid multiview RGB clip.
        # The original builder still rejects malformed video or invalid frame/view metadata.
        self.multiview_action_builder.require_camera_pose = False
        self.fdm_probability = fdm_probability

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        keys = sample["camera_keys_selection"]
        if len(keys) == 1:
            result = self.action_builder(sample)
            if result is None:
                return None
            return with_exposure_selection(
                result, "single_view_fdm" if result.get("action") is not None else "single_view_i2v"
            )
        if len(keys) < 2:
            raise ValueError("Expected at least one selected RGB camera")

        # Preserve the input RGB plan and metadata. The action builder replaces the plan,
        # adds multiple action fields and pops private mapping keys, but leaves the input tensors intact.
        result = self.multiview_action_builder(sample.copy())
        if result is None:
            return None
        has_action = result.get("action") is not None
        geometry = sample.get("camera_geometry") or {}
        has_geometry = sample.get("camera_pose_available", geometry.get("camera_pose_available", False))
        eligible = bool(has_geometry and has_action)
        if eligible:
            # Split the I2V portion of the existing draw without changing FDM selection.
            draw = random.random()
            if draw < self.fdm_probability:
                return with_exposure_selection(result, "multiview_fdm")
            keep_cape = draw < self.fdm_probability + (1 - self.fdm_probability) * self.i2v_cape_probability
        elif has_geometry and 0 < self.i2v_cape_probability < 1:
            keep_cape = random.random() < self.i2v_cape_probability
        else:
            # Deterministic I2V fallback must leave the next draw for caption dropout.
            keep_cape = has_geometry and self.i2v_cape_probability == 1

        i2v = sample.copy()
        i2v["enable_per_camera_vae_encoding"] = True
        rgb_plan = sample.get("sequence_plan") or SequencePlan(has_text=True, has_vision=True)
        i2v["sequence_plan"] = replace(
            rgb_plan,
            condition_frame_indexes_vision=[0],
            condition_view_indexes_vision=[],
            has_action=False,
            condition_frame_indexes_action=[],
        )
        i2v.pop(CAMERA_ACTION_SLOTS_KEY, None)
        i2v.pop(SOURCE_STREAM_ID_KEY, None)
        i2v["action_stream_camera_pose_se3"] = None
        start_poses = geometry.get("sample_cape_poses", sample.get("camera_start_pose_se3"))
        if keep_cape and start_poses is not None:
            # Keep only the finalized start transforms. The input record can contain a full camera_to_world track.
            i2v["camera_geometry"] = {
                "camera_keys": keys,
                "camera_pose_available": True,
                "sample_cape_poses": start_poses,
            }
            return with_exposure_selection(
                i2v, "multiview_i2v_cape_sampled" if eligible else "multiview_i2v_cape_fallback"
            )

        # Remove calibrated geometry as well as its model-facing carriers. Keeping the hand-off keys
        # with None lets a mixed CaPE/mRoPE batch collate sample-aligned values in the production loader.
        i2v["camera_geometry"] = None
        i2v["camera_pose_available"] = False
        for key in (
            "caption_pose_se3",
            "camera_start_pose_se3",
            "lidar_start_pose_se3",
            "radar_start_pose_se3",
        ):
            i2v[key] = None
        metadata = dict(i2v.get("camera_pose_metadata") or {})
        if eligible:
            metadata.update(dropout=True, reason="pose_dropout")
        elif has_geometry:
            metadata["reason"] = "missing_future_action"
        i2v["camera_pose_metadata"] = metadata
        if self.format_pose_captions:
            captions = i2v["ai_caption"]
            i2v["ai_caption"] = (
                [_unavailable_caption(caption) for caption in captions]
                if isinstance(captions, list)
                else _unavailable_caption(captions)
            )
        return with_exposure_selection(i2v, "multiview_i2v_sampled" if eligible else "multiview_i2v_fallback")


def with_joint_camera_conditioning(dataset: Any, fdm_probability: float, *, i2v_cape_probability: float = 0.0) -> Any:
    """Install the multiview FDM/I2V draw once on the replayable dataset.

    The action builder's ``require_camera_pose`` applies only to single-view samples.
    ``fdm_probability`` applies to clips with both geometry and actions after geometry dropout.
    Of the remaining clips with valid geometry, including those missing future actions,
    ``i2v_cape_probability`` controls how often I2V retains first-frame CaPE. The default
    keeps all I2V unposed. Missing or dropped geometry always yields unposed I2V.
    """
    chain = dataset._augmentations
    names = list(chain)
    action = "camera_pose_action_to_training_format"
    boundary = "text_tokenization" if "text_tokenization" in chain else "remove_keys"
    if not names.index("sample_camera_geometry") < names.index(action) < names.index(boundary):
        raise ValueError(f"Expected finalized geometry, then camera actions, then {boundary}")
    if isinstance(chain[action], JointCameraConditioning):
        raise ValueError("Joint camera conditioning is already installed")
    chain[action] = JointCameraConditioning(
        chain[action],
        fdm_probability,
        i2v_cape_probability=i2v_cape_probability,
        format_pose_captions=chain["sample_camera_geometry"].add_camera_pose_info_to_caption,
    )
    return dataset
