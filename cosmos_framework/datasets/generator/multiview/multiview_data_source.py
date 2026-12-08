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

"""
Data-source catalog and wdinfo utilities for multiview AV datasets.

Three dataset versions are supported:

1. **mads-400k** (``mads_multiview_0823``): Original MADS 0823 dataset (~400k
   samples).  Data on dedicated sensitive bucket, *indexed* keys
   (``video_0``…``video_6``, ``world_scenario_0``…``_6``, ``metas``).

   - Bucket (data): ``nv-0-10206-bucket-sensitive``
   - Bucket (wdinfo): same as data bucket (wdinfo copied there)
   - Needs ``UnpackMetas`` augmentor to split packed ``metas`` JSON into
     per-camera dicts.

2. **mads-1.1m** (``mads_large_1p1m``): Larger dataset (~1.1M samples) with
   data organized by country/duration partitions.  *Camera-named* keys
   (``video_camera_front_wide_120fov``, ``metas_camera_front_wide_120fov``,
   etc.).

   - Bucket (data + wdinfo): ``bucket-s``
   - Data root: ``mads-large-dm/v0/{Country}_{duration}/resolution_720/…``
   - Per-camera metas (single dict, not packed list) — no ``UnpackMetas``
     needed.

Common to both:
  - Credential: ``credentials/gcp_training.secret``
  - Video: ``.mp4`` at **10 fps** (mads-400k, 100 frames) or **30 fps**
    (mads-1.1m, 300+ frames).
  - Control: ``world_scenario_*`` rendered hdmap bbox videos.
  - Captions: ``t2w_windows`` inside per-camera metas JSON, with
    ``qwen2p5_7b_caption``, ``_short``, ``_medium`` styles.
"""

from collections.abc import Callable
from typing import Final, Literal, Mapping

from cosmos_framework.configs.core import config
from cosmos_framework.data.webdataset.schema import DatasetInfo

from cosmos_framework.datasets.generator.multiview.camera_attributes import (
    MADS_CAMERA_ATTRIBUTES,
    MADS_CAMERA_VIEW_MAPPING,
)
from cosmos_framework.datasets.generator.multiview.caption_format import DEFAULT_CAPTION_PREFIXES
from cosmos_framework.datasets.generator.multiview.multiview_rig import MultiviewRig
from cosmos_framework.parallelism import context as distributed

# ---------------------------------------------------------------------------
# Camera definitions (shared between mads-400k and mads-1.1m)
# ---------------------------------------------------------------------------

DEFAULT_CAMERAS: Final[tuple[str, ...]] = (
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
    "camera_rear_left_70fov",
    "camera_cross_left_120fov",
    "camera_front_tele_30fov",
)

MADS_CAMERAS: Final[tuple[str, ...]] = (
    *DEFAULT_CAMERAS,
    "camera_front_fisheye_200fov",
    "camera_left_fisheye_200fov",
    "camera_right_fisheye_200fov",
    "camera_rear_fisheye_200fov",
)

DEFAULT_CAMERA_VIEW_MAPPING: Final[dict[str, int]] = dict(zip(DEFAULT_CAMERAS, range(len(DEFAULT_CAMERAS))))

MULTICAMVIDEO_CAMERAS: Final[tuple[str, ...]] = tuple(f"cam{idx:02d}" for idx in range(1, 11))
MULTICAMVIDEO_CAMERA_STREAM_ID_MAPPING: Final[dict[str, str]] = {camera: camera for camera in MULTICAMVIDEO_CAMERAS}
MULTICAMVIDEO_CAMERA_VIEW_MAPPING: Final[dict[str, int]] = dict(
    zip(MULTICAMVIDEO_CAMERAS, range(len(MULTICAMVIDEO_CAMERAS)))
)
MULTICAMVIDEO_VIDEO_KEY_MAPPING: Final[dict[str, str]] = {camera: f"video_{camera}" for camera in MULTICAMVIDEO_CAMERAS}
MULTICAMVIDEO_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {
    camera: f"metas_{camera}" for camera in MULTICAMVIDEO_CAMERAS
}
MULTICAMVIDEO_POSE_KEY_MAPPING: Final[dict[str, str]] = {camera: f"pose_{camera}" for camera in MULTICAMVIDEO_CAMERAS}
MADS_V1_POSE_KEY_MAPPING: Final[dict[str, str]] = {camera: f"pose_{camera}" for camera in MADS_CAMERAS}
ALPAMAYO_POSE_KEY_MAPPING: Final[dict[str, str]] = {camera: f"pose_{camera}" for camera in DEFAULT_CAMERAS}

DRIVESIM_CAMERA_CONTROL_CAMERAS: Final[tuple[str, ...]] = (
    "camera_bev_from_behind_ego",
    "camera_bev_looking_back_at_ego",
    "camera_crossleft",
    "camera_crossright",
    "camera_frontwide",
    "camera_rearleft",
    "camera_rearright",
)
DRIVESIM_CORNERCASE_CAMERAS: Final[tuple[str, ...]] = (
    "camera_front_tele_30fov",
    "camera_front_wide_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
)
DROID_CAMERAS: Final[tuple[str, ...]] = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")
DEFORM360_CAMERAS: Final[tuple[str, ...]] = tuple(
    f"brics-odroid-{index:03d}_cam{camera}" for index in range(1, 29) for camera in (0, 1)
)
LEROBOT_V2D_CAMERAS: Final[tuple[str, ...]] = (
    "ego_cam",
    "exo_cam_0",
    "exo_cam_1",
    "exo_cam_2",
    "exo_cam_3",
    "front_cam",
    "left_wrist_cam",
    "right_wrist_cam",
)
LEROBOT_AGIBOT_GEAR_CAMERAS: Final[tuple[str, ...]] = (
    "top_head",
    "hand_left",
    "hand_right",
    "head_center_fisheye",
)
LEROBOT_AGIBOT_BETA_ALPHA_CAMERAS: Final[tuple[str, ...]] = (
    "head",
    "hand_left",
    "hand_right",
    "head_center_fisheye",
    "head_left_fisheye",
    "head_right_fisheye",
    "back_left_fisheye",
    "back_right_fisheye",
)
LEROBOT_AGIBOT_2026_CAMERAS: Final[tuple[str, ...]] = (
    "top_head",
    "hand_left",
    "hand_right",
    "head_left_fisheye",
    "head_right_fisheye",
    "back_fisheye",
)
LEROBOT_EMBODIMENT_A_CAMERAS: Final[tuple[str, ...]] = ("main",)
LEROBOT_YAM_CAMERAS: Final[tuple[str, ...]] = ("top", "left_wrist", "right_wrist")
LEROBOT_BEHAVIOR1K_CAMERAS: Final[tuple[str, ...]] = ("head", "left_wrist", "right_wrist")
MULTICAMVIDEO_CAPTION_PREFIXES: Final[dict[str, str]] = {camera: camera for camera in MULTICAMVIDEO_CAMERAS}

MADS_CAMERA_ATTRIBUTES: Final[dict[str, dict[str, str | int]]] = {
    "camera_front_wide_120fov": {
        "camera_role": "front",
        "camera_type": "wide",
        "facing": "forward",
        "fov_degrees": 120,
    },
    "camera_cross_right_120fov": {
        "camera_role": "right_side",
        "camera_type": "wide",
        "facing": "right",
        "fov_degrees": 120,
    },
    "camera_rear_right_70fov": {
        "camera_role": "rear_right",
        "camera_type": "standard",
        "facing": "rear_right",
        "fov_degrees": 70,
    },
    "camera_rear_tele_30fov": {
        "camera_role": "rear",
        "camera_type": "telephoto",
        "facing": "backward",
        "fov_degrees": 30,
    },
    "camera_rear_left_70fov": {
        "camera_role": "rear_left",
        "camera_type": "standard",
        "facing": "rear_left",
        "fov_degrees": 70,
    },
    "camera_cross_left_120fov": {
        "camera_role": "left_side",
        "camera_type": "wide",
        "facing": "left",
        "fov_degrees": 120,
    },
    "camera_front_tele_30fov": {
        "camera_role": "front",
        "camera_type": "telephoto",
        "facing": "forward",
        "fov_degrees": 30,
    },
    "camera_front_fisheye_200fov": {
        "camera_role": "front",
        "camera_type": "fisheye",
        "facing": "forward",
        "fov_degrees": 200,
    },
    "camera_left_fisheye_200fov": {
        "camera_role": "left_side",
        "camera_type": "fisheye",
        "facing": "left",
        "fov_degrees": 200,
    },
    "camera_right_fisheye_200fov": {
        "camera_role": "right_side",
        "camera_type": "fisheye",
        "facing": "right",
        "fov_degrees": 200,
    },
    "camera_rear_fisheye_200fov": {
        "camera_role": "rear",
        "camera_type": "fisheye",
        "facing": "backward",
        "fov_degrees": 200,
    },
}
DEFAULT_CAMERA_ATTRIBUTES: Final[dict[str, dict[str, str | int]]] = {
    cam: MADS_CAMERA_ATTRIBUTES[cam] for cam in DEFAULT_CAMERAS
}

# Index-based position → camera name (for the MADS-400k transfer data where
# keys are ``video_0``, ``video_1``, …).
INDEX_TO_CAMERA_MAPPING: Final[dict[int, str]] = {
    0: "camera_front_wide_120fov",
    1: "camera_cross_left_120fov",
    2: "camera_cross_right_120fov",
    3: "camera_rear_left_70fov",
    4: "camera_rear_right_70fov",
    5: "camera_rear_tele_30fov",
    6: "camera_front_tele_30fov",
}

# ---------------------------------------------------------------------------
# Per-camera key mappings — "predict" layout (named keys, no control)
# ---------------------------------------------------------------------------

PREDICT_VIDEO_KEY_MAPPING: Final[dict[str, str]] = dict(zip(DEFAULT_CAMERAS, [f"video_{k}" for k in DEFAULT_CAMERAS]))
PREDICT_CAPTION_KEY_MAPPING: Final[dict[str, str]] = dict(
    zip(DEFAULT_CAMERAS, [f"metas_{k}_10s_chunks_qwen2p5_vl_32b" for k in DEFAULT_CAMERAS])
)
STRUCTURED_CAPTION_KEY_PREFIX: Final[str] = "structured_captions_qwen3-vl-8b-lora-v1.5-merged"
STRUCTURED_CAPTION_200_ALL_KEY_PREFIX: Final[str] = "structured_captions_200_all_qwen3-vl-8b-lora-v1.5-merged"
# WebDataset / Lance provenance key for Qwen3.5-27B 400-frame per-view captions.
COSMOS3P5_TIER1_400_CAPTION_KEY_PREFIX: Final[str] = "captions_400_all_qwen35-27b-caption-v2-v1"
STRUCTURED_CAPTION_PROBABILITY: Final[dict[str, float]] = {"caption_structured": 1.0}
ALPAMAYO_STRUCTURED_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {
    camera: f"{STRUCTURED_CAPTION_KEY_PREFIX}_{camera}" for camera in DEFAULT_CAMERAS
}
ALPAMAYO_400_ALL_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {
    camera: f"{COSMOS3P5_TIER1_400_CAPTION_KEY_PREFIX}_{camera}" for camera in DEFAULT_CAMERAS
}
ALPAMAYO_STRUCTURED_CAPTION_PROBABILITY: Final[dict[str, float]] = STRUCTURED_CAPTION_PROBABILITY

# ---------------------------------------------------------------------------
# Per-camera key mappings — "transfer" mads-400k (indexed keys)
# ---------------------------------------------------------------------------

_IDX_OF: Final[dict[str, int]] = {cam: idx for idx, cam in INDEX_TO_CAMERA_MAPPING.items()}
TRANSFER_VIDEO_KEY_MAPPING: Final[dict[str, str]] = {cam: f"video_{_IDX_OF[cam]}" for cam in DEFAULT_CAMERAS}
TRANSFER_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {cam: f"metas_{cam}" for cam in DEFAULT_CAMERAS}
TRANSFER_CONTROL_KEY_MAPPING: Final[dict[str, str]] = {cam: f"world_scenario_{_IDX_OF[cam]}" for cam in DEFAULT_CAMERAS}
TRANSFER_EMBEDDING_KEY_MAPPING: Final[dict[str, str]] = {cam: f"umt5_xxl_{_IDX_OF[cam]}" for cam in DEFAULT_CAMERAS}

# ---------------------------------------------------------------------------
# Per-camera key mappings — "transfer" mads-1.1m (camera-named keys)
#
# In the mads-1.1m webdataset, each data key already embeds the camera name:
#   video_camera_front_wide_120fov, metas_camera_front_wide_120fov,
#   world_scenario_camera_front_wide_120fov, umt5_xxl_camera_front_wide_120fov
# ---------------------------------------------------------------------------

TRANSFER_LARGE_VIDEO_KEY_MAPPING: Final[dict[str, str]] = {cam: f"video_{cam}" for cam in DEFAULT_CAMERAS}
TRANSFER_LARGE_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {cam: f"metas_{cam}" for cam in DEFAULT_CAMERAS}
TRANSFER_LARGE_CONTROL_KEY_MAPPING: Final[dict[str, str]] = {cam: f"world_scenario_{cam}" for cam in DEFAULT_CAMERAS}
LANCE_MADS_V1_CAMERA_STREAM_ID_MAPPING: Final[dict[str, str]] = {
    "camera_front_wide_120fov": "front_wide_120fov",
    "camera_cross_right_120fov": "cross_right_120fov",
    "camera_rear_right_70fov": "rear_right_70fov",
    "camera_rear_tele_30fov": "rear_tele_30fov",
    "camera_rear_left_70fov": "rear_left_70fov",
    "camera_cross_left_120fov": "cross_left_120fov",
    "camera_front_tele_30fov": "front_tele_30fov",
    "camera_front_fisheye_200fov": "front_fisheye_200fov",
    "camera_left_fisheye_200fov": "left_fisheye_200fov",
    "camera_right_fisheye_200fov": "right_fisheye_200fov",
    "camera_rear_fisheye_200fov": "rear_fisheye_200fov",
}
MADS_V1_VIDEO_KEY_MAPPING: Final[dict[str, str]] = {cam: f"video_{cam}" for cam in MADS_CAMERAS}
MADS_V1_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {
    cam: f"{STRUCTURED_CAPTION_KEY_PREFIX}_{cam}" for cam in MADS_CAMERAS
}
MADS_V1_200_ALL_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {
    cam: f"{STRUCTURED_CAPTION_200_ALL_KEY_PREFIX}_{cam}" for cam in MADS_CAMERAS
}
MADS_V1_400_ALL_CAPTION_KEY_MAPPING: Final[dict[str, str]] = {
    cam: f"{COSMOS3P5_TIER1_400_CAPTION_KEY_PREFIX}_{cam}" for cam in MADS_CAMERAS
}
MADS_V1_CONTROL_KEY_MAPPING: Final[dict[str, str]] = {cam: f"world_scenario_v4p0p1_{cam}" for cam in MADS_CAMERAS}
MADS_V1_CAPTION_PROBABILITY: Final[dict[str, float]] = STRUCTURED_CAPTION_PROBABILITY
TRANSFER_LARGE_EMBEDDING_KEY_MAPPING: Final[dict[str, str]] = {cam: f"umt5_xxl_{cam}" for cam in DEFAULT_CAMERAS}

# ---------------------------------------------------------------------------
# Rigs — the AV camera rigs a Lance multiview spec can declare
# ---------------------------------------------------------------------------

MADS_V1_RIG: Final[MultiviewRig] = MultiviewRig(
    name="mads_v1",
    cameras=MADS_CAMERAS,
    stream_id_mapping=LANCE_MADS_V1_CAMERA_STREAM_ID_MAPPING,
    video_key_mapping=MADS_V1_VIDEO_KEY_MAPPING,
    caption_key_mapping=MADS_V1_CAPTION_KEY_MAPPING,
    view_mapping=MADS_CAMERA_VIEW_MAPPING,
    caption_prefix_mapping=DEFAULT_CAPTION_PREFIXES,
    caption_probability=MADS_V1_CAPTION_PROBABILITY,
    control_key_mapping=MADS_V1_CONTROL_KEY_MAPPING,
    camera_attributes=MADS_CAMERA_ATTRIBUTES,
)

# Alpamayo publishes the seven non-fisheye cameras under the predict-style video keys
# and has no pre-rendered control stream, so it is RGB-only.
ALPAMAYO_RIG: Final[MultiviewRig] = MultiviewRig(
    name="alpamayo",
    cameras=DEFAULT_CAMERAS,
    stream_id_mapping=LANCE_MADS_V1_CAMERA_STREAM_ID_MAPPING,
    video_key_mapping=PREDICT_VIDEO_KEY_MAPPING,
    caption_key_mapping=ALPAMAYO_STRUCTURED_CAPTION_KEY_MAPPING,
    view_mapping=DEFAULT_CAMERA_VIEW_MAPPING,
    caption_prefix_mapping=DEFAULT_CAPTION_PREFIXES,
    caption_probability=ALPAMAYO_STRUCTURED_CAPTION_PROBABILITY,
    camera_attributes=MADS_CAMERA_ATTRIBUTES,
)

MULTICAMVIDEO_RIG: Final[MultiviewRig] = MultiviewRig(
    name="multicamvideo",
    cameras=MULTICAMVIDEO_CAMERAS,
    stream_id_mapping=MULTICAMVIDEO_CAMERA_STREAM_ID_MAPPING,
    video_key_mapping=MULTICAMVIDEO_VIDEO_KEY_MAPPING,
    caption_key_mapping=MULTICAMVIDEO_CAPTION_KEY_MAPPING,
    view_mapping=MULTICAMVIDEO_CAMERA_VIEW_MAPPING,
    caption_prefix_mapping=MULTICAMVIDEO_CAPTION_PREFIXES,
    caption_probability=STRUCTURED_CAPTION_PROBABILITY,
)


def make_identity_multiview_rig(*, name: str, cameras: tuple[str, ...]) -> MultiviewRig:
    """Build a rig whose camera keys, stream IDs, and ``video_*`` columns match."""
    return MultiviewRig(
        name=name,
        cameras=cameras,
        stream_id_mapping={camera: camera for camera in cameras},
        video_key_mapping={camera: f"video_{camera}" for camera in cameras},
        caption_key_mapping={camera: f"metas_{camera}" for camera in cameras},
        view_mapping=dict(zip(cameras, range(len(cameras)))),
        caption_prefix_mapping={camera: camera for camera in cameras},
        caption_probability=STRUCTURED_CAPTION_PROBABILITY,
    )


def identity_pose_key_mapping(cameras: tuple[str, ...]) -> dict[str, str]:
    """Return the conventional ``pose_<camera>`` mapping for an identity rig."""
    return {camera: f"pose_{camera}" for camera in cameras}


def generic_view_slots(max_views: int) -> tuple[str, ...]:
    """Return ``max_views`` positional view-slot names, ``view_00`` upwards."""
    if max_views < 1:
        raise ValueError(f"max_views must be >= 1, got {max_views}.")
    return tuple(f"view_{index:02d}" for index in range(max_views))


def make_generic_multiview_rig(*, name: str, max_views: int) -> MultiviewRig:
    """Build a rig of positional view slots for a table whose rows do not share a rig.

    The other rigs name physical sensors, which is only possible when every row of the
    table carries the same ones. A domain-balanced table does not: its rows come from
    many sources, so a camera name like ``observation.images.main`` exists on some rows
    and nowhere else. A slot here is therefore a position within one sample rather than
    a sensor; the Lance source resolves each row's own streams and binds them to slots
    ``view_00`` upwards, filling as many as that row can supply.

    ``max_views`` bounds the rig, and so bounds the vision tokens one sample can cost.
    The source drops the excess when a row offers more streams than there are slots.

    ``camera_attributes`` is left unset, unlike the AV rigs: a slot has no fixed role,
    facing, or field of view to describe, so the sampled-rig caption prefix cannot apply.
    """
    return make_identity_multiview_rig(name=name, cameras=generic_view_slots(max_views))


DRIVESIM_CAMERA_CONTROL_RIG: Final[MultiviewRig] = make_identity_multiview_rig(
    name="drivesim_camera_control",
    cameras=DRIVESIM_CAMERA_CONTROL_CAMERAS,
)
DRIVESIM_CORNERCASE_RIG: Final[MultiviewRig] = make_identity_multiview_rig(
    name="drivesim_cornercase",
    cameras=DRIVESIM_CORNERCASE_CAMERAS,
)
DROID_RIG: Final[MultiviewRig] = make_identity_multiview_rig(name="droid", cameras=DROID_CAMERAS)
DEFORM360_RIG: Final[MultiviewRig] = make_identity_multiview_rig(name="deform360", cameras=DEFORM360_CAMERAS)
LEROBOT_V2D_RIG: Final[MultiviewRig] = make_identity_multiview_rig(name="lerobot_v2d", cameras=LEROBOT_V2D_CAMERAS)
LEROBOT_AGIBOT_GEAR_RIG: Final[MultiviewRig] = make_identity_multiview_rig(
    name="lerobot_embodiment_c",
    cameras=LEROBOT_AGIBOT_GEAR_CAMERAS,
)
LEROBOT_AGIBOT_BETA_ALPHA_RIG: Final[MultiviewRig] = make_identity_multiview_rig(
    name="lerobot_agibot_beta_alpha",
    cameras=LEROBOT_AGIBOT_BETA_ALPHA_CAMERAS,
)
LEROBOT_AGIBOT_2026_RIG: Final[MultiviewRig] = make_identity_multiview_rig(
    name="lerobot_agibot_2026",
    cameras=LEROBOT_AGIBOT_2026_CAMERAS,
)
LEROBOT_EMBODIMENT_A_RIG: Final[MultiviewRig] = make_identity_multiview_rig(
    name="lerobot_embodiment_a", cameras=LEROBOT_EMBODIMENT_A_CAMERAS
)
LEROBOT_YAM_RIG: Final[MultiviewRig] = make_identity_multiview_rig(name="lerobot_yam", cameras=LEROBOT_YAM_CAMERAS)
LEROBOT_BEHAVIOR1K_RIG: Final[MultiviewRig] = make_identity_multiview_rig(
    name="lerobot_behavior1k",
    cameras=LEROBOT_BEHAVIOR1K_CAMERAS,
)

# The rig for a table whose rows come from many sources and so share no sensors. It is
# sized to the 480p subsample cap (``MAX_VIEWS_WITHOUT_SUBSAMPLE``), which the recipes
# apply to every other multiview stream, so a sample discovered from such a table costs
# no more vision tokens than any configured rig already may. That constant lives in the
# experiment configs, which must not be imported from here, so the value is repeated and
# the two are pinned together by a config test. Rows offering more streams than this are
# subsampled by the source.
MULTIVIEW_VIEW_SLOT_COUNT: Final[int] = 12
MULTIVIEW_VIEW_SLOTS: Final[tuple[str, ...]] = generic_view_slots(MULTIVIEW_VIEW_SLOT_COUNT)
MULTIVIEW_VIEW_SLOT_RIG: Final[MultiviewRig] = make_generic_multiview_rig(
    name="multiview_view_slots",
    max_views=MULTIVIEW_VIEW_SLOT_COUNT,
)

# ---------------------------------------------------------------------------
# GCS storage info
# ---------------------------------------------------------------------------

_GCS_STORAGE: Final = {
    "credential_path": "credentials/gcp_training.secret",
    # mads-400k (data on dedicated sensitive bucket)
    "sensitive_video_bucket": "nv-0-10206-bucket-sensitive",
    "nonsensitive_video_bucket": "nv-0-10206-bucket",
    # mads-1.1m (data + wdinfo on the same standard webdataset bucket)
    "webdataset_videos_s_bucket": "bucket-s",
}

# ---------------------------------------------------------------------------
# mads-1.1m: all per-partition wdinfo paths
# ---------------------------------------------------------------------------

_MADS_LARGE_WDINFO_BASE: Final[str] = "wdinfo/mads-large/v0"

_MADS_LARGE_PARTITIONS: Final[list[str]] = [
    "Denmark_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Denmark_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Finland_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "France_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "France_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Germany_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Germany_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Italy_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Italy_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Japan_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Poland_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Portugal_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "South_Korea_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "South_Korea_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Spain_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Spain_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Sweden_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "Sweden_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "United_Kingdom_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "United_Kingdom_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "United_States_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "United_States_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "United_States_20s/resolution_720/aspect_ratio_16_9/frames_5_10",
    "unknown_10s/resolution_720/aspect_ratio_16_9/frames_10_30",
    "unknown_20s/resolution_720/aspect_ratio_16_9/frames_10_30",
]

_MADS_LARGE_WDINFO_PATHS: Final[list[str]] = [
    f"{_MADS_LARGE_WDINFO_BASE}/{partition}/wdinfo_full.json" for partition in _MADS_LARGE_PARTITIONS
]

ALPAMAYO_DEC2024_WDINFO_PATHS: Final[list[str]] = [
    "wdinfo/alpamayo_dec2024/v0/resolution_1080/aspect_ratio_16_9/"
    "duration_10_30/wdinfo_test_all_camera_tars_exist.json",
]

_MADS_V1_WDINFO_TEMPLATE: Final[str] = (
    "wdinfo/mads-large/v1_all_camera_tars_exist/{partition}/"
    "resolution_1080/aspect_ratio_16_9/frames_10_30/wdinfo_full.json"
)
MADS_V1_PARTITIONS: Final[list[str]] = [
    "Austria_20s",
    "Denmark_10s",
    "Denmark_20s",
    "Finland_20s",
    "France_10s",
    "France_20s",
    "Germany_10s",
    "Germany_20s",
    "Italy_10s",
    "Italy_20s",
    "Japan_10s",
    "Poland_20s",
    "Portugal_20s",
    "South_Korea_10s",
    "South_Korea_20s",
    "Spain_10s",
    "Spain_20s",
    "Sweden_10s",
    "Sweden_20s",
    "United_Kingdom_10s",
    "United_Kingdom_20s",
    "United_States_10s",
    "United_States_20s",
    "unknown_10s",
    "unknown_20s",
]
MADS_V1_WDINFO_PATHS: Final[list[str]] = [
    _MADS_V1_WDINFO_TEMPLATE.format(partition=partition) for partition in MADS_V1_PARTITIONS
]
MADS_V1_ALL_MODALITIES_WDINFO_PATHS: Final[list[str]] = [
    path.replace("v1_all_camera_tars_exist", "v1_all_modalities_tars_exist") for path in MADS_V1_WDINFO_PATHS
]
# The immutable full-corpus snapshot: 40,282 shards holding 342,167 radar
# clips, which are the WebDataset samples the loader yields. The unversioned
# ``wdinfo.jsonl`` beside it is a stale subset of 10,019 shards / 90,703 clips
# and is write protected, so it cannot be refreshed in place; defaulting to it
# silently trained on 27% of the corpus.
MADS_V1_RADAR_BEV_COMPLETED_WDINFO_PATH: Final[str] = (
    "wdinfo/mads-large/v1_radar_ars620_completed/wdinfo_20260915_full.jsonl"
)
# New snapshot only. Built by intersecting the main camera, all-modalities
# (LiDAR), and radar-completed wdinfos above, then keeping clips that also
# have pose, F-theta, and rig. Those three source manifests are never rewritten.
MADS_V1_COMPLETE_SENSOR_WDINFO_PATH: Final[str] = "wdinfo/mads-large/v1_complete_sensors/wdinfo_20260918.jsonl"

# ---------------------------------------------------------------------------
# Dataset catalog — maps human-readable name → wdinfo paths (relative to
# the bucket root).  Add new multiview dataset splits here.
#
# Note on bucket/sensitivity mapping:
#   - "mads_multiview_0823" uses the dedicated sensitive bucket
#     (``nv-0-10206-bucket-sensitive``).
#   - "mads_large_1p1m" uses the standard webdataset-videos-s bucket
#     (``bucket-s``).  Both wdinfo and data tars live
#     in this bucket.  ``MADS_LARGE_BUCKET_OVERRIDE`` signals
#     ``get_multiview_dataset_info`` to use this bucket instead of the
#     default sensitive bucket.
# ---------------------------------------------------------------------------

# Sentinel to indicate a dataset uses the webdataset-videos-s bucket.
MADS_LARGE_BUCKET_OVERRIDE: Final[str] = "__webdataset_videos_s__"

MULTIVIEW_DATASET_CATALOG: Mapping[str, dict[str, list[str]]] = {
    # mads-400k: ~400k samples, indexed keys, data on sensitive bucket
    "mads_multiview_0823": {
        "sensitive": [
            "wdinfo/mads/cosmos-mads-dataset-transfer2-multiview-0823/v0/driving/"
            "resolution_720/aspect_ratio_16_9/duration_5_10/wdinfo_08232025.json",
        ],
    },
    # mads-1.1m: ~1.09M samples across 25 partitions, camera-named keys,
    # data + wdinfo on bucket-s
    "mads_large_1p1m": {
        MADS_LARGE_BUCKET_OVERRIDE: _MADS_LARGE_WDINFO_PATHS,
    },
    # Alpamayo Dec 2024: seven-camera predict data with per-camera structured captions.
    "alpamayo_dec2024": {
        MADS_LARGE_BUCKET_OVERRIDE: ALPAMAYO_DEC2024_WDINFO_PATHS,
    },
    # mads-large-dm/v1: 11-camera transfer data. The data prefix is
    # mads-large-dm/v1, while wdinfos live under wdinfo/mads-large/v1.
    "mads_large_v1": {
        MADS_LARGE_BUCKET_OVERRIDE: MADS_V1_WDINFO_PATHS,
    },
}


# WebDataset only flushes a sample once the key prefix changes, so a debug job needs more
# than one partition here.
MADS_V1_DEBUG_PARTITIONS: Final[tuple[str, ...]] = (
    "Austria_20s",
    "Denmark_10s",
    "Denmark_20s",
    "France_10s",
    "Italy_10s",
    "Spain_10s",
    "Spain_20s",
    "Sweden_10s",
    "Sweden_20s",
    "United_Kingdom_20s",
)


def mads_v1_debug_dataset_catalog(partitions: tuple[str, ...]) -> dict[str, dict[str, list[str]]]:
    """Restrict a debug job to a few MADS v1 partitions.

    Passing a catalog bypasses the full MADS recipe datacollection. This lives here rather
    than in an experiment config because Hydra imports and reloads every experiment module
    to register it: a reload rebinds the module's functions, and a config that had captured
    the old function object then fails to pickle for the async checkpointer. It also stays a
    deferred call so that a partition disappearing upstream fails the job that asked for it
    instead of every registered experiment.
    """
    wdinfo_paths = [path for path in MADS_V1_WDINFO_PATHS if any(f"/{partition}/" in path for partition in partitions)]
    if len(wdinfo_paths) != len(partitions):
        raise ValueError(f"expected one MADS v1 wdinfo per partition in {partitions}, got {wdinfo_paths}")
    return {"mads_large_v1": {MADS_LARGE_BUCKET_OVERRIDE: wdinfo_paths}}


def mads_v1_all_modalities_dataset_catalog(
    clip_duration_seconds: int | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Shards that have lidar, hdmap, and all 11-camera caption/WSM tars.

    Optionally select a nominal clip duration before reading multimedia shards.
    Long-window jobs can exclude 10s partitions without downloading their media.
    Duration selection does not replace exact per-window RGB/LiDAR alignment checks.
    """
    if clip_duration_seconds not in (None, 10, 20):
        raise ValueError("clip_duration_seconds must be None, 10, or 20")
    paths = list(MADS_V1_ALL_MODALITIES_WDINFO_PATHS)
    if clip_duration_seconds is not None:
        paths = [path for path in paths if f"_{clip_duration_seconds}s/" in path]
    return {"mads_large_v1": {MADS_LARGE_BUCKET_OVERRIDE: paths}}


def mads_v1_radar_bev_dataset_catalog(
    wdinfo_path: str = MADS_V1_RADAR_BEV_COMPLETED_WDINFO_PATH,
) -> dict[str, dict[str, list[str]]]:
    """Completed processed-radar shards, snapshotted while backfill runs."""
    return {"mads_large_v1": {MADS_LARGE_BUCKET_OVERRIDE: [wdinfo_path]}}


def mads_v1_complete_sensor_dataset_catalog(
    wdinfo_path: str = MADS_V1_COMPLETE_SENSOR_WDINFO_PATH,
) -> dict[str, dict[str, list[str]]]:
    """Clips with cameras, radar, LiDAR, pose, F-theta, and rig_json."""
    return {"mads_large_v1": {MADS_LARGE_BUCKET_OVERRIDE: [wdinfo_path]}}


def get_multiview_dataset_info(
    source_name: str,
    *,
    dataset_keys: list[str] | None = None,
    object_store: Literal["gcs"] = "gcs",
    dataset_catalog: Mapping[str, dict[str, list[str]]] = MULTIVIEW_DATASET_CATALOG,
) -> list[DatasetInfo]:
    """Build :class:`DatasetInfo` list for a multiview dataset.

    Args:
        source_name: Key into *dataset_catalog*.
        dataset_keys: Per-dataset keys forwarded to :class:`DatasetInfo`.
        object_store: Object store backend.  Only ``"gcs"`` is supported.
        dataset_catalog: Override the default catalog (mainly for testing).

    Returns:
        A list of :class:`DatasetInfo`, one per sensitivity type that has
        wdinfo entries.

    Raises:
        KeyError: If *source_name* is not in the catalog.
        ValueError: If *object_store* is not ``"gcs"``.
    """
    if source_name not in dataset_catalog:
        raise KeyError(
            f"Source '{source_name}' not in multiview dataset catalog.  Available: {list(dataset_catalog.keys())}"
        )

    if object_store != "gcs":
        raise ValueError(
            f"Multiview MADS data is only available on GCS (got object_store={object_store!r}).  "
            "The old AWS S3 location is deprecated."
        )

    dataset_infos: list[DatasetInfo] = []
    for sensitive_type, wdinfos in dataset_catalog[source_name].items():
        if not wdinfos:
            continue

        if sensitive_type == MADS_LARGE_BUCKET_OVERRIDE:
            # mads-1.1m: data and wdinfo on the same webdataset-videos-s bucket
            bucket = _GCS_STORAGE["webdataset_videos_s_bucket"]
        elif sensitive_type == "nonsensitive":
            bucket = _GCS_STORAGE["nonsensitive_video_bucket"]
        else:
            bucket = _GCS_STORAGE["sensitive_video_bucket"]

        dataset_infos.append(
            DatasetInfo(
                object_store_config=config.ObjectStoreConfig(
                    enabled=True,
                    credentials=_GCS_STORAGE["credential_path"],
                    bucket=bucket,
                ),
                wdinfo=wdinfos,
                per_dataset_keys=dataset_keys,
                source=source_name,
                opts={
                    "aspect_ratio": "16,9",
                },
            )
        )

    return dataset_infos


# Keep recipe imports lazy: the provider imports video augmentors with
# optional runtime dependencies that local-catalog users do not need.
def _get_recipe_cursor(is_production_database: bool = False) -> object:
    from cosmos_framework.datasets.generator.recipe_database_api import get_recipe_cursor

    return get_recipe_cursor(is_production_database=is_production_database)


def _get_datasource_wdinfos_w_aspect_ratio(
    **kwargs: object,
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, float], dict[str, str]]:


    raise RuntimeError("recipe data collections are not available in the public release")


def get_multiview_recipe_dataset_info(
    datacollection_name: str,
    *,
    dataset_keys: list[str] | None = None,
    storage_type: str = "gcp",
    is_production_database: bool = False,
    split: str = "train",
) -> list[DatasetInfo]:
    """Build multiview :class:`DatasetInfo` entries from a recipe datacollection.

    The recipe database stores wdinfo paths and datasource weights. The
    multiview loader still consumes regular ``DatasetInfo`` objects, so this
    adapter keeps recipe lookup isolated from decoding and augmentation code.
    """
    raise RuntimeError("recipe data collections are not available in the public release")


def get_multiview_dataset_key_tar_paths(root: str, tar_path: str, dataset_keys: list[str]) -> list[str]:
    """Return concrete tar paths loaded for one wdinfo tar entry and key list."""
    return [f"{root.rstrip('/')}/{dataset_key}/{tar_path.lstrip('/')}" for dataset_key in dataset_keys]


def find_missing_multiview_dataset_key_tars(
    wdinfo: Mapping[str, object],
    dataset_keys: list[str],
    exists_fn: Callable[[str], bool],
    *,
    max_tars: int | None = None,
) -> list[str]:
    """Find missing per-key tars implied by a wdinfo ``root`` and ``data_list``.

    Structured caption tars are not expected in the wdinfo itself. Runtime
    loading derives them as ``root / dataset_key / data_list[i]``; this helper
    validates those derived paths with a caller-provided existence function.
    """
    root = wdinfo.get("root")
    data_list = wdinfo.get("data_list")
    if not isinstance(root, str):
        raise ValueError("wdinfo must contain a string 'root'")
    if not isinstance(data_list, list):
        raise ValueError("wdinfo must contain a list 'data_list'")

    missing_paths: list[str] = []
    selected_tar_paths = data_list[:max_tars] if max_tars is not None else data_list
    for tar_path in selected_tar_paths:
        if not isinstance(tar_path, str):
            raise ValueError(f"wdinfo data_list entries must be strings, got {type(tar_path)}")
        for dataset_key_tar_path in get_multiview_dataset_key_tar_paths(root, tar_path, dataset_keys):
            if not exists_fn(dataset_key_tar_path):
                missing_paths.append(dataset_key_tar_path)
    return missing_paths
