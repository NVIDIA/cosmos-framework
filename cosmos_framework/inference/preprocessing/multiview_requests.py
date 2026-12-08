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

"""Multiview request admission on the standalone route (RF-032-MV MV2b; multiview_plan.md §2 item 1, §7 D3 / D20 / D21).

The original admitted every field of its multiview surface (``args.py`` = ``omni_requests.py`` at T f29a23915ed) and
validated the block at build time in ``_validate_multiview_options``. The route admits ``MULTIVIEW_REQUEST_FIELDS`` through
``inferencer._validate_supported``; with a multiview block the Transfer surface is T1's
``control_requests.TRANSFER_REQUEST_FIELDS`` (the ``wsm`` hint, ``control_guidance*``, ``num_video_frames_per_chunk``,
``num_conditional_frames``; D20, no second list) while T1's single-view refusals stay gated on ``multiview is None``
(``inference.py:4039``, D-T1-10). ``validate_multiview_request`` refuses, before ``build_sample`` and in route words, the
parts of the surface the route does not generate -- declared narrowings with VTC rows (task_records/RF-032-MV.md §6; legacy
supports all of them, multiview_plan.md §0e): geometry-only sidecars. ``optimize_raw_pixel_memory`` is admitted: the camera-major
items are built on the host (``multiview.multiview_sample_inputs``) and each camera moves to the device as it is encoded. Camera-pose action
conditioning and first-paragraph captions are admitted; joint sensors require their published codecs. Multi-chunk caption stitching
was one until RF-032-4 A2 lifted it (``pipelines/multiview_chunking``, RF-032-4.md section 42.2; the autoregressive arm keeps
its own refusal in ``multiview_ar_requests``). What legacy itself refuses (``num_outputs > 1``, ``enable_sound``, two hints, a hint-level ``control_path``, a
camera without a caption, ...) keeps legacy's message from the request layer. The block and the hints are read through
``getattr`` (the original's ``args.py:1996`` pattern), so a release-pruned schema still imports this module. View completion
(mixed per-view ``vision_path``) is admitted since RF-032-4 A1 (2026-11-02): ``preprocessing/multiview_completion``.
"""

from typing import Any

from cosmos_framework.inference.preprocessing.omni_requests import TransferHintKey

# legacy: args.py:559-603 (MultiviewOverrides), :943-950 (per_view_negative_prompt). Both are admitted with a multiview block
# only: the negative caption is read on the per-view caption path alone (inference.py:2050, _expand_negative_captions), and the
# route's pre-existing single-view pin keeps the generic refusal for a request without a block.
MULTIVIEW_REQUEST_FIELDS = frozenset({"multiview", "output_fps", "per_view_negative_prompt"})

# Camera-pose action requests use the shared pose reader. Geometry-only requests still need a generation receiver.
MULTIVIEW_CAMERA_POSE_REFUSAL = (
    "camera geometry without camera-pose conditioning is not supported on the standalone route"
)

# retirement row 14 (declared change of the RF-032-MV D6 text): the joint sensor arms run on the route when the checkpoint
# publishes the sensor's tokenizer (loading/lidar.py, loading/radar.py); the refusal names the sensors this checkpoint cannot decode
MULTIVIEW_SENSOR_HINT_REFUSAL = (
    "Joint camera + {sensors} generation is not supported on this checkpoint: it publishes no {sensors} tokenizer "
    "(the model config declares no {sensors}_tokenizer / state channels); drop the {sensors} hint for a camera-only "
    "multiview request."
)


def validate_multiview_request(
    request: Any, *, allow_joint_lidar: bool = False, allow_joint_radar: bool = False
) -> None:
    """The route-side refusals for a request that carries a multiview block (declared narrowings, RF-032-MV.md §6).

    Called from ``inferencer._validate_supported`` before the generic allowlist message so these messages win (as T1's
    ``validate_transfer_request`` does); a request without a block is untouched.
    """
    multiview = getattr(request, "multiview", None)
    if multiview is None:
        return
    # The shared caption reader applies first_caption_paragraph_only to each view.
    # T4d (RF-032-4): a recognised causal student with a LiDAR tokenizer admits the lidar hint (the joint arm's request-time rules
    # run at build, legacy's check_causal_multiview_options); row 14: a checkpoint that publishes the sensor's tokenizer admits
    # the hint on the bidirectional joint arms too (joint_sensor_requests.snapshot_joint_sensor_codecs)
    refused_sensors = tuple(
        key
        for key, admitted in ((TransferHintKey.LIDAR, allow_joint_lidar), (TransferHintKey.RADAR, allow_joint_radar))
        if not admitted
    )
    sensors = [key.value for key in refused_sensors if getattr(request, key.value, None) is not None]
    if sensors:
        raise ValueError(MULTIVIEW_SENSOR_HINT_REFUSAL.format(sensors=" + ".join(sensors)))
    if not multiview.has_camera_pose and any(view.camera_geometry_path is not None for view in multiview.views):
        raise ValueError(MULTIVIEW_CAMERA_POSE_REFUSAL)
