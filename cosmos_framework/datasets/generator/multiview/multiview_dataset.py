# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
Webdataset-based multiview video dataset and dataloader for AV training.

Ported from the older ``projects.cosmos.predict2_multiview`` codebase to the
cosmos3 VFM infrastructure.

Supports three modes of operation:

1. **Single-view transfer** — Front camera only, with hdmap_bbox control.
   Uses ``camera_keys=("camera_front_wide_120fov",)`` and the indexed
   transfer key mappings (``video_0``, ``world_scenario_0``, etc.).
2. **Multiview transfer** — All (or a subset of) cameras, with control.
   Uses the same indexed key mappings as (1) but with multiple cameras.
3. **Multiview predict** — All cameras, no control signal.
   Uses named key mappings (``video_camera_front_wide_120fov``, etc.).

Key differences vs. the old version:

* Imports use ``cosmos_framework.datasets.generator`` (cosmos3 cached replay
  dataloader, distributors, decoders).
* The dataset catalog and all camera/key constants live in
  ``cosmos_framework.datasets.generator.multiview.multiview_data_source``.
"""

# isort: off
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Optional, TypeAlias, cast

import attrs
import torch
import torchvision.transforms.functional as torchvision_F
import webdataset as wds
from einops import rearrange

from cosmos_framework.data.generator.conditioning.data_and_condition import SPATIAL_PRESENCE_KEY
from cosmos_framework.data.generator.conditioning.pose_availability import CAMERA_POSE_METADATA_KEY
from cosmos_framework.datasets.generator.multiview.wsm_spatial_config import WSMMaskConfig
from cosmos_framework.datasets.generator.multiview.wsm_spatial import (
    WSM_FRAME_IDS_KEY,
    native_wsm_presence,
)

from cosmos_framework.data.decoders.json_loader import json_decoder
from cosmos_framework.data.decoders.video_decoder import video_naive_bytes
from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.webdataset.schema import DatasetConfig
from cosmos_framework.data.webdataset.distributors import ShardlistBasic
from cosmos_framework.runtime.logging import log
from cosmos_framework.datasets.generator.augmentors.duration_fps_text_timestamps import (
    DurationFPSTextTimeStamps,
)
from cosmos_framework.datasets.generator.augmentors.camera_pose_caption import CameraPoseCaption
from cosmos_framework.datasets.generator.augmentors.first_caption_paragraph import (
    FirstCaptionParagraph,
)
from cosmos_framework.datasets.generator.augmentors.image_editing_transform import RemoveKeys
from cosmos_framework.datasets.generator.augmentors.resolution_text_info import ResolutionTextInfo
from cosmos_framework.datasets.generator.augmentors.sequence_plan import (
    MultiviewSequencePlanAugmentor,
    SequencePlanAugmentor,
)
from cosmos_framework.datasets.generator.augmentors.text_tokenizer import (
    _SYSTEM_PROMPTS,
    TextTokenizerTransform,
    TextTokenizerTransformForTransfer,
)
from cosmos_framework.datasets.generator.cached_replay_dataloader import (
    CachedReplayDataLoader,
    get_cached_replay_dataloader,
)
from cosmos_framework.datasets.generator.distributor.parallel_sync_multi_aspect_ratio import (
    ShardlistMultiAspectRatioParallelSync,
)
from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.datasets.generator.action.utils.pose_utils import (
    PoseConvention,
    RotationConvention,
)
from cosmos_framework.datasets.generator.multiview.caption_format import (
    DEFAULT_CAPTION_PREFIXES,
    first_caption_paragraph,
    format_multiview_caption,
    format_separate_view_captions,
    format_view_caption,
)
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    ACTION_STREAM_CAMERA_POSE_KEY,
    CAMERA_ACTION_LAYOUTS,
    CAMERA_ACTION_SLOTS_KEY,
    CAMERA_POSE_AVAILABLE_KEY,
    CAMERA_START_POSE_KEY,
    CAPTION_POSE_KEY,
    SLOTTED_CAMERA_ACTION_LAYOUTS,
    SOURCE_STREAM_ID_KEY,
    CameraActionLayout,
    CameraActionNormalization,
    CameraActionSlots,
    build_camera_pose_action,
    camera_to_world_from_pose_table,
    read_camera_pose_table_from_bytes,
    rebase_camera_start_poses_on_mean,
)
from cosmos_framework.datasets.generator.multiview.multiview_data_source import (
    ALPAMAYO_STRUCTURED_CAPTION_KEY_MAPPING,
    ALPAMAYO_STRUCTURED_CAPTION_PROBABILITY,
    DEFAULT_CAMERA_VIEW_MAPPING,
    DEFAULT_CAMERAS,
    INDEX_TO_CAMERA_MAPPING,
    MADS_CAMERA_ATTRIBUTES,
    MADS_CAMERA_VIEW_MAPPING,
    MADS_V1_CAPTION_KEY_MAPPING,
    MADS_V1_CAPTION_PROBABILITY,
    MADS_V1_CONTROL_KEY_MAPPING,
    MADS_V1_VIDEO_KEY_MAPPING,
    MULTIVIEW_DATASET_CATALOG,
    PREDICT_CAPTION_KEY_MAPPING,
    PREDICT_VIDEO_KEY_MAPPING,
    TRANSFER_CAPTION_KEY_MAPPING,
    TRANSFER_CONTROL_KEY_MAPPING,
    TRANSFER_LARGE_CAPTION_KEY_MAPPING,
    TRANSFER_LARGE_CONTROL_KEY_MAPPING,
    TRANSFER_LARGE_VIDEO_KEY_MAPPING,
    TRANSFER_VIDEO_KEY_MAPPING,
    get_multiview_dataset_info,
    get_multiview_recipe_dataset_info,
)
from cosmos_framework.datasets.generator.multiview.camera_geometry import (
    SOURCE_CALIBRATION_ERROR_KEY,
    SOURCE_FPS_KEY,
    SOURCE_GEOMETRY_KEY,
    SOURCE_RIG_JSON_KEY,
    FinalizeCameraGeometry,
)
from cosmos_framework.datasets.generator.multiview.camera_geometry_io import (
    ALL_GEOMETRY_ROLES,
    RIG_ONLY_ROLES,
    LoadMadsCameraGeometry,
)
from cosmos_framework.datasets.generator.multiview.surround_radar import (
    RADAR_ITEM_SCAN_SECONDS_KEY as SURROUND_RADAR_ITEM_SCAN_SECONDS_KEY,
    FRONT_SENSOR_NAME,
    RADAR_ITEM_EGO_SPEED_KEY_SURROUND,
    RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND,
    RADAR_ITEM_SENSOR_ROW_KEYS,
    SURROUND_MAP_PAYLOADS_KEY,
    SURROUND_RADAR_SOURCE_KEY,
    SURROUND_RAW_RADAR_KEY,
    ExtractSurroundRadarWindows,
    ScanTimeReferenceMismatch,
    SurroundRadarSource,
    SurroundSensorClip,
    resolve_surround_sensors,
    scan_seconds_from_camera_frames,
    surround_ego_speed_rows,
    surround_radar_items,
)
from cosmos_framework.datasets.generator.multiview.rig_sampler import (
    CameraCountSelection,
    CameraSampler,
    RandomCameraSampler,
    validate_camera_count_selection,
)
from cosmos_framework.data.generator.processors.data_utils import read_positive_int_metadata
from cosmos_framework.data.generator.processors.multiview import slice_camera_major_frames
from cosmos_framework.datasets.generator.webdataset import Dataset
from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    align_prepared_range_videos,
    crop_range_video_width,
    enforce_tokenizer_clip_length,
    list_rangemap_sweep_ids,
    load_prepared_lidar_video_3ch,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import (
    LidarRangeProjectionConfig,
    transfer_range_projection,
)
from cosmos_framework.data.tokenizer.radar.grid import MASK as RADAR_MASK
from cosmos_framework.data.tokenizer.radar.mount import (
    MissingRadarSensor,
    is_radar_upside_down,
    undo_upside_down_mount,
)
from cosmos_framework.data.tokenizer.radar.ranged_clip_tar import RadarAssetReadError, RangedClipTar
from cosmos_framework.data.tokenizer.radar.preprocessing import (
    Modality as RadarModality,
    count_scans as count_radar_scans,
    decode_scan_grids as decode_radar_scan_grids,
    load_prepared_radar_video,
    list_scans as list_radar_scans,
    load_radar_bev_manifest,
    select_scans_for_camera_window as select_radar_scans_for_camera_window,
)

# isort: on
from cosmos_framework.data.decoders.torchcodec_video import TorchCodecVideoReader

# ---------------------------------------------------------------------------
# Megatron is optional — only needed for context-parallel / TP sync.
# ---------------------------------------------------------------------------
try:
    from megatron.core import parallel_state

    _USE_MEGATRON = True
except ImportError:
    _USE_MEGATRON = False


CameraKeyType: TypeAlias = str
CameraAttributeMapping: TypeAlias = Mapping[CameraKeyType, Mapping[str, str | int]]
# Opens the duration/resolution caption metadata as its own paragraph, as single-view video and audio prompts do.
CAPTION_META_SEPARATOR = "\n\nMeta: "
LIDAR_RANGEMAP_KEY = "lidar_rangemap"
HDMAP_RANGEMAP_KEY = "hdmap_rangemap"
# MADS v1 stores both range modalities below ``.../lidar/`` in the tar.
LIDAR_RANGEMAP_STORAGE_KEY = f"lidar/{LIDAR_RANGEMAP_KEY}"
HDMAP_RANGEMAP_STORAGE_KEY = f"lidar/{HDMAP_RANGEMAP_KEY}"
RADAR_BEV_KEY = "radar_bev"
# The republished shards, whose members follow the reference shard's clip order. The
# original ``radar_proc/`` prefix emitted its real clips before its missing-clip markers,
# which the loader's positional alignment paired with the wrong clip's frames and captions.
# The override exists only while the republication runs: a radar-only recipe reads one tar,
# so it has nothing to misalign against and can still train off ``radar_proc``. It goes away
# once that prefix is deleted.
RADAR_BEV_STORAGE_KEY = os.environ.get("COSMOS3_RADAR_BEV_STORAGE_KEY", "radar_processed/front_radar_ars620")
# Per-scan Doppler ambiguity interval ``A`` (m/s) of the transfer window, ``[T]`` float32 aligned
# with ``radar_grid`` / ``map_grid``. Written by :class:`ExtractRadarTransferWindow` and consumed by
# the joint packers, which emit it per radar item as ``RADAR_ITEM_AMBIGUITY_KEY``.
RADAR_SCAN_AMBIGUITY_KEY = "radar_scan_doppler_ambiguity"
# Per-sample list aligned 1:1 with the ``radar`` stream's items (``[map_control, radar_target]``):
# each entry is that item's ``[T]`` A. The map control is rasterized from the same cycles as the
# target, so both items carry the same A. A ``phase_plus_a`` radar tokenizer encodes every item with
# it (channel 6 = ``(A - 22) / 4.1`` on occupied cells); V0 / V1 ignore it.
RADAR_ITEM_AMBIGUITY_KEY = "radar_doppler_ambiguity"
# Per-scan ego speed (m/s) from the radar manifest, ``[T]`` float32, carried beside the scan ids
# (and sliced with them) so drawn samples can be scored for static-world Doppler consistency. Not
# read by the model.
RADAR_EGO_SPEED_KEY = "radar_ego_speed"
# Per-scan position on the camera's frame axis, ``[T]`` float64 aligned with ``radar_grid``: the
# manifest's ``video_frame``, i.e. the scan's measurement time expressed in (fractional) camera
# frames. ``camera_frame_id`` is this value rounded. Written by :class:`ExtractRadarTransferWindow`
# when the recipe places scans by their real time (``radar_scan_time_positions``).
RADAR_SCAN_VIDEO_FRAME_KEY = "radar_scan_video_frame"
# Per-sample list aligned 1:1 with the ``radar`` stream's items, like ``RADAR_ITEM_AMBIGUITY_KEY``:
# each entry is that item's ``[T]`` scan times in seconds from the sample's first camera frame. The
# model places each scan on the shared time axis (mRoPE and the cross-view capture-time window) at
# this time instead of at ``index / radar_fps``. Absent unless ``radar_scan_time_positions``.
RADAR_ITEM_SCAN_SECONDS_KEY = "radar_scan_seconds"
# Surround radar writes its corners' measured scan times into this same per-item row (and the front's, under
# ``radar_scan_time_positions``, on by default for surround; None for a front kept on the radar_fps grid), so
# the packer reads every timed radar item through GenerationDataClean.temporal_seconds_radar.
assert SURROUND_RADAR_ITEM_SCAN_SECONDS_KEY == RADAR_ITEM_SCAN_SECONDS_KEY
# A :class:`RadarDecodePlan` that ``ExtractRadarTransferWindow(defer_decode=True)`` writes in place of
# ``map_grid`` / ``radar_grid``, for a formatter that decodes only the scans its sample keeps.
RADAR_DECODE_PLAN_KEY = "radar_decode_plan"
# Optional alias for back-ingested WebDataset rangemap tars. ``__key__`` remains canonical.
RANGEMAP_COMPAT_CLIP_KEY = "_rangemap_compat_clip_key"
DEFAULT_LIDAR_TRANSFER_CAPTION_CAMERA = "camera_front_wide_120fov"
# Cycle rate of the ARS 620, which mRoPE needs to place radar scans in seconds. The sensor
# does not divide the 30 fps camera clock, so the ``camera_frame_id`` a scan carries advances
# by 1 or 2 alternately and no fixed stride relates the two streams.
DEFAULT_RADAR_FPS: float = 20.0
# Set by the Lance source to pin one control modality per row, so every view of a sample
# is conditioned on the same signal.
SELECTED_CONTROL_MODALITY_KEY = "_selected_control_modality"
# Every control signal a multiview row may be conditioned on, in canonical order. These
# are one vocabulary, not two: a WSM render, a depth map and a Canny edge map all occupy
# the same control slot and differ only in where the signal comes from. Which of them are
# derived from RGB rather than read as persisted media is decided in exactly one place per
# side: ``AddMultiviewSelectedControl._from_video`` here, and the source-side resolvers in
# the Lance dataset. A source that cannot serve some of these validates its own subset.
CONTROL_MODALITIES: tuple[str, ...] = ("wsm", "edge", "blur", "depth", "seg")
# The one key the packed control clip travels under, whatever signal it holds.
MULTIVIEW_CONTROL_KEY = "control_input"
# The camera-major target clip that every multiview augmentor reads and writes.
_MULTIVIEW_TARGET_KEY = "video"
_MULTIVIEW_WEBDATASET_DEBUG_DUMP_ENABLED = False


def validate_separate_view_text_tokenization(
    *,
    enabled: bool,
    camera_order: Sequence[CameraKeyType],
    single_caption_camera_name: CameraKeyType | None,
    single_caption_probability: float,
    use_two_pass_caption_format: bool,
    full_video_caption_config: dict[str, dict[str, float]] | None,
    per_view_caption_dropout_rate: float = 0.0,
    add_view_prefix_to_caption: bool = False,
    append_camera_role_to_caption: bool = False,
) -> None:
    """Validate that a caption layout has exactly one independently tokenizable caption per camera."""
    if not 0.0 <= per_view_caption_dropout_rate <= 1.0:
        raise ValueError("per_view_caption_dropout_rate must be between 0 and 1")
    if append_camera_role_to_caption and not enabled:
        raise ValueError("Camera-role captions require separate view text tokenization")
    if per_view_caption_dropout_rate > 0 and (
        not enabled or not (add_view_prefix_to_caption or append_camera_role_to_caption)
    ):
        raise ValueError("Per-view caption dropout requires separate view text tokenization and camera headers")
    if not enabled:
        return
    if not camera_order:
        raise ValueError("Separate view text tokenization requires at least one camera view")
    if single_caption_camera_name is not None and (
        len(camera_order) != 1 or camera_order[0] != single_caption_camera_name
    ):
        raise ValueError("Separate view text tokenization requires one caption per selected camera")
    if single_caption_probability != 1.0:
        raise ValueError("Separate view text tokenization is incompatible with single-caption sampling")
    if use_two_pass_caption_format:
        raise ValueError("Separate view text tokenization is incompatible with two-pass caption formatting")
    if full_video_caption_config is not None:
        raise ValueError("Separate view text tokenization does not support global full-video captions")


def _json_dict_or_none(value: Any) -> dict[str, Any] | None:
    """Return *value* as a dict, parsing it as JSON first when it is a string."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _caption_payload_to_object(value: Any) -> Any:
    """Parse a JSON caption payload, leaving plain-text captions untouched."""
    parsed = _json_dict_or_none(value)
    return value if parsed is None else parsed


def _has_meaningful_caption_text(value: Any) -> bool:
    """Return whether a caption payload contains at least one non-whitespace string."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(_has_meaningful_caption_text(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return any(_has_meaningful_caption_text(item) for item in value)
    return False


def _normalize_conditioning_config(conditioning_config: dict[int, float] | None) -> dict[int, float] | None:
    """Validate a ``{num_condition_frames: weight}`` map and rescale it to sum to one."""
    if conditioning_config is None:
        return None
    for num_frames, prob in conditioning_config.items():
        if not isinstance(num_frames, int) or num_frames < 0:
            raise ValueError(f"conditioning_config keys must be non-negative integers, got {num_frames}")
        if not isinstance(prob, (int, float)) or prob < 0:
            raise ValueError(f"conditioning_config values must be non-negative numbers, got {prob}")
    total_prob = sum(conditioning_config.values())
    if total_prob <= 0:
        raise ValueError("conditioning_config probabilities must sum to a positive number")
    return {num_frames: prob / total_prob for num_frames, prob in conditioning_config.items()}


class DumpMultiviewWebDatasetSample(Augmentor):
    """One-off WebDataset sample dumper for Lance parity debugging.

    This is intentionally controlled by a module-level static flag rather than a
    Hydra option. It dumps one raw WebDataset sample per worker/rank.
    """

    def __init__(self, *, stage: str) -> None:
        super().__init__(input_keys=[], output_keys=[])
        if stage != "raw":
            raise ValueError(f"stage must be 'raw', got {stage!r}")
        self.stage = stage
        self._dumped = False

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        return self._dump_raw(data)

    def _dump_raw(self, data: dict[str, Any]) -> dict[str, Any]:
        if self._dumped:
            return data
        sample_dir = self._sample_dir(data)
        try:
            self._dump_sample(data, sample_dir / "raw")
            self._dumped = True
            log.info(f"Dumped raw multiview WebDataset debug sample to {sample_dir / 'raw'}", rank0_only=False)
        except Exception as error:
            log.warning(f"Failed to dump raw multiview WebDataset debug sample: {error}", rank0_only=False)
        return data

    def _sample_dir(self, data: dict[str, Any]) -> Path:
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker is not None else 0
        rank = os.environ.get("RANK") or os.environ.get("SLURM_PROCID") or "0"
        sample_url = str(data.get("__url__") or "unknown_url")
        url_hash = hashlib.sha1(sample_url.encode("utf-8")).hexdigest()[:12]
        url_name = sample_url.rstrip("/").rsplit("/", 1)[-1].replace("/", "_")
        sample_key = str(data.get("__key__") or "unknown_key").replace("/", "_")
        return (
            Path("multiview_webdataset_debug")
            / f"rank_{rank}"
            / f"worker_{worker_id:02d}"
            / f"{url_hash}_{url_name}_{sample_key}"
        )

    def _dump_sample(self, data: dict[str, Any], output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {
            "stage": self.stage,
            "cwd": str(Path.cwd()),
            "sample_key": str(data.get("__key__") or ""),
            "sample_url": str(data.get("__url__") or ""),
            "source_sample_id_candidate": f"{data.get('__url__')}:{data.get('__key__')}",
            "keys": list(data.keys()),
            "values": {},
        }
        for key, value in data.items():
            manifest["values"][key] = self._dump_value(key, value, output_dir)
        self._dump_media_previews(data, output_dir)
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    def _dump_value(self, key: str, value: Any, output_dir: Path) -> Any:
        if isinstance(value, torch.Tensor):
            return self._dump_tensor(key, value, output_dir)
        if isinstance(value, (bytes, bytearray, memoryview)):
            return self._dump_bytes(key, bytes(value), output_dir)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        try:
            json.dumps(value)
            return value
        except TypeError:
            return repr(value)

    def _dump_tensor(self, key: str, value: torch.Tensor, output_dir: Path) -> dict[str, Any]:
        tensor_dir = output_dir / "tensors"
        tensor_dir.mkdir(parents=True, exist_ok=True)
        tensor_cpu = value.detach().cpu()  # [*shape]
        tensor_path = tensor_dir / f"{key.replace('/', '_')}.pt"
        torch.save(tensor_cpu, tensor_path)
        return {
            "type": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "path": str(tensor_path.relative_to(output_dir)),
        }

    def _dump_bytes(self, key: str, value: bytes, output_dir: Path) -> dict[str, Any]:
        artifact_dir = output_dir / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        file_name = key.replace("/", "_")
        if key.startswith("video") or "world_scenario" in key or "control" in key:
            file_name += ".mp4"
        elif "rangemap" in key or key.startswith("lidar_") or key.startswith("hdmap_"):
            file_name += ".tar"
        else:
            file_name += ".bin"
        artifact_path = artifact_dir / file_name
        artifact_path.write_bytes(value)
        return {
            "type": "bytes",
            "num_bytes": len(value),
            "path": str(artifact_path.relative_to(output_dir)),
        }

    def _dump_media_previews(self, data: dict[str, Any], output_dir: Path) -> None:
        self._dump_video_value("video", data.get("video"), data, output_dir)
        self._dump_video_value(MULTIVIEW_CONTROL_KEY, data.get(MULTIVIEW_CONTROL_KEY), data, output_dir)
        self._dump_lidar_value("lidar_range", data.get("lidar_range"), output_dir)
        self._dump_lidar_value("hdmap_range", data.get("hdmap_range"), output_dir)
        self._dump_lidar_value("lidar", data.get("lidar"), output_dir)

    def _dump_video_value(self, name: str, value: Any, data: dict[str, Any], output_dir: Path) -> None:
        if isinstance(value, torch.Tensor):
            self._dump_video_tensor(name, value, data, output_dir)
            return
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview)):
            for index, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    self._dump_video_tensor(f"{name}_{index:02d}", item, data, output_dir)

    def _dump_video_tensor(self, name: str, tensor: torch.Tensor, data: dict[str, Any], output_dir: Path) -> None:
        clip = self._to_uint8_video(tensor)  # [3,T,H,W] or None
        if clip is None:
            return
        video_dir = output_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        file_name = name.replace("/", "_")
        self._save_mp4(clip, video_dir / f"{file_name}.mp4", data)

        try:
            n_views = int(data.get("sample_n_views", 1))
            frames_per_view = int(data["num_video_frames_per_view"])
        except Exception:
            return
        if n_views <= 1 or frames_per_view * n_views > clip.shape[1]:
            return
        views = [
            clip[:, view_index * frames_per_view : (view_index + 1) * frames_per_view]  # [3,Tv,H,W]
            for view_index in range(n_views)
        ]
        for view_index, view_clip in enumerate(views):
            self._save_mp4(view_clip, video_dir / f"{file_name}_view_{view_index:02d}.mp4", data)
        grid = self._make_video_grid(views)  # [3,Tg,Hg,Wg]
        self._save_mp4(grid, video_dir / f"{file_name}_grid.mp4", data)

    @staticmethod
    def _to_uint8_video(tensor: torch.Tensor) -> torch.Tensor | None:
        if tensor.ndim != 4:
            return None
        clip = tensor.detach().cpu()  # [C,T,H,W]
        if clip.shape[0] == 1:
            clip = clip.repeat(3, 1, 1, 1)  # [3,T,H,W]
        elif clip.shape[0] >= 3:
            clip = clip[:3]  # [3,T,H,W]
        else:
            return None
        if clip.dtype == torch.uint8:
            return clip.contiguous()  # [3,T,H,W]
        clip_float = clip.to(torch.float32)  # [3,T,H,W]
        finite = torch.isfinite(clip_float)  # [3,T,H,W]
        clip_float = torch.where(finite, clip_float, torch.zeros_like(clip_float))  # [3,T,H,W]
        min_value = float(clip_float.min().item())
        max_value = float(clip_float.max().item())
        if min_value >= 0.0 and max_value <= 1.0:
            clip_float = clip_float * 255.0  # [3,T,H,W]
        elif min_value >= -1.0 and max_value <= 1.0:
            clip_float = (clip_float + 1.0) * 127.5  # [3,T,H,W]
        return clip_float.clamp(0, 255).round().to(torch.uint8).contiguous()  # [3,T,H,W]

    @staticmethod
    def _make_video_grid(views: list[torch.Tensor]) -> torch.Tensor:
        cols = min(4, len(views))
        rows = (len(views) + cols - 1) // cols
        blank = torch.zeros_like(views[0])  # [3,T,H,W]
        padded = views + [blank] * (rows * cols - len(views))
        frame_rows: list[torch.Tensor] = []
        for row_index in range(rows):
            row_views = padded[row_index * cols : (row_index + 1) * cols]
            frame_rows.append(torch.cat(row_views, dim=3))  # [3,T,H,Wrow]
        return torch.cat(frame_rows, dim=2)  # [3,T,Hgrid,Wgrid]

    def _save_mp4(self, clip: torch.Tensor, path: Path, data: dict[str, Any]) -> None:
        try:
            from cosmos_framework.datasets.generator.local_datasets.helper import (
                save_video_frames_to_mp4,
            )

            fps = float(data.get("fps", 10.0))
            save_video_frames_to_mp4(clip, str(path), fps=fps, overlay_frame_id=True)
        except Exception as error:
            log.warning(f"Failed to save debug mp4 {path}: {error}", rank0_only=False)

    def _dump_lidar_value(self, name: str, value: Any, output_dir: Path) -> None:
        if isinstance(value, torch.Tensor):
            self._dump_lidar_tensor(name, value, output_dir)
            return
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview)):
            for index, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    self._dump_lidar_tensor(f"{name}_{index:02d}", item, output_dir)

    def _dump_lidar_tensor(self, name: str, tensor: torch.Tensor, output_dir: Path) -> None:
        if tensor.ndim != 4:
            return
        # The LiDAR renderers are internal; the public release skips the debug previews.
        return


# ---------------------------------------------------------------------------
# Augmentors
# ---------------------------------------------------------------------------


class FilterMissingData(Augmentor):
    """Drop or reject samples whose required raw modalities are absent or empty."""

    def __init__(
        self,
        required_keys: Sequence[str],
        *,
        skip_missing: bool = True,
        stats_log_every_n_samples: int = 50,
    ) -> None:
        super().__init__(input_keys=[], output_keys=[])
        if not required_keys:
            raise ValueError("required_keys must not be empty")
        if stats_log_every_n_samples < 0:
            raise ValueError("stats_log_every_n_samples must be nonnegative")
        self.required_keys = tuple(required_keys)
        self.skip_missing = skip_missing
        self.stats_log_every_n_samples = stats_log_every_n_samples
        self.samples_seen = 0
        self.samples_skipped = 0

    def _maybe_log_stats(self) -> None:
        if self.stats_log_every_n_samples == 0 or self.samples_seen % self.stats_log_every_n_samples != 0:
            return
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker is not None else 0
        skip_percentage = 100.0 * self.samples_skipped / self.samples_seen
        log.info(
            f"FilterMissingData stats: worker={worker_id}, samples_seen={self.samples_seen}, "
            f"samples_skipped={self.samples_skipped}, skip_rate={skip_percentage:.2f}%, "
            f"required_keys={self.required_keys}",
            rank0_only=True,
        )

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        self.samples_seen += 1
        missing_keys = [
            key
            for key in self.required_keys
            if key not in data
            or data[key] is None
            or (isinstance(data[key], (bytes, bytearray, memoryview)) and len(data[key]) == 0)
        ]
        if not missing_keys:
            self._maybe_log_stats()
            return data

        self.samples_skipped += 1
        self._maybe_log_stats()
        message = (
            f"Missing or empty required data keys {missing_keys}; "
            f"sample_key={data.get('__key__')}, url={data.get('__url__')}"
        )
        if self.skip_missing:
            log.debug(f"FilterMissingData: skipping sample. {message}", rank0_only=False)
            return None
        raise ValueError(message)


class UnpackMetas(Augmentor):
    """Unpack a single ``metas`` JSON list into per-camera meta dicts.

    Used for the **transfer** MADS data where all camera metas are packed into
    a single ``metas`` key (a JSON list indexed by camera position).
    """

    def __init__(
        self,
        position_to_camera_mapping: dict[int, str],
        input_key: str = "metas",
        output_prefix: str = "metas_",
    ) -> None:
        super().__init__([], {})
        self.position_to_camera_mapping = position_to_camera_mapping
        self.input_key = input_key
        self.output_prefix = output_prefix

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        if self.input_key not in data:
            log.warning(
                f"UnpackMetas: input key {self.input_key} not found in data, has keys: {data.keys()}", rank0_only=False
            )
            return None

        metas = data.pop(self.input_key)
        for i, meta in enumerate(metas):
            camera_name = self.position_to_camera_mapping[i]
            data[f"{self.output_prefix}{camera_name}"] = meta
        return data


class WSMPreparationError(ValueError):
    """A WSM-only failure must stop training rather than silently filter samples."""


@attrs.frozen
class _VideoDecodePlan:
    num_frames: int
    channels: int
    decode: Callable[[], torch.Tensor]  # returns [T,C,H,W]
    wsm_presence: list[torch.Tensor] = attrs.field(factory=list)  # optional [G,T,LH,LW]


_VIEW_DECODE_VALIDATED: bool = False


class ExtractFramesAndCaptions(Augmentor):
    """Extract synchronized frames and captions from multiview video samples.

    Works for both "predict" (named keys) and "transfer" (indexed keys)
    dataset layouts — the caller controls the key mappings via config.
    """

    def __init__(
        self,
        camera_order: list[CameraKeyType] | tuple[CameraKeyType, ...],
        num_frames: int,
        resolution_hw: tuple[int, int],
        fps_downsample_factor: int,
        caption_probability: dict[str, float],
        camera_view_mapping: dict[CameraKeyType, int],
        camera_caption_key_mapping: dict[CameraKeyType, str],
        camera_video_key_mapping: dict[CameraKeyType, str],
        camera_control_key_mapping: Optional[dict[CameraKeyType, str]] = None,
        control_output_key: str = MULTIVIEW_CONTROL_KEY,
        control_optional: bool = False,
        add_view_prefix_to_caption: bool = False,
        camera_prefix_mapping: Optional[dict[CameraKeyType, str]] = None,
        use_two_pass_caption_format: bool = False,
        separate_view_text_tokenization: bool = False,
        camera_attribute_mapping: CameraAttributeMapping | None = None,
        single_caption_camera_name: Optional[CameraKeyType] = None,
        single_caption_probability: float = 1.0,
        full_video_caption_config: Optional[dict[str, dict[str, float]]] = None,
        randomize_caption_window_start: bool = False,
        num_cameras_to_keep: CameraCountSelection = None,
        camera_sampler: CameraSampler | None = None,
        passthrough_keys: Optional[list[str]] = None,
        camera_order_from_sample: bool = False,
        first_caption_paragraph_only: bool = False,
        per_view_caption_dropout_rate: float = 0.0,
        require_full_num_frames: bool = False,
        defer_camera_alignment: bool = False,
        minimum_num_frames: int | None = None,
        append_camera_role_to_caption: bool = False,
        caption_auxiliary_enabled: bool = False,
        wsm_loss_config: WSMMaskConfig | None = None,
    ) -> None:
        super().__init__([], {})
        self.camera_order = list(camera_order)
        self.caption_auxiliary_enabled: bool = caption_auxiliary_enabled
        if caption_auxiliary_enabled and not separate_view_text_tokenization:
            raise ValueError("Caption auxiliary supervision requires separate-view captions")
        self.num_frames = num_frames
        self.wsm_loss_config: WSMMaskConfig | None = wsm_loss_config
        self.first_caption_paragraph_only: bool = first_caption_paragraph_only
        self.require_full_num_frames: bool = require_full_num_frames
        self.minimum_num_frames: int | None = minimum_num_frames
        # 0 validates serial versus two-view decoding once per worker process.
        self.view_decode_workers: int = int(os.environ.get("COSMOS3_MULTIVIEW_VIEW_DECODE_WORKERS", "2"))
        if self.view_decode_workers < 0:
            raise ValueError("COSMOS3_MULTIVIEW_VIEW_DECODE_WORKERS must be nonnegative")
        if num_frames < 1:
            raise ValueError("num_frames must be positive")
        if minimum_num_frames is not None and not 1 <= minimum_num_frames <= num_frames:
            raise ValueError("minimum_num_frames must be positive and no larger than num_frames")
        # A joint formatter needs the spare decoded frames to align the first
        # camera frame with a LiDAR sweep before rounding to the 1 + 4k grid.
        self.defer_camera_alignment: bool = defer_camera_alignment
        self.expected_num_frames: int = num_frames if defer_camera_alignment else 1 + 4 * ((num_frames - 1) // 4)
        self.resolution_hw = resolution_hw
        self.fps_downsample_factor = fps_downsample_factor
        self.caption_probability = caption_probability
        self.camera_view_mapping = camera_view_mapping
        self.camera_caption_key_mapping = camera_caption_key_mapping
        self.camera_video_key_mapping = camera_video_key_mapping
        self.camera_control_key_mapping = camera_control_key_mapping
        self.control_output_key = control_output_key
        # VT2V rows carry a persisted control stream only for depth/seg; edge and blur
        # are derived from the packed RGB later, so those rows legitimately arrive with
        # no control media at all.
        self.control_optional = control_optional
        self.add_view_prefix_to_caption = add_view_prefix_to_caption
        self.append_camera_role_to_caption: bool = append_camera_role_to_caption
        self.camera_prefix_mapping = camera_prefix_mapping
        self.use_two_pass_caption_format: bool = use_two_pass_caption_format
        self.separate_view_text_tokenization: bool = separate_view_text_tokenization
        self.per_view_caption_dropout_rate: float = per_view_caption_dropout_rate
        self.camera_attribute_mapping = camera_attribute_mapping
        self.single_caption_camera_name = single_caption_camera_name
        self.single_caption_probability: float = single_caption_probability
        self.full_video_caption_config = full_video_caption_config
        self.randomize_caption_window_start = randomize_caption_window_start
        self.num_cameras_to_keep = num_cameras_to_keep
        if camera_sampler is not None and num_cameras_to_keep is not None:
            raise ValueError("Set either camera_sampler or num_cameras_to_keep, not both")
        validate_camera_count_selection(num_cameras_to_keep, max_cameras=len(self.camera_order))
        self.camera_sampler: CameraSampler | None = camera_sampler
        if self.camera_sampler is None and num_cameras_to_keep is not None:
            self.camera_sampler = RandomCameraSampler(
                self.camera_order,
                num_cameras_to_keep=num_cameras_to_keep,
                required_camera_name=(
                    self.single_caption_camera_name
                    if self.single_caption_camera_name is not None and self.single_caption_probability > 0.0
                    else None
                ),
            )
        if self.camera_sampler is not None:
            missing_sampler_cameras = set(self.camera_sampler.camera_names) - set(self.camera_order)
            if missing_sampler_cameras:
                raise ValueError(
                    f"camera_sampler requires cameras not present in camera_order: {sorted(missing_sampler_cameras)}"
                )
        # Keys to copy verbatim from the input sample into the output sample.
        self.passthrough_keys = list(passthrough_keys) if passthrough_keys else []
        # ``camera_order`` normally states what every sample must carry, and a sample
        # short of one of those cameras is a broken sample. A source reading each row's
        # own streams instead binds as many of these cameras as the row can fill, so
        # there the order is an upper bound and a sample legitimately arrives with fewer.
        self.camera_order_from_sample = camera_order_from_sample
        if camera_order_from_sample and single_caption_camera_name is not None:
            raise ValueError(
                "camera_order_from_sample cannot guarantee any particular camera is in a "
                "sample, so it cannot caption every sample from single_caption_camera_name."
            )

        if (
            self.add_view_prefix_to_caption
            and not self.separate_view_text_tokenization
            and self.camera_prefix_mapping is None
        ):
            raise ValueError("camera_prefix_mapping is required when add_view_prefix_to_caption is True")
        if (
            self.separate_view_text_tokenization
            and self.add_view_prefix_to_caption
            and self.camera_attribute_mapping is None
        ):
            raise ValueError("camera_attribute_mapping is required for sampled-rig caption prefixes")

        if set(self.camera_caption_key_mapping.keys()) != set(self.camera_video_key_mapping.keys()):
            raise ValueError(
                f"Mismatching keys {set(self.camera_caption_key_mapping.keys())} "
                f"!= {set(self.camera_video_key_mapping.keys())}"
            )
        if self.camera_control_key_mapping is not None:
            if set(self.camera_control_key_mapping.keys()) != set(self.camera_caption_key_mapping.keys()):
                raise ValueError(
                    f"Mismatching keys {set(self.camera_control_key_mapping.keys())} "
                    f"!= {set(self.camera_caption_key_mapping.keys())}"
                )
        for camera_name in self.camera_caption_key_mapping.keys():
            if camera_name not in self.camera_view_mapping:
                raise ValueError(f"Camera name {camera_name} not found in camera view mapping")
            if self.separate_view_text_tokenization and self.add_view_prefix_to_caption:
                assert self.camera_attribute_mapping is not None
                if camera_name not in self.camera_attribute_mapping:
                    raise ValueError(f"Camera name {camera_name} not found in camera attribute mapping")
        if self.single_caption_camera_name and self.single_caption_camera_name not in self.camera_order:
            raise ValueError(
                f"Single caption camera name {self.single_caption_camera_name} must appear in selected cameras"
            )
        if not 0.0 <= self.single_caption_probability <= 1.0:
            raise ValueError("single_caption_probability must be between 0 and 1")
        if self.single_caption_camera_name is None and self.single_caption_probability != 1.0:
            raise ValueError("single_caption_camera_name is required when single_caption_probability is not 1")
        validate_separate_view_text_tokenization(
            enabled=self.separate_view_text_tokenization,
            camera_order=self.camera_order,
            single_caption_camera_name=self.single_caption_camera_name,
            single_caption_probability=self.single_caption_probability,
            use_two_pass_caption_format=self.use_two_pass_caption_format,
            full_video_caption_config=self.full_video_caption_config,
            per_view_caption_dropout_rate=self.per_view_caption_dropout_rate,
            add_view_prefix_to_caption=self.add_view_prefix_to_caption,
            append_camera_role_to_caption=self.append_camera_role_to_caption,
        )

    def _sample_full_video_caption_chunk(self, data: dict[str, Any]) -> dict[str, Any] | None:
        if self.full_video_caption_config is None:
            return None

        available_options: list[tuple[str, float, dict[str, float]]] = []
        for caption_key, option in self.full_video_caption_config.items():
            if caption_key not in data or not isinstance(data[caption_key], dict):
                continue
            ratio = float(option.get("ratio", 1.0))
            if ratio > 0:
                available_options.append((caption_key, ratio, option))

        if not available_options:
            log.warning(
                f"ExtractFramesAndCaptions: none of the configured full-video caption keys "
                f"{list(self.full_video_caption_config.keys())} are present. "
                f"url: {data.get('__url__')}, key: {data.get('__key__')}",
                rank0_only=False,
            )
            return None

        caption_key = random.choices(
            [key for key, _, _ in available_options],
            weights=[ratio for _, ratio, _ in available_options],
            k=1,
        )[0]
        caption_option = next(option for key, _, option in available_options if key == caption_key)
        caption_dict = data[caption_key]

        try:
            chunks = json.loads(caption_dict["caption_structured"])
            stride = int(caption_option.get("min_stride", self.fps_downsample_factor))
            chunk_options: list[tuple[int, str, dict[str, Any], list[int]]] = []
            for index, (chunk_key, chunk) in enumerate(chunks.items()):
                if not isinstance(chunk, dict):
                    continue
                try:
                    start_frame = int(chunk["start_frame"])
                    end_frame = int(chunk["end_frame"])
                except (KeyError, TypeError, ValueError):
                    continue
                frame_indices = self._frame_indices_for_caption_range(
                    start_frame, end_frame, stride, align_to_tokenizer=not self.defer_camera_alignment
                )
                if frame_indices:
                    chunk_options.append((index, chunk_key, chunk, frame_indices))
            if not chunk_options:
                log.warning(
                    f"ExtractFramesAndCaptions: no usable full-video caption chunks for {caption_key}. "
                    f"url: {data.get('__url__')}, key: {data.get('__key__')}",
                    rank0_only=False,
                )
                return None
            chunk_index, sampled_chunk_key, sampled_chunk, frame_indices = random.choice(chunk_options)
            structured = json.loads(sampled_chunk["caption"])
        except Exception as e:
            log.warning(
                f"ExtractFramesAndCaptions: failed to decode full-video caption chunk for {caption_key}. "
                f"url: {data.get('__url__')}, key: {data.get('__key__')}, error: {e}",
                rank0_only=False,
            )
            return None

        return {
            "caption": json.dumps(structured),
            "caption_key": caption_key,
            "chunk_key": sampled_chunk_key,
            "chunk_index": chunk_index,
            "start_frame": int(sampled_chunk["start_frame"]),
            "end_frame": int(sampled_chunk["end_frame"]),
            "stride": stride,
            "frame_indices": frame_indices,
        }

    @staticmethod
    def _frame_indices_for_caption_range(
        start_frame: int,
        end_frame: int,
        stride: int,
        *,
        max_num_frames: int | None = None,
        randomize_start: bool = False,
        align_to_tokenizer: bool = True,
    ) -> list[int]:
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        if max_num_frames is not None and max_num_frames <= 0:
            raise ValueError(f"max_num_frames must be positive, got {max_num_frames}")
        start_frame = max(0, int(start_frame))
        end_frame = max(start_frame, int(end_frame))
        if end_frame <= start_frame:
            return []
        frame_indices = list(range(start_frame, end_frame, stride))
        capped_num_frames = min(len(frame_indices), max_num_frames or len(frame_indices))
        num_video_frames = 1 + 4 * ((capped_num_frames - 1) // 4) if align_to_tokenizer else capped_num_frames
        start_index = random.randint(0, len(frame_indices) - num_video_frames) if randomize_start else 0
        return frame_indices[start_index : start_index + num_video_frames]

    @staticmethod
    def _clamp_frame_indices_to_video_length(
        frame_indices: list[int], video_num_frames: int, *, align_to_tokenizer: bool = True
    ) -> list[int]:
        if video_num_frames <= 0:
            return []
        valid_frame_indices = [frame_index for frame_index in frame_indices if 0 <= frame_index < video_num_frames]
        if not valid_frame_indices:
            return []
        num_video_frames = (
            1 + 4 * ((len(valid_frame_indices) - 1) // 4) if align_to_tokenizer else len(valid_frame_indices)
        )
        return valid_frame_indices[:num_video_frames]

    @staticmethod
    def _fps_matches(lhs: float, rhs: float) -> bool:
        # Decoders can report nominally identical 30 FPS RGB/control videos as
        # 30.0 vs. 30.04 due to container timestamp jitter. Treat small drift
        # as equivalent while still catching genuinely misaligned streams.
        return abs(lhs - rhs) <= max(0.5, 0.02 * max(abs(lhs), abs(rhs)))

    def _sample_structured_caption_chunk(
        self,
        meta_dict: dict[str, Any],
        *,
        stride: int,
        preferred_chunk_key: str | None = None,
        preferred_start_frame: int | None = None,
    ) -> dict[str, Any] | None:
        """Sample a chunk from a per-camera ``caption_structured`` JSON caption.

        Expected schema mirrors ``TextTransformForVideoJsonCaption``:
        ``caption_structured`` is a JSON dict of chunks, each containing
        ``caption`` (itself a JSON string or dict), ``start_frame`` and
        ``end_frame``. A direct structured-caption dict is also accepted as a
        best-effort fallback, using ``t2w_windows`` only for frame boundaries.
        """
        caption_structured = _json_dict_or_none(meta_dict.get("caption_structured"))
        if caption_structured is None:
            return None

        chunk_options: list[tuple[int, str, dict[str, Any], list[int]]] = []
        saw_chunk_map = False
        for index, (chunk_key, chunk) in enumerate(caption_structured.items()):
            if not isinstance(chunk, dict):
                continue
            if "caption" not in chunk and "caption_json" not in chunk:
                continue
            saw_chunk_map = True
            try:
                start_frame = int(chunk["start_frame"])
                end_frame = int(chunk["end_frame"])
            except (KeyError, TypeError, ValueError):
                continue
            frame_indices = self._frame_indices_for_caption_range(
                start_frame,
                end_frame,
                stride,
                max_num_frames=self.num_frames,
                randomize_start=self.randomize_caption_window_start,
                align_to_tokenizer=not self.defer_camera_alignment,
            )
            if frame_indices and (not self.require_full_num_frames or len(frame_indices) == self.expected_num_frames):
                chunk_options.append((index, chunk_key, chunk, frame_indices))

        if chunk_options:
            if preferred_chunk_key is not None:
                preferred = [option for option in chunk_options if option[1] == preferred_chunk_key]
                if not preferred and preferred_start_frame is not None:
                    preferred = [
                        option for option in chunk_options if int(option[2]["start_frame"]) == preferred_start_frame
                    ]
                if not preferred:
                    return None
                index, chunk_key, chunk, frame_indices = preferred[0]
            else:
                index, chunk_key, chunk, frame_indices = random.choice(chunk_options)
            caption_payload = chunk.get("caption_json", chunk.get("caption", {}))
            return {
                "caption": _caption_payload_to_object(caption_payload),
                "chunk_key": chunk_key,
                "chunk_index": index,
                "start_frame": int(chunk["start_frame"]),
                "end_frame": int(chunk["end_frame"]),
                "stride": stride,
                "frame_indices": frame_indices,
            }

        if saw_chunk_map:
            return None

        # Fallback: ``caption_structured`` itself is the structured payload,
        # not a chunk map. Use a legacy t2w window, if present, for frame bounds.
        windows = meta_dict.get("t2w_windows")
        window_index = 0
        window = None
        if isinstance(windows, list) and windows:
            window_index = random.choice(list(range(len(windows))))
            window = windows[window_index]
        start_frame = int(window.get("start_frame", 0)) if isinstance(window, dict) else 0
        end_frame = (
            int(window.get("end_frame", start_frame + self.num_frames * stride))
            if isinstance(window, dict)
            else start_frame + self.num_frames * stride
        )
        frame_indices = self._frame_indices_for_caption_range(
            start_frame,
            end_frame,
            stride,
            max_num_frames=self.num_frames,
            randomize_start=self.randomize_caption_window_start,
            align_to_tokenizer=not self.defer_camera_alignment,
        )
        if not frame_indices or (self.require_full_num_frames and len(frame_indices) != self.expected_num_frames):
            return None
        return {
            "caption": caption_structured,
            "chunk_key": "caption_structured",
            "chunk_index": window_index,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "stride": stride,
            "frame_indices": frame_indices,
        }

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:  # noqa: C901
        """Extract synchronized frames and captions from all camera views."""

        extract_frames = self._prepare_frames
        if self.minimum_num_frames is not None:
            extract_frames = partial(extract_frames, minimum_num_frames=self.minimum_num_frames)
        if self.defer_camera_alignment:
            extract_frames = partial(extract_frames, align_to_tokenizer=False)
        chunk_index: int | None = None
        extracted_frame_ids: list[int] | None = None
        video_fps: float | None = None
        camera_source_fps: list[float] = []
        full_video_caption_chunk = self._sample_full_video_caption_chunk(data)
        if self.full_video_caption_config is not None and full_video_caption_chunk is None:
            return None
        frame_stride = (
            int(full_video_caption_chunk["stride"])
            if full_video_caption_chunk is not None
            else self.fps_downsample_factor
        )
        selected_frame_indices = (
            list(full_video_caption_chunk["frame_indices"]) if full_video_caption_chunk is not None else None
        )

        captions: list[Any] = []
        caption_auxiliary: list[dict[str, Any]] = []
        video_plans: list[_VideoDecodePlan] = []
        control_plans: list[_VideoDecodePlan] = []
        view_indices: list[int] = []
        view_indices_selection: list[int] = []
        camera_keys_selection: list[str] = []
        original_sizes: list[list[int]] = []

        structured_caption_key: str | None = None
        structured_caption_start_frame: int | None = None
        use_structured_caption = "caption_structured" in self.caption_probability
        camera_order = list(self.camera_order)
        if self.camera_order_from_sample:
            camera_order = [
                camera_name
                for camera_name in camera_order
                if data.get(self.camera_video_key_mapping[camera_name]) is not None
            ]
        if self.camera_sampler is not None:
            selected_camera_names = set(self.camera_sampler.sample())
            # Preserve canonical order so prompt and video view slots have stable identities.
            camera_order = [camera_name for camera_name in camera_order if camera_name in selected_camera_names]
        if not camera_order:
            # Only reachable under ``camera_order_from_sample``: otherwise the order is
            # fixed and non-empty, and the sampler draws at least one camera from it.
            _drop_sample(self, "no camera in camera_order carries video media", data)
            return None
        use_single_caption = (
            self.single_caption_camera_name is not None
            and self.single_caption_camera_name in camera_order
            and (
                self.single_caption_probability >= 1.0
                or (self.single_caption_probability > 0.0 and random.random() < self.single_caption_probability)
            )
        )

        extract_control = self.camera_control_key_mapping is not None
        if extract_control and self.control_optional:
            cameras_with_control = [
                camera_name
                for camera_name in camera_order
                if data.get(self.camera_control_key_mapping[camera_name]) is not None
            ]
            if cameras_with_control and len(cameras_with_control) != len(camera_order):
                _drop_sample(
                    self,
                    f"control media present for only {len(cameras_with_control)}/{len(camera_order)} cameras",
                    data,
                )
                return None
            extract_control = bool(cameras_with_control)

        for view_index, camera_name in enumerate(camera_order):
            video_key = self.camera_video_key_mapping[camera_name]
            if use_single_caption:
                assert self.single_caption_camera_name is not None
                meta_key = self.camera_caption_key_mapping[self.single_caption_camera_name]
            else:
                meta_key = self.camera_caption_key_mapping[camera_name]
            meta_dict = data.get(meta_key)
            if not isinstance(meta_dict, dict):
                _drop_sample(self, f"missing caption metadata {meta_key!r}", data)
                return None

            structured_caption_chunk = None
            window = None
            window_start_frame = None
            window_end_frame = None
            if full_video_caption_chunk is None and use_structured_caption:
                structured_caption_chunk = self._sample_structured_caption_chunk(
                    meta_dict,
                    stride=frame_stride,
                    preferred_chunk_key=structured_caption_key,
                    preferred_start_frame=structured_caption_start_frame,
                )
                if structured_caption_chunk is None:
                    log.warning(
                        f"ExtractFramesAndCaptions: missing usable caption_structured in {meta_key}. "
                        f"url: {data.get('__url__')}, key: {data.get('__key__')}",
                        rank0_only=False,
                    )
                    return None
                if structured_caption_key is None:
                    structured_caption_key = structured_caption_chunk["chunk_key"]
                    structured_caption_start_frame = int(structured_caption_chunk["start_frame"])
                    chunk_index = int(structured_caption_chunk["chunk_index"])
                    selected_frame_indices = list(structured_caption_chunk["frame_indices"])
            elif full_video_caption_chunk is None:
                t2w_windows = meta_dict.get("t2w_windows")
                if not isinstance(t2w_windows, list) or not t2w_windows:
                    _drop_sample(self, f"missing nonempty t2w_windows in {meta_key!r}", data)
                    return None
                if chunk_index is None:
                    chunk_index = random.choice(list(range(len(t2w_windows))))
                if chunk_index >= len(t2w_windows) or not isinstance(t2w_windows[chunk_index], dict):
                    _drop_sample(self, f"missing t2w window index {chunk_index} in {meta_key!r}", data)
                    return None
                window = t2w_windows[chunk_index]
                try:
                    window_start_frame = int(window["start_frame"])
                    if self.randomize_caption_window_start:
                        window_end_frame = int(window["end_frame"])
                except (KeyError, TypeError, ValueError):
                    _drop_sample(self, f"invalid frame range in t2w window index {chunk_index} in {meta_key!r}", data)
                    return None

            # --- caption ---
            caption_style = "caption_structured"
            if full_video_caption_chunk is not None:
                caption = ""
                if not use_single_caption or camera_name == self.single_caption_camera_name:
                    caption = full_video_caption_chunk["caption"]
            elif structured_caption_chunk is not None:
                caption = ""
                if not use_single_caption or camera_name == self.single_caption_camera_name:
                    caption = structured_caption_chunk["caption"]
            else:
                assert window is not None
                caption_style = random.choices(
                    list(self.caption_probability),
                    weights=list(self.caption_probability.values()),
                    k=1,
                )[0]
                caption = ""
                if not use_single_caption or camera_name == self.single_caption_camera_name:
                    caption = window.get(caption_style)
                    if not isinstance(caption, (str, dict)):
                        _drop_sample(self, f"missing caption field {caption_style!r} in {meta_key!r}", data)
                        return None

            assert isinstance(caption, (str, dict)), f"Caption is not a string or dict: {caption}"
            if self.first_caption_paragraph_only:
                if not isinstance(caption, str):
                    _drop_sample(self, "opening-paragraph captions require plain-text Tier-1 content", data)
                    return None
                caption = first_caption_paragraph(caption)
            if self.separate_view_text_tokenization and not _has_meaningful_caption_text(caption):
                _drop_sample(self, f"missing meaningful caption for camera={camera_name} in {meta_key!r}", data)
                return None
            captions.append(
                format_view_caption(
                    caption=caption,
                    camera_name=camera_name,
                    view_index=view_index,
                    # Separate-view captions receive one sampled-rig prefix after camera
                    # selection, replacing this legacy one-camera direction sentence.
                    add_view_prefix=self.add_view_prefix_to_caption and not self.separate_view_text_tokenization,
                    camera_prefixes=self.camera_prefix_mapping,
                    camera_attributes=self.camera_attribute_mapping,
                )
            )

            # --- frames ---
            if extracted_frame_ids is not None:
                frame_indices = list(extracted_frame_ids)
            elif selected_frame_indices is not None:
                frame_indices = list(selected_frame_indices)
            else:
                assert window is not None
                assert window_start_frame is not None
                if self.randomize_caption_window_start:
                    assert window_end_frame is not None
                    frame_indices = self._frame_indices_for_caption_range(
                        window_start_frame,
                        window_end_frame,
                        self.fps_downsample_factor,
                        max_num_frames=self.num_frames,
                        randomize_start=True,
                        align_to_tokenizer=not self.defer_camera_alignment,
                    )
                    if not frame_indices:
                        _drop_sample(self, f"empty frame range in t2w window index {chunk_index} in {meta_key!r}", data)
                        return None
                else:
                    num_frames = self.expected_num_frames if self.require_full_num_frames else self.num_frames
                    frame_end = window_start_frame + num_frames * self.fps_downsample_factor
                    frame_indices = list(range(window_start_frame, frame_end, self.fps_downsample_factor))
                # Legacy per-camera windows can have different start frames; anchor all views to the first one.
                selected_frame_indices = list(frame_indices)
            try:
                if self.require_full_num_frames and len(frame_indices) != self.expected_num_frames:
                    _drop_sample(self, f"caption window does not cover {self.expected_num_frames} frames", data)
                    return None
                video_plan, original_fps, original_hw = extract_frames(
                    data[video_key], frame_indices, self.resolution_hw
                )
                # Decoders may shorten frame_indices to the available media.
                # A fixed RGB rollout must still reject incomplete coverage.
                if self.require_full_num_frames and len(frame_indices) != self.expected_num_frames:
                    _drop_sample(self, f"video does not cover {self.expected_num_frames} frames", data)
                    return None
            except Exception as e:
                print(f"Failed to extract frames: {e} | __key__={data['__key__']} | __url__={data['__url__']}")
                return None
            expected_num_frames = len(frame_indices)
            assert video_plan.num_frames == expected_num_frames
            video_plans.append(video_plan)

            # consistency checks
            if extracted_frame_ids is None:
                extracted_frame_ids = frame_indices
            elif (
                self.defer_camera_alignment
                and not self.require_full_num_frames
                and frame_indices
                and extracted_frame_ids[: len(frame_indices)] == frame_indices
            ):
                # Decoders may differ at the tail. Keep a common prefix before
                # joint sensor alignment; frame offsets and interior gaps still fail.
                extracted_frame_ids = frame_indices
            elif frame_indices != extracted_frame_ids:
                _drop_sample(
                    self,
                    f"extracted frame IDs do not match across cameras: {extracted_frame_ids} vs {frame_indices}",
                    data,
                )
                return None

            if video_fps is None:
                video_fps = original_fps
            elif not self._fps_matches(video_fps, original_fps):
                _drop_sample(self, f"video FPS does not match across cameras: {video_fps} vs {original_fps}", data)
                return None
            if self.caption_auxiliary_enabled:
                caption_window_start = window_start_frame
                if caption_window_start is None:
                    caption_chunk = structured_caption_chunk or full_video_caption_chunk or {}
                    caption_window_start = int(caption_chunk.get("start_frame", frame_indices[0]))
                caption_auxiliary.append(
                    dict(
                        camera=camera_name,
                        caption_field=caption_style,
                        caption=caption,
                        time_offset_s=(frame_indices[0] - caption_window_start) / original_fps,
                        source_frame_start=frame_indices[0],
                        source_fps=original_fps,
                        original_hw=list(original_hw),
                        target_hw=list(self.resolution_hw),
                    )
                )
            original_sizes.append(list(original_hw))
            if SOURCE_GEOMETRY_KEY in data:
                camera_source_fps.append(original_fps)

            # --- optional control frames ---
            if extract_control:
                control_key = self.camera_control_key_mapping[camera_name]
                control_frame_indices = list(frame_indices)
                try:
                    control_plan, control_fps, _ = extract_frames(
                        data[control_key],
                        control_frame_indices,
                        self.resolution_hw,
                        **({"wsm_loss_config": self.wsm_loss_config} if self.wsm_loss_config is not None else {}),
                    )
                except WSMPreparationError:
                    raise
                except Exception as e:
                    print(
                        f"Failed to extract control frames: {e} | __key__={data['__key__']} | __url__={data['__url__']}"
                    )
                    return None
                if (
                    self.defer_camera_alignment
                    and not self.require_full_num_frames
                    and control_frame_indices
                    and frame_indices[: len(control_frame_indices)] == control_frame_indices
                ):
                    extracted_frame_ids = control_frame_indices
                    expected_num_frames = len(control_frame_indices)
                elif control_frame_indices != frame_indices:
                    log.warning(
                        f"Control frame range does not cover RGB frame range for camera={camera_name}, "
                        f"video_key={video_key}, control_key={control_key}, sample_key={data.get('__key__')}, "
                        f"url={data.get('__url__')}",
                        rank0_only=False,
                    )
                    return None
                if control_plan.num_frames != expected_num_frames:
                    _drop_sample(
                        self, f"expected {expected_num_frames} control frames, got {control_plan.num_frames}", data
                    )
                    return None
                if not self._fps_matches(control_fps, original_fps):
                    _drop_sample(
                        self,
                        f"Control FPS {control_fps} does not match video FPS {original_fps} "
                        f"for camera={camera_name}, video_key={video_key}, control_key={control_key}, "
                        f"sample_key={data.get('__key__')}, url={data.get('__url__')}",
                        data,
                    )
                    return None
                # A gray depth clip decodes to one channel, which single-view VT2V widens to
                # three before the model sees it (``_normalize_depth_frames``). Do the same
                # here: the per-camera VAE encodes 3-channel pixels, and the frame-alignment
                # check downstream compares T,H,W only, so a 1-channel control would
                # otherwise reach the tokenizer unnoticed. Staying in uint8 rather than
                # decoding float32 and scaling is deliberate -- that VAE requires uint8
                # pixels, so a deeper source is quantized to 8 bits either way.
                control_channels = control_plan.channels
                if control_channels not in (1, 3):
                    _drop_sample(
                        self,
                        f"control video for camera={camera_name} decoded {control_channels} channels, "
                        "expected one or three",
                        data,
                    )
                    return None
                control_plans.append(control_plan)

            view_indices.extend([self.camera_view_mapping[camera_name]] * expected_num_frames)
            view_indices_selection.append(self.camera_view_mapping[camera_name])
            camera_keys_selection.append(camera_name)

        # All caption/RNG decisions and progressive frame-window clamping above stay serial.
        # Each task owns one view, including its optional control, with independent readers.
        if len({plan.channels for plan in video_plans}) != 1:
            # torch.cat over the views used to refuse this outside the decode-error handler; keep failing the job.
            raise ValueError(f"views decode to different channel counts: {[plan.channels for plan in video_plans]}")
        # Frames each view contributes: all it decoded, or the common prefix once camera alignment is deferred.
        if self.defer_camera_alignment:
            assert extracted_frame_ids is not None
            frames_per_view = [min(plan.num_frames, len(extracted_frame_ids)) for plan in video_plans]
        else:
            frames_per_view = [plan.num_frames for plan in video_plans]
        offsets = [0, *itertools.accumulate(frames_per_view)]
        try:
            video_clip, control_clip = self._decode_views(video_plans, control_plans, offsets)  # [sum(T),C,H,W]
        except WSMPreparationError:
            raise
        except Exception as error:
            _drop_sample(self, f"video decode failed: {error}", data)
            return None
        global _VIEW_DECODE_VALIDATED
        if self.view_decode_workers == 0 and not _VIEW_DECODE_VALIDATED:
            # Validate outside the decode-error handler: a mismatch must fail the job, not drop a row.
            for index, video_plan in enumerate(video_plans):
                start, stop = offsets[index], offsets[index + 1]
                reference = video_plan.decode()[: stop - start]  # [T,C,H,W]
                if not torch.equal(video_clip[start:stop], reference):
                    raise AssertionError(f"Parallel RGB decode mismatch: sample={data['__key__']} view={index}")
                del reference
                if control_clip is not None:
                    reference = control_plans[index].decode()[: stop - start]  # [T,C,H,W]
                    if reference.shape[1] == 1:
                        reference = reference.expand(-1, 3, -1, -1)  # [T,3,H,W]
                    if not torch.equal(control_clip[start:stop], reference):
                        raise AssertionError(f"Parallel control decode mismatch: sample={data['__key__']} view={index}")
                    del reference
            _VIEW_DECODE_VALIDATED = True
            log.info(
                f"[MultiviewDecodeValidation] PASS pid={os.getpid()} sample={data['__key__']} views={len(video_plans)} "
                f"controls={len(control_plans)} exact=True",
                rank0_only=False,
            )
        if self.defer_camera_alignment:
            assert extracted_frame_ids is not None
            common_frames = len(extracted_frame_ids)
            view_indices = [view for view in view_indices_selection for _ in range(common_frames)]

        # Determine front-cam position in the sample
        front_cam_view_idx_sample_position = torch.tensor(
            camera_order.index(self.single_caption_camera_name)
            if self.single_caption_camera_name and self.single_caption_camera_name in camera_order
            else -1,
            dtype=torch.int64,
        )
        if (
            use_single_caption
            and int(front_cam_view_idx_sample_position.item()) >= 0
            and not self.add_view_prefix_to_caption
        ):
            captions = [captions[int(front_cam_view_idx_sample_position.item())]]

        # Drop only validated description bodies, independently for the sampled views.
        # Formatting below still adds the same rig/camera headers. Sample-level CFG
        # dropout remains a separate decision in the downstream text tokenizer.
        if self.per_view_caption_dropout_rate > 0:
            captions = ["" if random.random() < self.per_view_caption_dropout_rate else caption for caption in captions]

        # Legacy training serializes the ordered views into one prompt. Separate-view
        # tokenization intentionally keeps the list so the tokenizer can emit one ragged
        # tensor per local camera view. The list order matches the camera-major video layout.
        ai_caption = (
            format_separate_view_captions(
                captions,
                camera_names=camera_order,
                add_camera_rig_prefix=self.add_view_prefix_to_caption,
                camera_attributes=self.camera_attribute_mapping,
                append_camera_role_to_caption=self.append_camera_role_to_caption,
                camera_prefixes=self.camera_prefix_mapping,
            )
            if self.separate_view_text_tokenization
            else format_multiview_caption(
                captions,
                use_two_pass_format=self.use_two_pass_caption_format,
            )
        )

        assert video_fps is not None
        # Striding frame indices does not require an integer output FPS.
        # Preserve fractional rates, including stereo-DROID's roughly 14.2 FPS.
        fps = video_fps / frame_stride

        target_h, target_w = self.resolution_hw
        sample: dict[str, Any] = {
            "__key__": data["__key__"],
            "__url__": data["__url__"],
            "video": rearrange(video_clip, "t c h w -> c t h w"),  # contiguous: the clip is stored [C,T,H,W]
            "ai_caption": ai_caption,
            "view_indices": torch.tensor(view_indices, dtype=torch.int64),
            "fps": torch.tensor(fps, dtype=torch.float64),
            "conditioning_fps": torch.tensor(fps, dtype=torch.float32),
            "chunk_index": torch.tensor(-1 if chunk_index is None else chunk_index, dtype=torch.int64),
            "frame_indices": torch.tensor(extracted_frame_ids, dtype=torch.int64),
            "num_video_frames_per_view": torch.tensor(len(extracted_frame_ids), dtype=torch.int64),
            "view_indices_selection": torch.tensor(view_indices_selection, dtype=torch.int64),
            "camera_keys_selection": camera_keys_selection,
            "sample_n_views": torch.tensor(len(camera_keys_selection), dtype=torch.int64),
            "padding_mask": torch.zeros((1, *self.resolution_hw), dtype=torch.float32),
            "image_size": torch.tensor([target_h, target_w, target_h, target_w], dtype=torch.float),
            "ref_cam_view_idx_sample_position": torch.tensor(-1, dtype=torch.int64),
            "front_cam_view_idx_sample_position": front_cam_view_idx_sample_position,
            "original_hw": torch.tensor(original_sizes, dtype=torch.int64),
        }
        if self.caption_auxiliary_enabled:
            if not isinstance(ai_caption, list) or len(ai_caption) != len(caption_auxiliary):
                raise ValueError("Caption auxiliary requires one caption for every camera")
            for view, caption_text in zip(caption_auxiliary, ai_caption, strict=True):
                view["caption"] = caption_text
            sample["caption_auxiliary"] = json.dumps(dict(sample_id=str(data["__key__"]), views=caption_auxiliary))
        if extract_control:
            assert control_clip is not None  # extract_control implies a control plan per view
            sample[self.control_output_key] = rearrange(control_clip, "t c h w -> c t h w")
        if self.wsm_loss_config is not None:
            if not extract_control or any(len(plan.wsm_presence) != 1 for plan in control_plans):
                raise ValueError("Native WSM masks were requested but aligned controls are missing")
            sample[SPATIAL_PRESENCE_KEY] = torch.cat(
                [plan.wsm_presence[0][:, : len(extracted_frame_ids)] for plan in control_plans], dim=1
            )  # [G,V*T,LH,LW]
            sample[WSM_FRAME_IDS_KEY] = sample["frame_indices"].clone()  # [T]
        if full_video_caption_chunk is not None:
            sample["sampled_caption_style"] = full_video_caption_chunk["caption_key"]
            sample["sampled_chunk_key"] = full_video_caption_chunk["chunk_key"]
        if SOURCE_GEOMETRY_KEY in data:
            sample[SOURCE_FPS_KEY] = camera_source_fps
        # Pass through any configured keys verbatim.
        for pk in self.passthrough_keys:
            if pk in data:
                sample[pk] = data[pk]
        return sample

    @staticmethod
    def _extract_frames(
        video: bytes,
        frame_indices: list[int],
        resolution_hw: tuple[int, int],
        *,
        align_to_tokenizer: bool = True,
        minimum_num_frames: int | None = None,
    ) -> tuple[torch.Tensor, float, tuple[int, int]]:  # frames: [T,C,H,W]
        plan, fps, original_hw = ExtractFramesAndCaptions._prepare_frames(
            video,
            frame_indices,
            resolution_hw,
            align_to_tokenizer=align_to_tokenizer,
            minimum_num_frames=minimum_num_frames,
        )
        return plan.decode(), fps, original_hw  # frames: [T,C,H,W]

    def _decode_views(
        self, video_plans: list[_VideoDecodePlan], control_plans: list[_VideoDecodePlan], offsets: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:  # each [sum(T),C,H,W]
        """Decode view ``i`` straight into frames ``offsets[i]:offsets[i+1]`` of one preallocated clip.

        Same result as ``torch.cat`` over the views, without holding every view next to the concatenation. The clip is
        stored as [C,sum(T),H,W] and returned as a [sum(T),C,H,W] view, so the sample's ``c t h w`` video is contiguous
        and collating it needs no copy.
        """

        def allocate(channels: int) -> torch.Tensor:  # [sum(T),C,H,W] view of [C,sum(T),H,W] storage
            return torch.empty((channels, offsets[-1], *self.resolution_hw), dtype=torch.uint8).permute(1, 0, 2, 3)

        video = allocate(video_plans[0].channels)
        control = allocate(3) if control_plans else None  # a one-channel control broadcasts to three

        def decode_view(index: int) -> None:
            start, stop = offsets[index], offsets[index + 1]
            video[start:stop] = video_plans[index].decode()[: stop - start]
            if control is not None:
                control[start:stop] = control_plans[index].decode()[: stop - start]

        if self.view_decode_workers == 1:
            for index in range(len(video_plans)):
                decode_view(index)
        else:
            with ThreadPoolExecutor(max_workers=self.view_decode_workers or 2) as executor:
                list(executor.map(decode_view, range(len(video_plans))))
        return video, control

    @staticmethod
    def _prepare_frames(
        video: bytes,
        frame_indices: list[int],
        resolution_hw: tuple[int, int],
        *,
        align_to_tokenizer: bool = True,
        minimum_num_frames: int | None = None,
        wsm_loss_config: WSMMaskConfig | None = None,
    ) -> tuple[_VideoDecodePlan, float, tuple[int, int]]:
        """Plan frame selection and resizing without decoding the full clip.

        ``frame_indices`` is updated in place to the valid prefix used for
        decoding. Joint windows defer VAE alignment until sensor alignment.
        """
        video_reader = TorchCodecVideoReader(video, num_threads=4)
        clamped_frame_indices = ExtractFramesAndCaptions._clamp_frame_indices_to_video_length(
            frame_indices,
            video_reader.metadata.num_frames,
            align_to_tokenizer=align_to_tokenizer,
        )
        if not clamped_frame_indices:
            raise ValueError(f"No valid frames to extract from video with {video_reader.metadata.num_frames} frames.")
        # Exact joint windows already reject this sample downstream. Check the
        # same necessary bound before decoding hundreds of frames across views.
        # Keep all available slack for the later RGB/LiDAR start alignment.
        if minimum_num_frames is not None and len(clamped_frame_indices) < minimum_num_frames:
            raise ValueError(
                f"Video window has {len(clamped_frame_indices)} frames; at least {minimum_num_frames} are required."
            )
        frame_indices[:] = clamped_frame_indices
        fps = video_reader.metadata.average_fps
        # Probe one frame for source geometry, without materializing the full-resolution clip.
        first_frame = video_reader.get_frames_tchw_uint8([0])  # [1,C,H,W]
        original_h, original_w = first_frame.shape[-2:]
        channels = first_frame.shape[1]
        if wsm_loss_config is not None and channels != 3:
            raise WSMPreparationError(f"Native WSM masks require RGB controls; got {channels} channels")
        del first_frame, video_reader
        target_h, target_w = resolution_hw
        scale = max(target_h / original_h, target_w / original_w)
        resize_hw = (math.ceil(original_h * scale), math.ceil(original_w * scale))
        # Snapshot the indices: later camera/control metadata may shorten the shared window.
        decode_indices = list(frame_indices)
        presence: list[torch.Tensor] = []  # [G,T,LH,LW] after decoding

        def decode() -> torch.Tensor:  # returns [T,C,target_h,target_w]
            if resize_hw == (original_h, original_w):
                reader = TorchCodecVideoReader(video, num_threads=4)
            else:
                reader = TorchCodecVideoReader(video, resize_size=resize_hw, num_threads=4)
            frames = reader.get_frames_tchw_uint8(decode_indices)  # [T,C,resize_h,resize_w]
            if len(frames) != len(decode_indices) or frames.shape[1] != channels:
                raise ValueError("Decoded video shape does not match the planned frame/channel count")
            if wsm_loss_config is not None and not presence:
                # Preserve the original FFmpeg-resized model inputs. A separate bounded
                # native read classifies colors before resampling erases tiny targets.
                # Already-native frames need no second decode. Cache only masks so
                # first-sample decoder validation still checks fresh model pixels.
                try:
                    native_reader = (
                        None if resize_hw == (original_h, original_w) else TorchCodecVideoReader(video, num_threads=4)
                    )
                    chunks: list[torch.Tensor] = []
                    for start in range(0, len(decode_indices), 16):
                        native = (
                            frames[start : start + 16]
                            if native_reader is None
                            else native_reader.get_frames_tchw_uint8(decode_indices[start : start + 16])
                        )  # [T,3,H,W]
                        chunks.append(
                            native_wsm_presence(native, resize_hw, resolution_hw, wsm_loss_config)
                        )  # [G,T,LH,LW]
                    presence[:] = [torch.cat(chunks, dim=1)]  # list[[G,T,LH,LW]]
                except Exception as error:
                    raise WSMPreparationError(f"Native WSM mask preparation failed: {error}") from error
            return torchvision_F.center_crop(frames, [target_h, target_w])  # [T,C,target_h,target_w]

        return (
            _VideoDecodePlan(len(decode_indices), channels, decode, presence),
            fps,
            (original_h, original_w),
        )


class AlignWSMPresence(Augmentor):
    """Apply the formatter's actual RGB frame selection to native masks."""

    def __init__(self) -> None:
        super().__init__([], {})

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        source = data.pop(WSM_FRAME_IDS_KEY)  # [T_source]
        selected = data["frame_indices"]  # [T_final]
        positions = torch.searchsorted(source, selected)  # [T_final]
        if (positions >= source.numel()).any() or not torch.equal(source[positions], selected):
            raise ValueError("WSM masks do not cover the formatter's RGB frame selection")
        presence = data[SPATIAL_PRESENCE_KEY]  # [G,V*T_source,LH,LW]
        groups, total, height, width = presence.shape
        views = data["view_indices_selection"].numel()
        if total != views * source.numel():
            raise ValueError("WSM mask camera ownership mismatch")
        data[SPATIAL_PRESENCE_KEY] = (
            presence.reshape(groups, views, source.numel(), height, width)
            .index_select(2, positions)
            .reshape(groups, views * selected.numel(), height, width)
        )  # [G,V*T_final,LH,LW]
        return data


def _drop_sample(augmentor: Augmentor, reason: str, data: dict[str, Any]) -> None:
    """Log why *augmentor* is dropping a sample, including its provenance."""
    log.warning(
        f"{type(augmentor).__name__}: {reason}; sample_key={data.get('__key__')}, url={data.get('__url__')}",
        rank0_only=False,
    )


class _ExtractRangeVideo(Augmentor):
    """Decode one MADS nested rangemap tar over the sampled source-frame interval.

    Reads the interval from ``frame_indices`` and writes ``{prefix}_range`` plus
    the source-frame IDs actually found as ``{prefix}_frame_indices``; a clip
    that ends early yields fewer frames than were requested.

    Both tokenizer versions start from the same 3-channel metric prepare, and
    range and intensity stay metric until the shared ``metric_lidar_to_network``
    step inside encode. Azimuth layout comes from ``range_projection``.
    """

    def __init__(
        self,
        *,
        source_key: str,
        prefix: str,
        with_intensity: bool,
        tokenizer_v1: bool = False,
        range_projection: LidarRangeProjectionConfig | None = None,
    ) -> None:
        super().__init__(input_keys=[], output_keys=[])
        self.source_key = source_key
        self.prefix = prefix
        self.with_intensity = with_intensity
        self.tokenizer_v1 = tokenizer_v1
        self.range_projection = range_projection or transfer_range_projection(tokenizer_v1=tokenizer_v1)

    @staticmethod
    def _expected_clip_key(data: dict[str, Any]) -> str | tuple[str, ...]:
        sample_key = str(data["__key__"])
        compat_clip_key = str(data.get(RANGEMAP_COMPAT_CLIP_KEY) or "")
        if not compat_clip_key or compat_clip_key == sample_key:
            return sample_key
        return (sample_key, compat_clip_key)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        raw_tar = data.pop(self.source_key, None)
        frame_indices = data.get("frame_indices")
        if not isinstance(raw_tar, bytes):
            _drop_sample(self, f"missing bytes key {self.source_key!r}", data)
            return None
        if not isinstance(frame_indices, torch.Tensor) or frame_indices.numel() == 0:
            _drop_sample(self, "missing nonempty frame_indices", data)
            return None
        try:
            range_video, sweep_ids = load_prepared_lidar_video_3ch(
                raw_tar,
                min_source_frame_id=int(frame_indices[0].item()),
                max_source_frame_id=int(frame_indices[-1].item()),
                expected_clip_key=self._expected_clip_key(data),
                range_projection=self.range_projection,
                with_intensity=self.with_intensity,
            )
            intensity = range_video[1:2] if self.with_intensity else None
        except Exception as error:
            _drop_sample(self, f"decode failed ({error})", data)
            return None
        data[f"{self.prefix}_range"] = range_video
        data[f"{self.prefix}_frame_indices"] = torch.tensor(sweep_ids, dtype=torch.int64)
        if intensity is not None:
            data[f"{self.prefix}_intensity"] = intensity
        return data


class ExtractLidarRange(_ExtractRangeVideo):
    """Decode the LiDAR rangemap tar into ``lidar_range`` and ``lidar_intensity``."""

    def __init__(
        self,
        lidar_key: str = LIDAR_RANGEMAP_KEY,
        *,
        tokenizer_v1: bool = False,
        range_projection: LidarRangeProjectionConfig | None = None,
    ) -> None:
        super().__init__(
            source_key=lidar_key,
            prefix="lidar",
            with_intensity=True,
            tokenizer_v1=tokenizer_v1,
            range_projection=range_projection,
        )


class ExtractLidarTokenizerClip(Augmentor):
    """Decode a MADS rangemap tar for 3-channel LiDAR tokenizer training.

    The shared preprocessor keeps the native ``128×3600`` grid as metric range,
    unit intensity, and mask. Training selects a contiguous random window of
    source sweeps; validation uses the centered window. Frame zero is prepended,
    producing ``[3, num_source_frames + 1, 128, 3600]``.
    """

    def __init__(
        self,
        *,
        num_source_frames: int,
        is_train: bool = True,
        lidar_key: str = LIDAR_RANGEMAP_KEY,
        range_projection: LidarRangeProjectionConfig | None = None,
    ) -> None:
        super().__init__(input_keys=[], output_keys=[])
        if num_source_frames < 1:
            raise ValueError(f"num_source_frames must be positive, got {num_source_frames}")
        self.num_source_frames = int(num_source_frames)
        self.is_train = bool(is_train)
        self.lidar_key = lidar_key
        self.range_projection = range_projection or LidarRangeProjectionConfig()

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        raw_tar = data.get(self.lidar_key)
        if not isinstance(raw_tar, bytes):
            _drop_sample(self, f"missing bytes key {self.lidar_key!r}", data)
            return None
        try:
            sweep_ids = list_rangemap_sweep_ids(raw_tar)
            if not sweep_ids:
                raise ValueError("rangemap tar contains no sweeps")
            if len(sweep_ids) > self.num_source_frames:
                max_start = len(sweep_ids) - self.num_source_frames
                start = random.randint(0, max_start) if self.is_train else max_start // 2
                selected_ids = sweep_ids[start : start + self.num_source_frames]
            else:
                selected_ids = sweep_ids
            video, frame_ids = load_prepared_lidar_video_3ch(
                raw_tar,
                min_source_frame_id=selected_ids[0],
                max_source_frame_id=selected_ids[-1],
                expected_clip_key=_ExtractRangeVideo._expected_clip_key(data),
                max_frames_per_chunk=self.num_source_frames,
                prepend_first_frame=True,
                range_projection=self.range_projection,
            )
        except Exception as error:
            _drop_sample(self, f"decode failed ({error})", data)
            return None

        video, frame_ids = enforce_tokenizer_clip_length(video, frame_ids, num_source_frames=self.num_source_frames)

        semantic_video = crop_range_video_width(video, semantic_width=self.range_projection.semantic_width)
        output = {
            "__key__": str(data["__key__"]),
            "video": video,
            "target": semantic_video[:2].contiguous(),
            "valid_mask": semantic_video[2:3].contiguous(),
            "frame_ids": torch.tensor(frame_ids, dtype=torch.int64),
        }
        if "__url__" in data:
            # The shared WebDataset pipeline resolves TarSample provenance
            # after augmentation, so preserve the object until update_url().
            output["__url__"] = data["__url__"]
        return output


class NormalizeNestedRadarKeys(Augmentor):
    """Undo WebDataset's slash-to-underscore flattening of the radar storage key."""

    def __init__(self) -> None:
        super().__init__(input_keys=[], output_keys=[])

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        flattened_key = RADAR_BEV_STORAGE_KEY.replace("/", "_")
        if flattened_key in data:
            data[RADAR_BEV_KEY] = data.pop(flattened_key)
        return data


def _normalize_modality_weights(
    modalities: tuple[RadarModality, ...],
    weights: tuple[float, ...] | None,
) -> tuple[float, ...]:
    """Return sampling probabilities for ``modalities``, defaulting to uniform."""
    if weights is None:
        return tuple(1.0 / len(modalities) for _ in modalities)
    if len(weights) != len(modalities):
        raise ValueError(f"modality_weights must have {len(modalities)} entries, got {len(weights)}")
    # NaN compares false against every bound, so it would pass a bare ``< 0``
    # guard and reach the samplers as a distribution that silently collapses
    # onto one modality.
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError(f"modality_weights must be finite and nonnegative, got {weights}")
    total = sum(weights)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"modality_weights must sum to a positive finite value, got {weights}")
    return tuple(weight / total for weight in weights)


def radar_clip_drive(sample_key: str) -> str:
    """Drive UUID of a MADS clip key ``<drive_uuid>_<start_us>_<end_us>`` (any partition)."""
    return sample_key.rsplit("_", 2)[0]


class ExcludeRadarDrives(Augmentor):
    """Drop every clip whose drive (clip-key prefix) is in ``drives``, before anything is decoded.

    Radar tokenizer training only. Placed first in the chain, so an excluded clip costs only
    the read of its tar member: no augmentor has opened it yet. The drive, not the shard or
    the partition, is the unit, because held-out clips share shards with training clips and one
    drive can appear in both the 10 s and the 20 s partitions.
    """

    def __init__(self, drives: frozenset[str], *, stats_log_every_n_samples: int = 1000) -> None:
        super().__init__(input_keys=[], output_keys=[])
        if not drives:
            raise ValueError("drives must not be empty; leave the filter off instead")
        if stats_log_every_n_samples < 0:
            raise ValueError("stats_log_every_n_samples must be nonnegative")
        self.drives = frozenset(drives)
        self.stats_log_every_n_samples = stats_log_every_n_samples
        self.samples_seen = 0
        self.samples_dropped = 0

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        self.samples_seen += 1
        drop = radar_clip_drive(str(data["__key__"])) in self.drives
        self.samples_dropped += int(drop)
        if self.stats_log_every_n_samples and self.samples_seen % self.stats_log_every_n_samples == 0:
            worker = torch.utils.data.get_worker_info()
            log.info(
                f"ExcludeRadarDrives stats: worker={worker.id if worker is not None else 0}, "
                f"samples_seen={self.samples_seen}, samples_dropped={self.samples_dropped}, "
                f"excluded_drives={len(self.drives)}",
                rank0_only=False,
            )
        return None if drop else data


class ExtractRadarTokenizerClip(Augmentor):
    """Decode one streamed MADS radar tar for tokenizer training."""

    def __init__(
        self,
        *,
        num_source_frames: int,
        prepend_first_frame: bool = True,
        is_train: bool = True,
        modalities: tuple[RadarModality, ...] = ("radar", "map"),
        modality_weights: tuple[float, ...] | None = None,
        radar_key: str = RADAR_BEV_KEY,
    ) -> None:
        super().__init__(input_keys=[], output_keys=[])
        if num_source_frames < 1:
            raise ValueError(f"num_source_frames must be positive, got {num_source_frames}")
        if not modalities:
            raise ValueError("modalities must contain at least one of radar/map")
        self.num_source_frames = int(num_source_frames)
        self.prepend_first_frame: bool = bool(prepend_first_frame)
        self.is_train = bool(is_train)
        self.modalities = tuple(modalities)
        self.modality_weights = None if modality_weights is None else tuple(float(w) for w in modality_weights)
        self._sampling_weights = _normalize_modality_weights(self.modalities, self.modality_weights)
        self.radar_key = radar_key

    def _deterministic_modality(self, sample_key: str) -> RadarModality:
        """Pick a modality from the sample key so validation is reproducible.

        Hashing to a fraction rather than an index keeps the validation mix at
        the configured ratio instead of spreading modalities uniformly.
        """
        digest = int.from_bytes(hashlib.blake2b(sample_key.encode(), digest_size=8).digest(), byteorder="big")
        fraction = digest / float(1 << 64)
        cumulative = 0.0
        for modality, weight in zip(self.modalities, self._sampling_weights, strict=True):
            cumulative += weight
            if fraction < cumulative:
                return modality
        return self.modalities[-1]

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        raw_tar = data.get(self.radar_key)
        # bytes: the whole clip TAR; RangedClipTar: range reads of only the members decoded below (same bytes).
        if not isinstance(raw_tar, (bytes, RangedClipTar)):
            _drop_sample(self, f"missing bytes key {self.radar_key!r}", data)
            return None
        try:
            n_scans = count_radar_scans(raw_tar)
            if n_scans < 1:
                raise ValueError("radar tar contains no scans")
            max_start = max(0, n_scans - self.num_source_frames)
            start_index = random.randint(0, max_start) if self.is_train and max_start else max_start // 2
            if self.is_train:
                modality = random.choices(self.modalities, weights=self._sampling_weights, k=1)[0]
            else:
                modality = self._deterministic_modality(str(data["__key__"]))
            video, frame_ids, doppler_ambiguity = load_prepared_radar_video(
                raw_tar,
                modality=modality,
                num_source_frames=self.num_source_frames,
                start_index=start_index,
                prepend=self.prepend_first_frame,
            )
        except RadarAssetReadError:
            raise  # an object-store read failure fails the run, as the whole-clip read in the Lance row builder does
        except Exception as error:
            _drop_sample(self, f"decode failed ({error})", data)
            return None

        output = {
            "__key__": f"{data['__key__']}:{modality}",
            "video": video,
            "target": video[:RADAR_MASK].contiguous(),
            "valid_mask": video[RADAR_MASK : RADAR_MASK + 1].contiguous(),
            "frame_ids": torch.tensor(frame_ids, dtype=torch.int64),
            "doppler_ambiguity": doppler_ambiguity,
            "modality": modality,
        }
        if "__url__" in data:
            output["__url__"] = data["__url__"]
        return output


class ExtractHdmapRange(_ExtractRangeVideo):
    """Decode the HD-map rangemap tar into ``hdmap_range``.

    HD-map tars have no return intensity. The shared 3-channel prepare gives
    every occupied ray unit intensity and leaves range metric until encode.
    """

    def __init__(
        self,
        hdmap_key: str = HDMAP_RANGEMAP_KEY,
        *,
        tokenizer_v1: bool = False,
        range_projection: LidarRangeProjectionConfig | None = None,
    ) -> None:
        super().__init__(
            source_key=hdmap_key,
            prefix="hdmap",
            with_intensity=False,
            tokenizer_v1=tokenizer_v1,
            range_projection=range_projection,
        )


class UseHdmapSweepsAsLidarClock(Augmentor):
    """Stand the HD-map sweeps in for the LiDAR sweeps when no sample of the run keeps LiDAR.

    The joint camera + LiDAR packer opens its window on a source frame the LiDAR sweeps share with the
    cameras, and reads the sweep count in that window, even for a sample that then withholds LiDAR. When
    every sensor combination of the run is LiDAR-free (see :func:`lidar_range_needed`), the LiDAR tar is
    never downloaded; the HD-map tar, which is sampled on the same sweep clock, supplies the frame IDs and
    a same-shape tensor instead. That tensor is never packed: a sample that keeps no LiDAR drops it
    together with the HD-map control.

    Intended difference from reading the LiDAR tar: ``AlignLidarClips`` then intersects the HD-map
    sweeps with themselves, so the window follows the HD-map sweeps alone. When the LiDAR file would
    have lacked a sweep the HD-map has, main opens a later or shorter window, or drops the sample when
    the two share no frame; this path does neither, because the file is never read. In a fixed or exact
    window the packer is told to skip window starts whose sweeps do not fill the window
    (``skip_uncovered_window_starts``), so such a sweep cannot win the start ranking and then reject a
    sample main keeps. That filter also applies when the two files agree: with an off-grid sweep in both
    (frame 1 of ``[1, 3, 6, ...]``), main opens on it and drops the row, and this path opens on the first
    covered start and keeps it. With two sweep phases in the HD-map file and one in the LiDAR file the
    window can open on the other phase. Telling these apart from a clean row needs the LiDAR sweep IDs.
    Recipes that can keep LiDAR never use this augmentor. The cases are pinned in
    ``multiview_dataset_test.py``.
    """

    def __init__(self) -> None:
        super().__init__(input_keys=[], output_keys=[])

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        hdmap = data.get("hdmap_range")
        hdmap_ids = data.get("hdmap_frame_indices")
        if not isinstance(hdmap, torch.Tensor) or not isinstance(hdmap_ids, torch.Tensor):
            _drop_sample(self, "missing hdmap_range/hdmap_frame_indices for the LiDAR-free sweep clock", data)
            return None
        data["lidar_range"] = hdmap  # [C,T,H,W], aliases the HD-map clip; never packed
        data["lidar_frame_indices"] = torch.clone(hdmap_ids)  # [T]
        return data


class NormalizeNestedRangemapKeys(Augmentor):
    """Undo WebDataset's slash-to-underscore flattening of the nested range keys."""

    _FLATTENED_TO_SAMPLE_KEY = {
        LIDAR_RANGEMAP_STORAGE_KEY.replace("/", "_"): LIDAR_RANGEMAP_KEY,
        HDMAP_RANGEMAP_STORAGE_KEY.replace("/", "_"): HDMAP_RANGEMAP_KEY,
    }

    def __init__(self) -> None:
        super().__init__(input_keys=[], output_keys=[])

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        for flattened_key, sample_key in self._FLATTENED_TO_SAMPLE_KEY.items():
            if flattened_key in data:
                data[sample_key] = data.pop(flattened_key)
        return data


class AlignLidarClips(Augmentor):
    """Narrow the control and target rangemaps to the sweeps present in both.

    The two tars are decoded independently and can cover different sweeps. Trim
    here rather than at packing time so the caption augmentors in between
    describe the clip that training actually sees.
    """

    def __init__(self) -> None:
        super().__init__(input_keys=[], output_keys=[])

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        hdmap = data.get("hdmap_range")
        lidar = data.get("lidar_range")
        hdmap_ids = data.get("hdmap_frame_indices")
        lidar_ids = data.get("lidar_frame_indices")
        if not all(isinstance(value, torch.Tensor) for value in (hdmap, lidar, hdmap_ids, lidar_ids)):
            _drop_sample(self, "missing hdmap/lidar tensors", data)
            return None
        try:
            hdmap, lidar, shared_ids = align_prepared_range_videos(
                hdmap,
                [int(frame_id) for frame_id in hdmap_ids.tolist()],
                lidar,
                [int(frame_id) for frame_id in lidar_ids.tolist()],
            )
        except Exception as error:
            _drop_sample(self, f"sweep alignment failed ({error})", data)
            return None
        shared_frame_indices = torch.tensor(shared_ids, dtype=torch.int64)
        data.update(
            hdmap_range=hdmap,
            lidar_range=lidar,
            hdmap_frame_indices=shared_frame_indices,
            lidar_frame_indices=shared_frame_indices,
        )
        return data


class DescribeLidarTargetClip(Augmentor):
    """Expose the LiDAR clip as ``video`` so the caption augmentors can read it.

    ``DurationFPSTextTimeStamps`` and ``ResolutionTextInfo`` run before the
    transfer packing builds the real ``video`` list, and both describe whatever
    ``video``/``image_size`` hold; point them at the target clip.
    """

    def __init__(self) -> None:
        super().__init__(input_keys=[], output_keys=[])

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        lidar_range = data.get("lidar_range")
        if not isinstance(lidar_range, torch.Tensor):
            _drop_sample(self, "missing lidar_range", data)
            return None
        height, width = int(lidar_range.shape[-2]), int(lidar_range.shape[-1])
        data["video"] = lidar_range
        data["image_size"] = torch.tensor([height, width, height, width], dtype=torch.float)
        data["num_video_frames_per_view"] = torch.tensor(lidar_range.shape[1], dtype=torch.int64)
        return data


def _select_structured_caption_window(meta_dict: dict[str, Any]) -> dict[str, Any] | None:
    """Pick one ``caption_structured`` chunk and report its caption and frame bounds.

    MADS v1 metas hold a chunk map keyed by chunk id, each entry carrying a
    caption plus frame bounds. Chunks without both a caption and a start frame
    are unusable, so this returns ``None`` when none qualify.
    """
    caption_structured = _json_dict_or_none(meta_dict.get("caption_structured"))
    if caption_structured is None:
        return None

    chunk_options: list[tuple[int, int, dict[str, Any]]] = []
    for index, chunk in enumerate(caption_structured.values()):
        if not isinstance(chunk, dict) or ("caption" not in chunk and "caption_json" not in chunk):
            continue
        try:
            start_frame = int(chunk["start_frame"])
        except (KeyError, TypeError, ValueError):
            continue
        chunk_options.append((index, start_frame, chunk))
    if not chunk_options:
        return None

    chunk_index, start_frame, chunk = random.choice(chunk_options)
    caption_payload = chunk.get("caption_json", chunk.get("caption", {}))
    return {
        "caption": _caption_payload_to_object(caption_payload),
        "start_frame": start_frame,
        "end_frame": chunk.get("end_frame"),
        "chunk_index": chunk_index,
    }


class ExtractLidarTransferWindow(Augmentor):
    """Sample front-wide captions/frame windows without decoding camera video.

    Used by LiDAR generation and transfer training, where text still comes from
    ``metas_camera_front_wide_120fov`` and no camera media are loaded.

    Rangemap tars hold one sweep per ``lidar_fps`` but key their members by
    source-frame ID on the ``source_frame_fps`` camera clock, so a 10Hz sweep
    stream inside a 30FPS clip lands on IDs 0, 3, 6, ... The emitted
    ``frame_indices`` therefore stay in source-frame space. By default, use
    every sweep within the caption's half-open frame bounds, rejecting windows
    with more than ``num_frames`` selected sweeps before allocation. Set
    ``native_caption_window=False`` for a fixed ``num_frames`` sweeps starting
    near the caption's start. ``fps_downsample_factor`` strides over sweeps.
    """

    def __init__(
        self,
        *,
        num_frames: int,
        fps_downsample_factor: int,
        caption_probability: dict[str, float],
        camera_caption_key_mapping: dict[CameraKeyType, str],
        caption_camera_name: CameraKeyType = DEFAULT_LIDAR_TRANSFER_CAPTION_CAMERA,
        passthrough_keys: Optional[list[str]] = None,
        source_frame_fps: float = 30.0,
        lidar_fps: float = 10.0,
        native_caption_window: bool = True,
    ) -> None:
        super().__init__([], {})
        if num_frames < 1 or fps_downsample_factor < 1:
            raise ValueError(
                f"num_frames and fps_downsample_factor must be positive, got {num_frames} and {fps_downsample_factor}"
            )
        if source_frame_fps < lidar_fps or lidar_fps <= 0:
            raise ValueError(f"need source_frame_fps >= lidar_fps > 0, got {source_frame_fps} and {lidar_fps}")
        if caption_camera_name not in camera_caption_key_mapping:
            raise ValueError(f"caption camera {caption_camera_name!r} missing from camera_caption_key_mapping")
        self.num_frames = num_frames
        self.native_caption_window: bool = native_caption_window
        self.fps_downsample_factor = fps_downsample_factor
        self.lidar_fps = lidar_fps
        self.source_frames_per_sweep = round(source_frame_fps / lidar_fps)
        self.caption_probability = caption_probability
        self.camera_caption_key_mapping = camera_caption_key_mapping
        self.caption_camera_name = caption_camera_name
        self.passthrough_keys = list(passthrough_keys) if passthrough_keys else []

    def _select_caption(self, meta_dict: dict[str, Any], data: dict[str, Any]) -> tuple[Any, str, int, int, Any] | None:
        """Return the caption, style, chunk index, and source-camera frame bounds."""
        if "caption_structured" in self.caption_probability:
            window = _select_structured_caption_window(meta_dict)
            if window is None:
                _drop_sample(self, "no usable caption_structured chunk", data)
                return None
            return (
                window["caption"],
                "caption_structured",
                window["chunk_index"],
                window["start_frame"],
                window["end_frame"],
            )

        windows = meta_dict.get("t2w_windows")
        if not windows:
            _drop_sample(self, "empty t2w_windows", data)
            return None
        chunk_index = random.randrange(len(windows))
        window = windows[chunk_index]
        caption_style = random.choices(
            list(self.caption_probability),
            weights=list(self.caption_probability.values()),
        )[0]
        try:
            start_frame = int(window["start_frame"])
        except (KeyError, TypeError, ValueError):
            _drop_sample(self, "t2w window without a usable start_frame", data)
            return None
        return window.get(caption_style, ""), caption_style, chunk_index, start_frame, window.get("end_frame")

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        meta_key = self.camera_caption_key_mapping[self.caption_camera_name]
        if meta_key not in data:
            _drop_sample(self, f"missing caption metas {meta_key!r}", data)
            return None
        selected = self._select_caption(data[meta_key], data)
        if selected is None:
            return None
        caption, caption_style, chunk_index, camera_start_frame, camera_end_frame = selected
        if not isinstance(caption, (str, dict)):
            _drop_sample(self, f"unsupported caption type {type(caption)}", data)
            return None

        stride = self.source_frames_per_sweep * self.fps_downsample_factor
        if self.native_caption_window:
            try:
                camera_end_frame = int(camera_end_frame)
            except (TypeError, ValueError):
                _drop_sample(self, "native caption window without a usable end_frame", data)
                return None
            if not 0 <= camera_start_frame < camera_end_frame:
                _drop_sample(self, "native caption window needs 0 <= start_frame < end_frame", data)
                return None
            # Caption end frames are exclusive. Snap forward so tail captions
            # starting at frame 400 begin on sweep 402 rather than sweep 399.
            sweep_index = (camera_start_frame + self.source_frames_per_sweep - 1) // self.source_frames_per_sweep
            first_sweep_frame = sweep_index * self.source_frames_per_sweep
            # Count before allocating: malformed metadata must not build an unbounded
            # list/tensor. Reject oversized windows to keep the full caption aligned.
            num_sweeps = (camera_end_frame - first_sweep_frame + stride - 1) // stride
            if num_sweeps > self.num_frames:
                _drop_sample(self, f"native caption window exceeds {self.num_frames} LiDAR sweeps", data)
                return None
            if num_sweeps == 0:
                _drop_sample(self, "native caption window contains no LiDAR sweep", data)
                return None
            frame_indices = list(range(first_sweep_frame, camera_end_frame, stride))
        else:
            sweep_index = max(round(camera_start_frame / self.source_frames_per_sweep), 0)
            first_sweep_frame = sweep_index * self.source_frames_per_sweep
            frame_indices = list(range(first_sweep_frame, first_sweep_frame + self.num_frames * stride, stride))

        sample: dict[str, Any] = {
            "__key__": data.get("__key__"),
            "__url__": data.get("__url__"),
            "ai_caption": caption,
            "frame_indices": torch.tensor(frame_indices, dtype=torch.int64),
            "chunk_index": chunk_index,
            "fps": torch.tensor(self.lidar_fps / self.fps_downsample_factor, dtype=torch.float32),
            "num_video_frames_per_view": torch.tensor(len(frame_indices), dtype=torch.int64),
            "sample_n_views": torch.tensor(1, dtype=torch.int64),
            "selected_caption_type": caption_style,
        }
        for key in self.passthrough_keys:
            if key in data:
                sample[key] = data[key]
        return sample


class LidarGenerationToTrainingFormat(Augmentor):
    """Pack one LiDAR target with optional clean prefix sweeps and no HD-map control."""

    def __init__(self, *, conditioning_config: dict[int, float] | None = None) -> None:
        super().__init__([], {})
        self.normalized_conditioning_config: dict[int, float] | None = _normalize_conditioning_config(
            conditioning_config
        )

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        from cosmos_framework.data.sequence_packing import SequencePlan

        lidar = data_dict.get("lidar_range")  # [C,T,H,W] when present
        if not isinstance(lidar, torch.Tensor):
            _drop_sample(self, "missing lidar_range", data_dict)
            return None
        num_frames = int(lidar.shape[1])
        num_condition_frames = 0
        if self.normalized_conditioning_config is not None:
            num_condition_frames = random.choices(
                list(self.normalized_conditioning_config),
                weights=list(self.normalized_conditioning_config.values()),
            )[0]
        if num_frames <= num_condition_frames:
            _drop_sample(self, "LiDAR generation needs at least one unconditioned target sweep", data_dict)
            return None
        data_dict.update(
            lidar=[lidar],  # list[[C,T,H,W]]
            num_frames=num_frames,
            dataset_name="lidar_generation",
            sequence_plan=SequencePlan(
                has_text=True,
                has_vision=False,
                has_lidar=True,
                condition_frame_indexes_lidar=list(range(num_condition_frames)),
            ),
        )
        # DescribeLidarTargetClip temporarily supplies camera-shaped metadata for captions.
        for consumed_key in ("video", "image_size", "lidar_range"):
            data_dict.pop(consumed_key, None)
        return data_dict


class LidarTransferToTrainingFormat(Augmentor):
    """Pack HD-map + LiDAR rangemaps as transfer ``lidar=[control, target]``.

    The sample has no camera stream at all, so it carries no ``video``: the rangemaps are
    the LiDAR modality and go to the LiDAR VAE through ``lidar``, exactly as they do in the
    joint camera + LiDAR recipe. :class:`DescribeLidarTargetClip` parks the target clip
    under ``video`` earlier so the caption augmentors have something to measure, and that
    temporary key is removed here.

    Expects :class:`AlignLidarClips` to have matched up the two clips already.
    """

    def __init__(
        self,
        *,
        conditioning_config: dict[int, float] | None = None,
    ) -> None:
        super().__init__([], {})
        self.normalized_conditioning_config = _normalize_conditioning_config(conditioning_config)

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        from cosmos_framework.data.sequence_packing import SequencePlan

        hdmap = data_dict.get("hdmap_range")
        lidar = data_dict.get("lidar_range")
        if not all(isinstance(value, torch.Tensor) for value in (hdmap, lidar)):
            _drop_sample(self, "missing hdmap/lidar tensors", data_dict)
            return None
        if hdmap.shape[1] != lidar.shape[1]:
            _drop_sample(
                self, f"unaligned clips: {hdmap.shape[1]} control vs {lidar.shape[1]} target sweeps", data_dict
            )
            return None

        num_frames = int(lidar.shape[1])
        data_dict.update(
            lidar=[hdmap, lidar],
            num_frames=num_frames,
            dataset_name="lidar_transfer",
        )
        # Camera samples describe a rig here -- view counts, slot ids, pixel sizes. None of
        # that has a meaning for a run whose only stream is one LiDAR, and leaving a ``video``
        # key behind would make the model read the sample as a camera batch.
        for consumed_key in ("video", "image_size", "hdmap_range", "lidar_range"):
            data_dict.pop(consumed_key, None)
        data_dict.setdefault("ai_caption", "")
        data_dict.setdefault("selected_caption_type", "transfer_caption")

        num_condition_frames = 0
        if self.normalized_conditioning_config is not None:
            sampled = random.choices(
                list(self.normalized_conditioning_config),
                weights=list(self.normalized_conditioning_config.values()),
            )[0]
            num_condition_frames = min(sampled, max(num_frames - 1, 0))
        data_dict["sequence_plan"] = SequencePlan(
            has_text=True,
            has_vision=False,
            has_lidar=True,
            # The stream is [control, target], so the packer's positional convention already
            # says which item is generated: every item but the last is clean throughout, and
            # the last carries the clean prefix named here. Both items are rewound to the
            # same mRoPE origin by the packer, so the control stays frame-synced with the
            # target without needing the vision stream's shared-grid flag.
            condition_frame_indexes_lidar=list(range(num_condition_frames)),
        )
        return data_dict


def _num_camera_views(data_dict: dict[str, Any]) -> int:
    sample_n_views = data_dict.get("sample_n_views")
    if sample_n_views is None:
        return 1
    if isinstance(sample_n_views, torch.Tensor):
        return int(sample_n_views.reshape(-1)[0].item())
    return int(sample_n_views)


def _sync_sensor_window_start(data_dict: dict[str, Any], sensor_frame_id_key: str) -> tuple[int, int] | None:
    """Leading camera frames and sensor frames to drop so both streams start on one instant.

    A sensor frame exists only on the camera frame IDs where that sensor fired, so a camera
    window that opens between two of them leaves the streams up to one sensor period apart --
    an offset the shared mRoPE origin would silently absorb. Starting both on a frame ID they
    share makes the whole timeline exact rather than just the first frame. Which IDs the sensor
    carries is read off its own index tensor, so a sensor whose IDs are unevenly spaced syncs
    the same way as one on a fixed stride. Returns ``None`` when the IDs are missing or the two
    streams share no frame at all.
    """
    camera_ids = data_dict.get("frame_indices")
    sensor_ids = data_dict.get(sensor_frame_id_key)
    if not (isinstance(camera_ids, torch.Tensor) and isinstance(sensor_ids, torch.Tensor)):
        return None
    camera_index_of_id = {int(frame_id): index for index, frame_id in enumerate(camera_ids.tolist())}
    for sensor_offset, sensor_id in enumerate(sensor_ids.tolist()):
        camera_offset = camera_index_of_id.get(int(sensor_id))
        if camera_offset is not None:
            return camera_offset, sensor_offset
    return None


def _num_sensor_frames_within_camera_window(
    data_dict: dict[str, Any],
    num_camera_frames_kept: int,
    num_sensor_frames: int,
    sensor_frame_id_key: str,
) -> int:
    """Count the sensor frames that fall inside the kept camera window.

    Both streams are keyed by source-frame ID on the camera clock, so the comparison is exact
    and assumes nothing about how the sensor's IDs are spaced. ``_sync_sensor_window_start``
    has already dropped the sample if either ID tensor is missing.
    """
    camera_ids = data_dict["frame_indices"]
    sensor_ids = data_dict[sensor_frame_id_key]
    if camera_ids.numel() < num_camera_frames_kept or sensor_ids.numel() < num_sensor_frames:
        return num_sensor_frames
    last_camera_id = int(camera_ids[num_camera_frames_kept - 1].item())
    return max(int((sensor_ids[:num_sensor_frames] <= last_camera_id).sum().item()), 1)


def _sync_three_sensor_window_start(
    data_dict: dict[str, Any],
    lidar_frame_id_key: str = "lidar_frame_indices",
    radar_frame_id_key: str = "radar_frame_indices",
) -> tuple[int, int, int] | None:
    """Leading camera, LiDAR, and radar frames to drop so all three start on one instant.

    Pairwise sync with the camera would leave the two sensors up to one period
    apart from each other. The first camera-clock ID all three tensors carry is
    the shared origin. Returns ``(camera_offset, lidar_offset, radar_offset)``,
    or ``None`` when any ID tensor is missing or the three streams share no frame.
    """
    camera_ids = data_dict.get("frame_indices")
    lidar_ids = data_dict.get(lidar_frame_id_key)
    radar_ids = data_dict.get(radar_frame_id_key)
    if not (
        isinstance(camera_ids, torch.Tensor)
        and isinstance(lidar_ids, torch.Tensor)
        and isinstance(radar_ids, torch.Tensor)
    ):
        return None
    camera_index_of_id = {int(frame_id): index for index, frame_id in enumerate(camera_ids.tolist())}
    lidar_index_of_id = {int(frame_id): index for index, frame_id in enumerate(lidar_ids.tolist())}
    radar_index_of_id = {int(frame_id): index for index, frame_id in enumerate(radar_ids.tolist())}
    common_ids = set(camera_index_of_id) & set(lidar_index_of_id) & set(radar_index_of_id)
    if not common_ids:
        return None
    first_id = min(common_ids, key=lambda frame_id: camera_index_of_id[frame_id])
    return camera_index_of_id[first_id], lidar_index_of_id[first_id], radar_index_of_id[first_id]


def _rgb_anchored_radar_start(
    data_dict: dict[str, Any],
    camera_fps: float,
    radar_fps: float,
    frames_kept: Callable[[int], int],
    start_allowed: Callable[[int, int], bool] | None = None,
) -> tuple[int, int, int] | None:
    """Where camera, LiDAR and radar open, anchored to RGB time: ``(camera_offset, sweep_offset, scan_offset)``.

    Every sensor carries the camera-clock source-frame ID it falls on. The window opens on an RGB
    frame a LiDAR sweep lands on, so camera and LiDAR item 0 are the same instant; radar item 0 is
    the first scan on or after that frame, which grid timing places at the opening, early by its
    lag. ``frames_kept`` gives the camera frames an opening at a camera offset keeps, 0 when it
    cannot fill the window. The opening that keeps the most frames wins, then the smallest lag, so
    a frame all three sensors share is chosen when it costs no frames; the earliest breaks a tie.
    A lag over one radar period (``camera_fps / radar_fps`` frames, rounded down) disqualifies an
    opening. ``start_allowed(camera_offset, sweep_offset)``, when given, also disqualifies the openings
    it rejects. Returns ``None`` when none qualifies or an ID tensor is missing.
    """
    camera_ids = data_dict.get("frame_indices")
    lidar_ids = data_dict.get("lidar_frame_indices")
    radar_ids = data_dict.get("radar_frame_indices")
    if not all(isinstance(ids, torch.Tensor) for ids in (camera_ids, lidar_ids, radar_ids)):
        return None
    max_lag = int(camera_fps // radar_fps)
    camera_index_of_id = {int(frame_id): index for index, frame_id in enumerate(camera_ids.tolist())}
    scan_ids = radar_ids.tolist()
    best: tuple[int, int, int, int, int] | None = None  # (-kept, lag, camera_offset, sweep_offset, scan_offset)
    for sweep_offset, frame_id in enumerate(lidar_ids.tolist()):
        camera_offset = camera_index_of_id.get(int(frame_id))
        if camera_offset is None:
            continue
        kept = frames_kept(camera_offset)
        scan_offset = next((index for index, scan_id in enumerate(scan_ids) if scan_id >= frame_id), None)
        if kept < 1 or scan_offset is None:
            continue
        if start_allowed is not None and not start_allowed(camera_offset, sweep_offset):
            continue
        lag = int(scan_ids[scan_offset]) - int(frame_id)
        candidate = (-kept, lag, camera_offset, sweep_offset, scan_offset)
        if lag <= max_lag and (best is None or candidate < best):
            best = candidate
    return None if best is None else best[2:]


# The sensors a joint camera + LiDAR sample may keep beside its cameras once it can also carry
# radar, see :class:`JointCamLidarToTrainingFormat`'s ``sensor_combination_weights``.
SENSOR_COMBINATIONS: tuple[str, ...] = ("camera", "camera_lidar", "camera_radar", "camera_lidar_radar")


def normalize_sensor_combination_weights(weights: Mapping[str, float] | None) -> dict[str, float] | None:
    """Validate combination weights and spell out every combination, unlisted ones at zero."""
    if weights is None:
        return None
    normalized = {str(name): float(weight) for name, weight in weights.items()}
    unknown = sorted(set(normalized) - set(SENSOR_COMBINATIONS))
    if unknown:
        raise ValueError(f"Unknown sensor combinations {unknown}; expected names from {SENSOR_COMBINATIONS}.")
    if any(not math.isfinite(weight) or weight < 0 for weight in normalized.values()):
        raise ValueError(f"sensor_combination_weights must be finite and nonnegative, got {normalized}.")
    if not any(weight > 0 for weight in normalized.values()):
        raise ValueError("sensor_combination_weights needs at least one positive weight.")
    return {name: normalized.get(name, 0.0) for name in SENSOR_COMBINATIONS}


def normalize_camera_frame_stride_weights(weights: Mapping[int, float] | None) -> dict[int, float] | None:
    """Validate per-sample camera frame-stride weights: positive integer strides, finite nonnegative weights."""
    if weights is None:
        return None
    normalized: dict[int, float] = {}
    for stride, weight in weights.items():
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise ValueError(f"camera_frame_stride_weights keys must be positive integer strides, got {stride!r}.")
        normalized[stride] = float(weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in normalized.values()):
        raise ValueError(f"camera_frame_stride_weights must be finite and nonnegative, got {normalized}.")
    if not any(weight > 0 for weight in normalized.values()):
        raise ValueError("camera_frame_stride_weights needs at least one positive weight.")
    return normalized


def _strided_frame_count(num_frames: int, stride: int) -> int:
    """Frames a stride keeps from ``num_frames`` consecutive ones, counting the first."""
    return 0 if num_frames < 1 else (num_frames + stride - 1) // stride


class JointCamLidarToTrainingFormat(Augmentor):
    """Pack camera clip(s) and one LiDAR clip as two items on each of two streams.

    Emits ``video = [camera_control, camera_target]`` and ``lidar = [lidar_control,
    lidar_target]``, where the camera control is the RGB world-scenario/HD-map render and the
    LiDAR control is the HD-map rangemap. The two streams are separate modalities: each has
    its own VAE, its own projections into the sequence and its own rate — the camera's from
    ``fps``, the LiDAR's from ``OmniMoTModelConfig.lidar_fps``. They meet on one real-time
    axis, so the camera's 7.5 Hz latents and the LiDAR's 10 Hz sweeps interleave by instant.

    Camera tensors stay camera-major ``[C, V*T, H, W]``. Temporal trim and the source-frame
    sync apply to every view's slice, and ``sample_n_views`` / ``view_indices`` from
    :class:`ExtractFramesAndCaptions` are preserved so multiview FlexAttention still sees
    one view id per camera.

    Both streams are cut from the same source-frame window: ``ExtractFramesAndCaptions`` picks
    the camera frames and the rangemap extractors keep the sweeps inside that span. Since the
    sweeps land only on the frame IDs where the LiDAR fired, the window is then advanced to the
    first ID both streams carry, so item 0 of the camera and item 0 of the LiDAR are the same
    instant and the shared mRoPE origin is exact rather than approximate.

    Expects :class:`AlignLidarClips` to have matched the two rangemap clips already.

    ``lidar_dropout_rate`` withholds both LiDAR items from that fraction of samples, leaving
    them camera-only transfer samples. Absence is per-sample state the rest of the stack
    already carries: the packer skips the stream on a plan whose ``has_lidar`` is False, and a
    batch that drew no LiDAR at all takes the loss's zero-weighted probe branch, which exists
    so FSDP ranks may disagree about having LiDAR without the gradient reduce hanging.

    ``control_dropout_rate`` independently withholds the WSM and HD-map controls together,
    leaving target-only T2V/I2V samples with unchanged captions, rig, synchronized window
    and temporal conditioning. It never withholds either target.

    ``sensor_combination_weights`` adds the front radar as an optional third stream, packed as
    ``radar = [map_control, radar_target]`` beside the other two, and replaces
    ``lidar_dropout_rate`` with a per-sample draw over :data:`SENSOR_COMBINATIONS`: camera only,
    camera + LiDAR, camera + radar, or all three. A sample can carry radar only when
    ``ExtractRadarTransferWindow(defer_decode=True)`` left a :class:`RadarDecodePlan` for it
    (``optional=True`` leaves a row without radar untouched) and the window can be anchored to RGB
    time with it: it opens on an RGB frame a
    LiDAR sweep lands on, and radar starts at its first scan on or after that frame, at most one
    radar period late (see ``_rgb_anchored_radar_start``; a frame all three share is preferred).
    The draw then covers all four combinations. Otherwise the window keeps its camera + LiDAR start
    and the draw renormalizes over the two combinations without radar. Either way the draw comes
    after the window is fixed, so the combinations of one sample differ by their sensors alone.
    The radar grids are decoded after the draw, only when it keeps radar, and only for the scans the
    window keeps, as the cameras decode only the frames they chose.
    LiDAR and radar condition on as many clean latents as the cameras (one per sweep or scan),
    ``radar_conditioning_probability`` of radar samples condition on the whole clean radar clip
    instead, and control dropout withholds the radar map control with the others. With the weights
    set every sample carries ``radar`` and its per-item Doppler ambiguity as lists, empty when
    withheld, so a pack mixing samples with and without radar stays aligned. ``None`` (the
    default) packs as before, apart from that clean prefix. ``radar_attends_captions`` (with radar in the
    weights) writes the sample's caption rule for its radar items into the plan
    (``SequencePlan.radar_attends_captions``), overriding the model's ``mask.radar_attends_captions`` for this
    stream's samples only; None (the default) leaves the model's rule.

    ``rgb_view_completion_probability`` draws samples whose known cameras are clean for their
    whole clip, from one camera up to all but one. ``rgb_view_completion_allows_all_views``
    extends the draw to every camera, so a sample can condition on the whole camera rig and
    generate only its LiDAR or radar (RGB-to-LiDAR, RGB-to-radar). Such a sample must still
    generate a sensor: when neither its LiDAR nor its radar is generated (withheld, or clean
    conditioning), one camera drawn at random returns to the target. The flag needs
    ``rgb_view_completion_probability > 0``, which is what draws these samples. A single-camera
    sample keeps the temporal mix, flag or not. An all-camera sample's camera target has no noisy
    latent, so the training loss must leave fully clean items out of the camera mean. Use
    ``loss_reduction_mode="global_sample_mean"``, which counts camera samples across ranks. At
    minimum set ``exclude_fully_conditioned_items=True``, which drops them from each rank's item mean,
    though a rank whose samples are all all-camera still contributes no camera gradient to the
    cross-rank average. Under the default ``local_item_mean`` each such item adds a zero to the
    camera loss.

    ``rgb_to_sensor_probability`` sets that RGB-to-sensor rate directly: of the samples that
    generate their LiDAR or radar, this fraction conditions every camera for its whole clip and
    generates only those sensors, from no clean prefix (as a view completion does). It is drawn
    after the sensors are known and overrides the camera draw above, so the rest of the
    sensor-generating samples keep view completion and the temporal prefix at their own rates, and
    a whole-clip clean LiDAR or radar stays clean. It replaces ``rgb_view_completion_allows_all_views``
    as the source of all-camera samples, so the two are not combined.

    ``camera_frame_stride_weights`` draws, per sample, the stride the cameras keep over the decoded
    source frames, e.g. ``{1: 0.7, 3: 0.3}`` for 30 fps on 70% of the samples and 10 fps on 30% of
    a 30 fps recording. The stride applies after the sensor sync, from the frame the window opens
    on, so the window covers the same span at either rate and a 10 Hz LiDAR's sweeps land on the
    kept frames; LiDAR and radar keep their own rates. ``fps`` and ``conditioning_fps`` (and with
    them the caption and the camera's mRoPE spacing) follow the kept rate. The extractor must
    decode every source frame (``fps_downsample_factor=1``).

    ``radar_scan_time_positions`` (surround radar only) places the front radar's scans at their
    measured times, as the corners' already are, instead of on the ``radar_fps`` grid from the
    window opening. The grid is exact only to the rounding of ``camera_frame_id`` (a scan sits up to
    half a camera frame, 17 ms, from the frame it is filed under, and the later scans inherit the
    first one's rounding through ``index / radar_fps``), and the RGB-anchored radar start it needs
    can open the window up to one sweep later than the camera + LiDAR sync, which costs camera frames
    after the ``1 + 4k`` trim (29 -> 25 on a real clip). With the flag on, the window opens where the
    camera + LiDAR sync opens it (as on a sample without radar), the front keeps every scan whose
    camera-frame id falls inside that window (the corners' rule; with a camera frame stride, a kept
    scan's id need not itself be a kept frame), and each front item carries its scans' times in
    seconds from the first kept camera frame as ``RADAR_ITEM_SCAN_SECONDS_KEY``, computed with the
    corners' formula (:func:`scan_seconds_from_camera_frames`) and checked against the same reference.
    The clean radar prefix keeps its count (one scan per clean camera latent). Requires
    ``RADAR_SCAN_VIDEO_FRAME_KEY`` (``ExtractRadarTransferWindow(scan_video_frames=True)``). A row
    without it, or whose camera + LiDAR window keeps no front scan, is withheld from radar like any
    other unusable radar row: it trains as a combination without radar, or is dropped when the recipe
    weighs none. Off reproduces the samples of the runs made before it existed. On by default for surround radar
    (``MultiviewAugmentationConfig.radar_scan_time_positions=None``).
    """

    def __init__(
        self,
        *,
        control_key: str = MULTIVIEW_CONTROL_KEY,
        camera_resolution_hw: tuple[int, int] = (720, 1280),
        camera_temporal_compression_factor: int = 4,
        lidar_fps: float = 10.0,
        radar_fps: float = DEFAULT_RADAR_FPS,
        max_camera_frames: int | None = None,
        fixed_camera_frames: int | None = None,
        exact_camera_frames: int | None = None,
        conditioning_config: dict[int, float] | None = None,
        rgb_view_completion_probability: float = 0.0,
        rgb_view_completion_allows_all_views: bool = False,
        lidar_conditioning_probability: float = 0.0,
        enable_per_camera_vae_encoding: bool = False,
        lidar_dropout_rate: float = 0.0,
        lidar_prefix_dropout_rate: float = 0.0,
        control_dropout_rate: float = 0.0,
        caption_augmentors: tuple[Augmentor, ...] = (),
        sensor_combination_weights: Mapping[str, float] | None = None,
        radar_conditioning_probability: float = 0.0,
        surround_radar_sensors: tuple[str, ...] | None = None,
        camera_clean_probability: float = 0.0,
        radar_attends_captions: bool | None = None,
        rgb_to_sensor_probability: float = 0.0,
        camera_frame_stride_weights: Mapping[int, float] | None = None,
        radar_scan_time_positions: bool = False,
        skip_uncovered_window_starts: bool = False,
    ) -> None:
        super().__init__([], {})
        if camera_temporal_compression_factor < 1:
            raise ValueError(
                f"camera_temporal_compression_factor must be positive, got {camera_temporal_compression_factor}"
            )
        if not 0.0 <= camera_clean_probability <= 1.0:
            raise ValueError(f"camera_clean_probability must be in [0, 1], got {camera_clean_probability}")
        if camera_clean_probability > 0 and rgb_view_completion_probability > 0:
            raise ValueError("camera_clean_probability conditions every camera view; view completion does not apply")
        if camera_clean_probability > 0 and not enable_per_camera_vae_encoding:
            # The clean indexes are counted over one view's latents. Only per-camera encoding gives each view its own
            # latent sequence; a joint encoding lays the views end to end, so those indexes would pick the wrong frames.
            raise ValueError("camera_clean_probability requires enable_per_camera_vae_encoding=True.")
        if lidar_fps <= 0:
            raise ValueError(f"lidar_fps must be positive, got {lidar_fps}")
        if radar_fps <= 0:
            raise ValueError(f"radar_fps must be positive, got {radar_fps}")
        combination_weights = normalize_sensor_combination_weights(sensor_combination_weights)
        if combination_weights is not None:
            if lidar_dropout_rate > 0:
                raise ValueError("sensor_combination_weights decides LiDAR per sample; leave lidar_dropout_rate at 0.")
            if exact_camera_frames is not None:
                raise ValueError("exact_camera_frames builds self-forcing windows, which do not take radar.")
        if not 0.0 <= radar_conditioning_probability <= 1.0:
            raise ValueError(f"radar_conditioning_probability must be in [0, 1], got {radar_conditioning_probability}.")
        radar_weight = (
            0.0
            if combination_weights is None
            else sum(weight for name, weight in combination_weights.items() if name.endswith("radar"))
        )
        if radar_conditioning_probability > 0 and radar_weight == 0:
            raise ValueError("radar_conditioning_probability needs a sensor combination with radar.")
        if max_camera_frames is not None and max_camera_frames < 1:
            raise ValueError(f"max_camera_frames must be positive when set, got {max_camera_frames}")
        if exact_camera_frames is not None:
            if exact_camera_frames < 1 or (exact_camera_frames - 1) % camera_temporal_compression_factor:
                raise ValueError("exact_camera_frames must lie on the camera tokenizer's 1 + stride*k grid")
            if max_camera_frames is not None and exact_camera_frames > max_camera_frames:
                raise ValueError("exact_camera_frames must not exceed max_camera_frames")
            if fixed_camera_frames is not None and exact_camera_frames != fixed_camera_frames:
                raise ValueError("exact_camera_frames and fixed_camera_frames must agree when both are set")
        # A rate of 1 would leave the joint recipe with no LiDAR to generate at all, which is
        # the camera-only recipe rather than a dropout schedule.
        if not 0.0 <= lidar_dropout_rate < 1.0:
            raise ValueError(f"lidar_dropout_rate must be in [0, 1), got {lidar_dropout_rate}")
        if not 0.0 <= lidar_prefix_dropout_rate <= 1.0:
            raise ValueError(f"lidar_prefix_dropout_rate must be in [0, 1], got {lidar_prefix_dropout_rate}")
        if not 0.0 <= control_dropout_rate <= 1.0:
            raise ValueError(f"control_dropout_rate must be in [0, 1], got {control_dropout_rate}")
        if not 0.0 <= rgb_view_completion_probability <= 1.0:
            raise ValueError(
                f"rgb_view_completion_probability must be in [0, 1], got {rgb_view_completion_probability}."
            )
        if not 0.0 <= lidar_conditioning_probability <= 1.0:
            raise ValueError(f"lidar_conditioning_probability must be in [0, 1], got {lidar_conditioning_probability}.")
        if rgb_view_completion_probability > 0 and not enable_per_camera_vae_encoding:
            raise ValueError("View completion requires enable_per_camera_vae_encoding=True.")
        if rgb_view_completion_allows_all_views and rgb_view_completion_probability == 0:
            raise ValueError(
                "rgb_view_completion_allows_all_views extends view completion, which is off: "
                "set rgb_view_completion_probability > 0 or leave the flag off."
            )
        if not 0.0 <= rgb_to_sensor_probability <= 1.0:
            raise ValueError(f"rgb_to_sensor_probability must be in [0, 1], got {rgb_to_sensor_probability}.")
        if rgb_to_sensor_probability > 0:
            if not enable_per_camera_vae_encoding:
                raise ValueError("rgb_to_sensor_probability requires enable_per_camera_vae_encoding=True.")
            if rgb_view_completion_allows_all_views:
                raise ValueError(
                    "rgb_to_sensor_probability sets the all-camera rate itself; "
                    "leave rgb_view_completion_allows_all_views off."
                )
        stride_weights = normalize_camera_frame_stride_weights(camera_frame_stride_weights)
        if stride_weights is not None and (fixed_camera_frames is not None or exact_camera_frames is not None):
            raise ValueError(
                "camera_frame_stride_weights changes the camera frame count per sample; "
                "it does not combine with fixed_camera_frames or exact_camera_frames."
            )
        self.control_key = control_key
        self.camera_resolution_hw = camera_resolution_hw
        self.camera_temporal_compression_factor = camera_temporal_compression_factor
        self.lidar_fps = lidar_fps
        self.max_camera_frames = max_camera_frames
        if fixed_camera_frames is not None:
            if fixed_camera_frames < 1 or (fixed_camera_frames - 1) % camera_temporal_compression_factor:
                raise ValueError("fixed_camera_frames must lie on the camera tokenizer's 1 + 4k grid")
            if max_camera_frames is not None and fixed_camera_frames > max_camera_frames:
                raise ValueError("fixed_camera_frames cannot exceed max_camera_frames")
        self.fixed_camera_frames: int | None = fixed_camera_frames
        self.skip_uncovered_window_starts = skip_uncovered_window_starts
        self.exact_camera_frames: int | None = exact_camera_frames
        self.enable_per_camera_vae_encoding = enable_per_camera_vae_encoding
        self.rgb_view_completion_probability: float = rgb_view_completion_probability
        self.rgb_view_completion_allows_all_views: bool = rgb_view_completion_allows_all_views
        self.lidar_conditioning_probability: float = lidar_conditioning_probability
        self.normalized_conditioning_config = _normalize_conditioning_config(conditioning_config)
        self.lidar_dropout_rate = lidar_dropout_rate
        self.lidar_prefix_dropout_rate: float = lidar_prefix_dropout_rate
        self.control_dropout_rate: float = control_dropout_rate
        self.caption_augmentors: tuple[Augmentor, ...] = caption_augmentors
        self.radar_fps: float = radar_fps
        self.sensor_combination_weights: dict[str, float] | None = combination_weights
        self.radar_conditioning_probability: float = radar_conditioning_probability
        # Whether any combination keeps radar; without one a row's radar is never read.
        self.carries_radar: bool = radar_weight > 0
        if radar_attends_captions is not None and not self.carries_radar:
            raise ValueError("radar_attends_captions needs a sensor combination with radar.")
        self.radar_attends_captions: bool | None = radar_attends_captions
        # Surround radar (surround_radar.py): the corner sensors appended as [map, radar] per sensor after the front's
        # pair on every sample that keeps radar. None (every front-only recipe): the front alone.
        if surround_radar_sensors:
            resolve_surround_sensors(tuple(surround_radar_sensors))
            if not self.carries_radar:
                raise ValueError("surround_radar_sensors needs a sensor combination with radar")
        self.surround_radar_sensors: tuple[str, ...] | None = (
            tuple(surround_radar_sensors) if surround_radar_sensors else None
        )
        # Front radar scans at their measured times (see the class docstring). Surround only: the per-item time rows
        # it writes ride on the surround per-item rows, which a front-only sample does not carry.
        if radar_scan_time_positions and not self.surround_radar_sensors:
            raise ValueError("radar_scan_time_positions on the joint camera + LiDAR formatter needs surround radar")
        self.radar_scan_time_positions: bool = radar_scan_time_positions
        # Partly camera-conditioned radar (the research recipe's camera_clean_probability, user 2026-11-07): a sample
        # that keeps radar has its whole camera clean (given) with this probability and is generated otherwise. Drawn
        # once per radar sample after every other draw, so the window, the camera prefix and the radar prefix are the
        # ones the recipe without it draws; 0 and 1 draw nothing.
        self.camera_clean_probability: float = camera_clean_probability
        self.rgb_to_sensor_probability: float = rgb_to_sensor_probability
        self.camera_frame_stride_weights: dict[int, float] | None = stride_weights

    def _camera_frames_to_keep(self, camera_frames: int) -> int:
        """Trim each camera view to the tokenizer's ``1 + 4k`` grid and the token budget.

        The recipe caps the window here rather than after encoding so every view stays
        on the same WAN-safe length.
        """
        limit = camera_frames if self.max_camera_frames is None else min(camera_frames, self.max_camera_frames)
        stride = self.camera_temporal_compression_factor
        return 1 + stride * ((limit - 1) // stride)

    def _camera_frames_kept(self, remaining_frames_per_view: int) -> int:
        """Camera frames per view a window opening with this many left keeps; 0 if it cannot fill the fixed window."""
        if remaining_frames_per_view < 1:
            return 0
        kept = self._camera_frames_to_keep(remaining_frames_per_view)
        if self.fixed_camera_frames is None:
            return kept
        return self.fixed_camera_frames if kept >= self.fixed_camera_frames else 0

    def _fixed_window_sweeps(self, frames: int, fps: float, source_stride: int) -> int:
        # On an integral clock only count sweeps through the final camera frame. A 93-frame 30 fps
        # window ends at index 92, so the last 10 Hz sweep is at index 90. Keep the nonintegral estimate.
        if source_stride > 0 and ExtractFramesAndCaptions._fps_matches(fps, source_stride * self.lidar_fps):
            return 1 + (frames - 1) // source_stride
        return 1 + round((frames - 1) * self.lidar_fps / fps)

    def _covered_start_period(self, data_dict: dict[str, Any]) -> tuple[int, int, int] | None:
        """``(window_frames, source frames per sweep, sweeps in the window)`` when covered starts apply, else None.

        They apply when ``skip_uncovered_window_starts`` is set, the window length is fixed or exact, and
        the sample carries the camera fps and ID tensors the check reads.
        """
        window_frames = self.fixed_camera_frames if self.fixed_camera_frames is not None else self.exact_camera_frames
        if not self.skip_uncovered_window_starts or window_frames is None:
            return None
        camera_fps = data_dict.get("fps")
        if camera_fps is None or not all(
            isinstance(data_dict.get(key), torch.Tensor) for key in ("frame_indices", "lidar_frame_indices")
        ):
            return None  # the checks after the trim report what is missing
        fps = float(camera_fps.reshape(-1)[0].item() if isinstance(camera_fps, torch.Tensor) else camera_fps)
        source_stride = round(fps / self.lidar_fps) if fps > 0 else 0
        if source_stride < 1:
            return None
        return window_frames, source_stride, self._fixed_window_sweeps(window_frames, fps, source_stride)

    def _window_start_is_covered(self, data_dict: dict[str, Any], camera_offset: int, sweep_offset: int) -> bool:
        """Whether a fixed or exact window opened here finds every sweep it needs.

        The packer's own check after trimming needs ``expected_sweeps`` sweeps inside the window, one
        sweep period apart. Here that is: each ID ``first + k * period`` is a sweep, and the last lies
        inside the window. Sweeps off that grid, or past the last needed one, do not count against the
        start: main's LiDAR file would have left them out by the intersection, and
        ``_keep_start_phase_sweeps`` removes them once the start is chosen. Always True unless
        ``skip_uncovered_window_starts`` applies (see ``_covered_start_period``); the recipe that sets it
        reads no LiDAR file, so an HD-map sweep the file would not have held can otherwise win the
        ranking and then fail the packer's check.
        """
        covered = self._covered_start_period(data_dict)
        if covered is None:
            return True
        window_frames, source_stride, expected_sweeps = covered
        camera_ids = data_dict["frame_indices"]
        if camera_offset + window_frames > camera_ids.numel():
            return True
        first_sweep_id = int(data_dict["lidar_frame_indices"][sweep_offset].item())
        needed = [first_sweep_id + k * source_stride for k in range(expected_sweeps)]
        if needed[-1] > int(camera_ids[camera_offset + window_frames - 1].item()):
            return False
        return set(needed) <= set(data_dict["lidar_frame_indices"][sweep_offset:].tolist())

    def _keep_start_phase_sweeps(
        self, data_dict: dict[str, Any], lidar_control: torch.Tensor, lidar_target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep only the sweeps the window needs from the opening sweep, in both rangemap clips and the IDs.

        Applied after the start is chosen and the sweeps trimmed to it, so the sweeps the packer then counts
        are the ones ``_window_start_is_covered`` checked: the opening sweep and its successors one period
        apart. A no-op without ``skip_uncovered_window_starts``.
        """
        covered = self._covered_start_period(data_dict)
        sweep_ids = data_dict.get("lidar_frame_indices")
        if covered is None or not isinstance(sweep_ids, torch.Tensor) or sweep_ids.numel() == 0:
            return lidar_control, lidar_target
        _, source_stride, expected_sweeps = covered
        first_sweep_id = int(sweep_ids[0].item())
        needed = torch.tensor(
            [first_sweep_id + k * source_stride for k in range(expected_sweeps)], dtype=sweep_ids.dtype
        )  # [T_win]
        keep = torch.isin(sweep_ids, needed)  # [T]
        if bool(keep.all()):
            return lidar_control, lidar_target
        for sweep_id_key in ("lidar_frame_indices", "hdmap_frame_indices"):
            ids = data_dict.get(sweep_id_key)
            if isinstance(ids, torch.Tensor) and ids.numel() == keep.numel():
                data_dict[sweep_id_key] = ids[keep]
        return lidar_control[:, keep], lidar_target[:, keep]

    def _first_covered_window_start(self, data_dict: dict[str, Any], window_start: tuple[int, int]) -> tuple[int, int]:
        """The first shared camera/sweep start whose fixed or exact window is covered, else ``window_start``."""
        camera_ids = data_dict.get("frame_indices")
        sweep_ids = data_dict.get("lidar_frame_indices")
        if not (isinstance(camera_ids, torch.Tensor) and isinstance(sweep_ids, torch.Tensor)):
            return window_start
        camera_index_of_id = {int(frame_id): index for index, frame_id in enumerate(camera_ids.tolist())}
        for sweep_offset, sweep_id in enumerate(sweep_ids.tolist()):
            camera_offset = camera_index_of_id.get(int(sweep_id))
            if camera_offset is not None and self._window_start_is_covered(data_dict, camera_offset, sweep_offset):
                return camera_offset, sweep_offset
        return window_start

    def _draw_sensor_combination(self, radar_available: bool) -> str | None:
        """One of :data:`SENSOR_COMBINATIONS`, among those this sample can carry; None if none weighs anything."""
        assert self.sensor_combination_weights is not None
        candidates = [
            (name, weight)
            for name, weight in self.sensor_combination_weights.items()
            if weight > 0 and (radar_available or not name.endswith("radar"))
        ]
        if not candidates:
            return None
        return random.choices([name for name, _ in candidates], weights=[weight for _, weight in candidates])[0]

    def _draw_camera_frame_stride(self) -> int:
        """This sample's camera frame stride: 1 without weights, and no draw unless two strides weigh anything."""
        if self.camera_frame_stride_weights is None:
            return 1
        candidates = [(stride, weight) for stride, weight in self.camera_frame_stride_weights.items() if weight > 0]
        if len(candidates) == 1:
            return candidates[0][0]
        return random.choices([stride for stride, _ in candidates], weights=[weight for _, weight in candidates])[0]

    def _skip_radar(self, reason: str, data_dict: dict[str, Any]) -> None:
        """Log why this sample trains without its radar, which it keeps as a camera + LiDAR sample."""
        log.warning(
            f"{type(self).__name__}: radar withheld ({reason}); sample_key={data_dict.get('__key__')}, "
            f"url={data_dict.get('__url__')}",
            rank0_only=False,
        )

    def _exact_window_error(self, data_dict: dict[str, Any], camera_frames: int, lidar_frames: int) -> str | None:
        """Require the same complete, regular sensor clock for every self-forcing sample."""
        if self.exact_camera_frames is None:
            return None
        if camera_frames != self.exact_camera_frames:
            return f"exact aligned window needs {self.exact_camera_frames} camera frames, got {camera_frames}"
        camera_fps = data_dict.get("fps")
        if camera_fps is None:
            return "exact aligned window requires camera fps"
        fps = float(camera_fps.reshape(-1)[0].item() if isinstance(camera_fps, torch.Tensor) else camera_fps)
        sweep_period = round(fps / self.lidar_fps)
        if sweep_period < 1 or not ExtractFramesAndCaptions._fps_matches(fps, sweep_period * self.lidar_fps):
            return "exact aligned window requires an integral camera/LiDAR frame-rate ratio"
        expected_sweeps = 1 + (camera_frames - 1) // sweep_period
        if lidar_frames != expected_sweeps:
            return f"exact aligned window needs {expected_sweeps} LiDAR sweeps, got {lidar_frames}"
        camera_ids = data_dict["frame_indices"][:camera_frames].tolist()
        if len(camera_ids) != camera_frames:
            return "exact aligned window has incomplete camera frame IDs"
        stride = camera_ids[1] - camera_ids[0] if camera_frames > 1 else 1
        if stride < 1 or camera_ids != [camera_ids[0] + index * stride for index in range(camera_frames)]:
            return "exact aligned window has irregular camera frame IDs"
        expected_ids = [camera_ids[0] + index * stride * sweep_period for index in range(expected_sweeps)]
        for key in ("lidar_frame_indices", "hdmap_frame_indices"):
            ids = data_dict.get(key)
            if not isinstance(ids, torch.Tensor) or ids[:lidar_frames].tolist() != expected_ids:
                return f"exact aligned window has incomplete or irregular {key}"
        return None

    @staticmethod
    def _sync_window_start(data_dict: dict[str, Any]) -> tuple[int, int] | None:
        """Leading camera frames and sweeps to drop so both streams start at the same instant.

        Sweeps exist only on the frame IDs where the LiDAR fired, one every 3 frames on a
        30 fps clock, so a camera window that opens between two sweeps leaves the streams up
        to one sweep period apart — an offset the shared mRoPE origin would silently absorb.
        Starting both on a frame ID they share makes the whole timeline exact, not just the
        first frame, since from there the two periods stay in lockstep. Returns ``None`` when
        the IDs are missing or the two streams share no frame at all.
        """
        return _sync_sensor_window_start(data_dict, "lidar_frame_indices")

    @staticmethod
    def _num_sweeps_within_camera_window(
        data_dict: dict[str, Any],
        num_camera_frames_kept: int,
        num_sweeps: int,
    ) -> int:
        """Count the sweeps that fall inside the kept camera window.

        Both streams are keyed by source-frame ID on the camera clock, so the comparison is
        exact. ``_sync_window_start`` has already dropped the sample if either ID tensor is
        missing.
        """
        return _num_sensor_frames_within_camera_window(
            data_dict, num_camera_frames_kept, num_sweeps, "lidar_frame_indices"
        )

    def _sample_num_camera_condition_latents(self, camera_latent_frames: int) -> int:
        if self.normalized_conditioning_config is None:
            return 0
        sampled = random.choices(
            list(self.normalized_conditioning_config),
            weights=list(self.normalized_conditioning_config.values()),
        )[0]
        return min(sampled, max(camera_latent_frames - 1, 0))

    @staticmethod
    def _num_camera_views(data_dict: dict[str, Any]) -> int:
        return _num_camera_views(data_dict)

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        from cosmos_framework.data.sequence_packing import SequencePlan

        camera_target = data_dict.get("video")
        camera_control = data_dict.get(self.control_key)
        lidar_control = data_dict.get("hdmap_range")
        lidar_target = data_dict.get("lidar_range")
        if not all(
            isinstance(value, torch.Tensor) for value in (camera_control, camera_target, lidar_control, lidar_target)
        ):
            _drop_sample(self, f"missing one of video/{self.control_key}/hdmap_range/lidar_range", data_dict)
            return None
        if camera_control.shape[1] != camera_target.shape[1]:
            _drop_sample(
                self,
                f"unaligned camera clips: {camera_control.shape[1]} control vs {camera_target.shape[1]} target frames",
                data_dict,
            )
            return None
        if lidar_control.shape[1] != lidar_target.shape[1]:
            _drop_sample(
                self,
                f"unaligned LiDAR clips: {lidar_control.shape[1]} control vs {lidar_target.shape[1]} target sweeps",
                data_dict,
            )
            return None
        # Radar is optional per row: ExtractRadarTransferWindow(optional=True, defer_decode=True) leaves
        # a decode plan only for a row with usable scans in the camera window. Like the cameras, which
        # decode only the frames they chose, the grids are decoded further down, for the scans the
        # window keeps, and only when the draw keeps radar.
        radar_plan = data_dict.get(RADAR_DECODE_PLAN_KEY)
        if self.carries_radar and radar_plan is None and "radar_grid" in data_dict:
            raise ValueError(
                f"{type(self).__name__} reads radar from ExtractRadarTransferWindow(defer_decode=True), "
                "but this sample carries decoded grids, which it would never use."
            )
        radar_available = self.carries_radar and isinstance(radar_plan, RadarDecodePlan)
        scan_ambiguity: torch.Tensor | None = None
        scan_video_frames: torch.Tensor | None = None
        if radar_available:
            assert isinstance(radar_plan, RadarDecodePlan)
            scan_ambiguity = _radar_scan_ambiguity(data_dict, radar_plan.num_scans)  # [T] or None
            if self.radar_scan_time_positions:
                scan_video_frames = JointCamRadarToTrainingFormat._scan_video_frames(
                    data_dict, radar_plan.num_scans
                )  # [T] or None
                if scan_video_frames is None:
                    self._skip_radar(f"radar_scan_time_positions needs {RADAR_SCAN_VIDEO_FRAME_KEY}", data_dict)
                    radar_available = False

        n_views = self._num_camera_views(data_dict)
        if n_views < 1:
            _drop_sample(self, f"nonpositive sample_n_views {n_views}", data_dict)
            return None
        if camera_target.shape[1] % n_views != 0:
            _drop_sample(
                self,
                f"camera-major length {camera_target.shape[1]} is not divisible by sample_n_views={n_views}",
                data_dict,
            )
            return None
        frames_per_view = camera_target.shape[1] // n_views
        if radar_available:
            camera_ids = data_dict.get("view_indices_selection")
            if not isinstance(camera_ids, torch.Tensor) or camera_ids.numel() != n_views:
                # No placeholder ids for radar: mask.radar_visible_cameras reads them, and the
                # stand-in zeros below would call every camera the front-wide one, which radar may see.
                self._skip_radar(f"view_indices_selection does not name the sample's {n_views} cameras", data_dict)
                radar_available = False

        window_start = self._sync_window_start(data_dict)
        if window_start is None:
            _drop_sample(self, "camera frames and sweeps share no source-frame ID", data_dict)
            return None
        camera_fps = data_dict.get("fps")
        if camera_fps is None:
            _drop_sample(self, "missing camera fps", data_dict)
            return None
        camera_fps = float(camera_fps.reshape(-1)[0].item() if isinstance(camera_fps, torch.Tensor) else camera_fps)
        if camera_fps <= 0:
            _drop_sample(self, f"nonpositive camera fps {camera_fps}", data_dict)
            return None
        if self.skip_uncovered_window_starts:
            window_start = self._first_covered_window_start(data_dict, window_start)
        camera_offset, sweep_offset = window_start
        # Drawn once the window can open; ``camera_fps`` stays the decoded source rate below, which
        # the radar anchor's lag bound is measured in.
        stride = self._draw_camera_frame_stride()
        scan_offset = 0
        if radar_available and self.radar_scan_time_positions:
            # Each scan carries its own time, so radar needs no shared opening: the window opens where the camera +
            # LiDAR sync opens it, and the front keeps its scans from the first one filed under that frame on.
            opening_id = int(data_dict["frame_indices"][camera_offset].item())
            scan_offset = int((data_dict["radar_frame_indices"] < opening_id).sum().item())
            if scan_offset >= int(data_dict["radar_frame_indices"].numel()):
                self._skip_radar("no front radar scan on or after the camera + LiDAR opening", data_dict)
                radar_available = False
        elif radar_available:
            radar_start = _rgb_anchored_radar_start(
                data_dict,
                camera_fps,
                self.radar_fps,
                frames_kept=lambda camera_index: self._camera_frames_kept(
                    _strided_frame_count(frames_per_view - camera_index, stride)
                ),
                start_allowed=lambda camera_index, sweep_index: self._window_start_is_covered(
                    data_dict, camera_index, sweep_index
                ),
            )
            if radar_start is None:
                self._skip_radar(
                    "no sweep frame that fills the window has a radar scan within one radar period after it", data_dict
                )
                radar_available = False
            else:
                camera_offset, sweep_offset, scan_offset = radar_start
        if camera_offset >= frames_per_view:
            _drop_sample(self, f"camera sync offset {camera_offset} is past {frames_per_view} frames/view", data_dict)
            return None
        # Frames each view keeps from the opening on; a stride keeps every stride-th of them, so
        # the window spans the same source frames at either rate.
        remaining = _strided_frame_count(frames_per_view - camera_offset, stride)
        lidar_control = lidar_control[:, sweep_offset:]
        lidar_target = lidar_target[:, sweep_offset:]
        # The ID tensors define the window the tail trim measures, so they move first.
        data_dict["frame_indices"] = data_dict["frame_indices"][camera_offset::stride]
        if stride != 1:
            # The kept frames run at the source rate over the stride: the caption's duration and
            # fps text, and the camera's mRoPE spacing, read the rate from these keys.
            for rate_key in ("fps", "conditioning_fps"):
                if rate_key in data_dict:
                    data_dict[rate_key] = data_dict[rate_key] / stride
        for sweep_id_key in ("lidar_frame_indices", "hdmap_frame_indices"):
            sweep_ids = data_dict.get(sweep_id_key)
            if isinstance(sweep_ids, torch.Tensor):
                data_dict[sweep_id_key] = sweep_ids[sweep_offset:]
        lidar_control, lidar_target = self._keep_start_phase_sweeps(data_dict, lidar_control, lidar_target)
        if radar_available:
            if scan_ambiguity is not None:
                scan_ambiguity = scan_ambiguity[scan_offset:]  # [T]
            if scan_video_frames is not None:
                scan_video_frames = scan_video_frames[scan_offset:]  # [T]
            data_dict["radar_frame_indices"] = data_dict["radar_frame_indices"][scan_offset:]  # [T]
            # The per-scan ego speed moves with the scans it describes (the surround rows below read it on these IDs).
            ego_speed = data_dict.get(RADAR_EGO_SPEED_KEY)
            if isinstance(ego_speed, torch.Tensor):
                data_dict[RADAR_EGO_SPEED_KEY] = ego_speed[scan_offset:]  # [T]

        camera_frames = self._camera_frames_to_keep(remaining)
        if self.fixed_camera_frames is not None:
            if camera_frames < self.fixed_camera_frames:
                _drop_sample(self, "insufficient synchronized camera coverage for the fixed window", data_dict)
                return None
            camera_frames = self.fixed_camera_frames
        if self.exact_camera_frames is not None:
            camera_frames = min(camera_frames, self.exact_camera_frames)
        lidar_frames = self._num_sweeps_within_camera_window(data_dict, camera_frames, int(lidar_target.shape[1]))
        exact_window_error = self._exact_window_error(data_dict, camera_frames, lidar_frames)
        if exact_window_error is not None:
            _drop_sample(self, exact_window_error, data_dict)
            return None
        # Keep camera_frames frames of every view, every stride-th from camera_offset. Each trimmed clip replaces its
        # decoded clip in data_dict right away, so the decoded clip can be freed before the next one is cut.
        camera_control = slice_camera_major_frames(camera_control, n_views, camera_offset, camera_frames, stride=stride)
        data_dict[self.control_key] = camera_control
        camera_target = slice_camera_major_frames(camera_target, n_views, camera_offset, camera_frames, stride=stride)
        data_dict["video"] = camera_target
        lidar_control = lidar_control[:, :lidar_frames]
        lidar_target = lidar_target[:, :lidar_frames]
        radar_frames = 0
        if radar_available:
            assert isinstance(radar_plan, RadarDecodePlan)
            radar_frames = _num_sensor_frames_within_camera_window(
                data_dict, camera_frames, radar_plan.num_scans - scan_offset, "radar_frame_indices"
            )
            if scan_ambiguity is not None:
                scan_ambiguity = scan_ambiguity[:radar_frames]  # [T]
            if scan_video_frames is not None:
                scan_video_frames = scan_video_frames[:radar_frames]  # [T]
                # The window count keeps at least one scan; under measured times it must be filed under a kept frame.
                last_kept_id = int(data_dict["frame_indices"][camera_frames - 1].item())
                if int(data_dict["radar_frame_indices"][radar_frames - 1].item()) > last_kept_id:
                    self._skip_radar("no front radar scan inside the kept camera window", data_dict)
                    radar_available = False
                    radar_frames = 0
        # Describe the final aligned camera clip before packing changes ``video``
        # and ``image_size`` into per-modality item lists. Apply metadata once so
        # string captions retain the established duration-then-resolution order.
        caption_data = dict(data_dict)
        caption_data["video"] = camera_target  # [C,V*T,H,W]
        caption_data["num_video_frames_per_view"] = camera_frames
        for augmentor in self.caption_augmentors:
            updated_caption_data = augmentor(caption_data)
            if updated_caption_data is None:
                return None
            caption_data = updated_caption_data
        if self.caption_augmentors:
            data_dict["ai_caption"] = caption_data["ai_caption"]

        if self.fixed_camera_frames is not None:
            sweep_ids = data_dict["lidar_frame_indices"][:lidar_frames]  # [T_lidar]
            source_stride = round(camera_fps / self.lidar_fps)
            expected_sweeps = self._fixed_window_sweeps(camera_frames, camera_fps, source_stride)
            if lidar_frames != expected_sweeps or not torch.all(sweep_ids[1:] - sweep_ids[:-1] == source_stride):
                _drop_sample(self, "incomplete LiDAR coverage for the fixed synchronized window", data_dict)
                return None

        camera_height, camera_width = self.camera_resolution_hw
        camera_size = torch.tensor([camera_height, camera_width, camera_height, camera_width], dtype=torch.float)

        camera_latent_frames = 1 + (camera_frames - 1) // self.camera_temporal_compression_factor
        # View completion replaces the temporal prefix rather than adding to it: the known
        # cameras are clean for their whole clip, so there is no partial prefix left to draw.
        # Both the probability and the view count are guarded so a single-camera sample falls
        # back to the temporal mix, and so a run with the feature off never touches the RNG.
        condition_view_indexes: list[int] = []
        use_view_completion = (
            self.rgb_view_completion_probability > 0
            and n_views >= 2
            and random.random() < self.rgb_view_completion_probability
        )
        if use_view_completion:
            # All views clean is opt-in; the default bound keeps the existing RNG stream.
            max_condition_views = n_views if self.rgb_view_completion_allows_all_views else n_views - 1
            num_condition_views = random.randint(1, max_condition_views)
            condition_view_indexes = sorted(random.sample(range(n_views), num_condition_views))
            num_camera_condition_latents = 0
        else:
            num_camera_condition_latents = self._sample_num_camera_condition_latents(camera_latent_frames)
        # Every sensor conditions on as many clean latents as the cameras, one per sweep or scan,
        # whatever their exact capture times: an image-to-video sample gets the first image, the
        # first sweep and the first scan. ``k`` causal-VAE camera latents hold frames 0 .. 4(k - 1);
        # ``k`` sweeps span 3(k - 1) frames and ``k`` scans about 1.5(k - 1) after the first, so
        # neither runs past the clean cameras. The exception is a first scan that lands after the
        # window opening (up to one frame on the grid, which places it at the first instant anyway;
        # up to about two frames under radar_scan_time_positions, where it keeps its measured time).
        num_lidar_condition_sweeps = min(num_camera_condition_latents, max(lidar_frames - 1, 0))
        num_radar_condition_scans = min(num_camera_condition_latents, max(radar_frames - 1, 0))

        camera_target_condition = list(range(num_camera_condition_latents))
        lidar_target_condition = list(range(num_lidar_condition_sweeps))

        # LiDAR is either one more generated stream or one more conditioning signal, drawn per
        # sample so one run can train both. The default of 0.0 short-circuits before the draw,
        # so runs that never asked for conditioning LiDAR keep the old behavior *and* the old
        # RNG stream. The camera target keeps at least one noisy latent -- view completion
        # conditions a proper subset of views unless ``rgb_view_completion_allows_all_views``,
        # and the temporal prefix is capped at ``camera_latent_frames - 1``. An all-view
        # completion is checked once the generated sensors are known, below.
        lidar_is_conditioning = (
            self.lidar_conditioning_probability > 0 and random.random() < self.lidar_conditioning_probability
        )
        if lidar_is_conditioning:
            # The sweep count is an upper bound on the LiDAR VAE's latent count, and the packer
            # keeps only indexes inside each item's latent range, so this marks every latent of
            # the target clean without needing the LiDAR compression factor here.
            lidar_target_condition = list(range(lidar_frames))

        # Drop only the temporal target prefix, preserving RGB conditioning and the full
        # HD-map control. Whole-clip LiDAR conditioning is a separate task. The default
        # and T2V samples without a prefix consume no additional random draw.
        if (
            not lidar_is_conditioning
            and lidar_target_condition
            and self.lidar_prefix_dropout_rate > 0
            and random.random() < self.lidar_prefix_dropout_rate
        ):
            lidar_target_condition = []

        view_indices_selection = data_dict.get("view_indices_selection")
        if not isinstance(view_indices_selection, torch.Tensor) or view_indices_selection.numel() != n_views:
            view_indices_selection = torch.zeros(n_views, dtype=torch.int64)
        view_indices = data_dict.get("view_indices")
        expected_view_index_len = n_views * frames_per_view
        if isinstance(view_indices, torch.Tensor) and view_indices.numel() == expected_view_index_len:
            view_indices = view_indices.reshape(n_views, frames_per_view)[:, camera_offset::stride][
                :, :camera_frames
            ].reshape(-1)
        else:
            view_indices = view_indices_selection.repeat_interleave(camera_frames)

        # Dropping means this sample carries no LiDAR at all -- neither the HD-map range
        # control nor the sweeps it would have generated -- so it trains as one of the
        # camera-only samples the recipe already handles, rather than as a sample asked to
        # invent a sweep from nothing. ``has_lidar`` and the LiDAR conditioning indexes below
        # follow, and the packer costs it no LiDAR tokens.
        #
        # Decided here rather than before the slicing above so a dropped sample's camera half
        # is exactly the one it would have had: the sweeps still pick the window both sensors
        # share, and a sample the sync would have rejected is still rejected. The two
        # populations then differ by the missing sensor alone.
        #
        # Withheld as an empty item list rather than a missing key, because the collate
        # function builds each key by appending from the rows that carry it, so a key that
        # some rows omit stops lining up with its samples. ``multiview_collate_fn`` drops the
        # key once every row in a batch is empty, which is the form the model reads.
        if self.sensor_combination_weights is None:
            keep_lidar = self.lidar_dropout_rate == 0.0 or random.random() >= self.lidar_dropout_rate
            keep_radar = False
        else:
            combination = self._draw_sensor_combination(radar_available)
            if combination is None:
                _drop_sample(self, "no sensor combination this sample can carry has a positive weight", data_dict)
                return None
            keep_lidar = combination in ("camera_lidar", "camera_lidar_radar")
            keep_radar = combination in ("camera_radar", "camera_lidar_radar")
        radar_control: torch.Tensor | None = None
        radar_target: torch.Tensor | None = None
        if keep_radar:
            assert isinstance(radar_plan, RadarDecodePlan)
            try:
                radar_control, radar_target = radar_plan.decode(scan_offset, scan_offset + radar_frames)  # [C,T,H,W]
            except Exception as error:
                self._skip_radar(f"decode failed ({error})", data_dict)
                keep_radar = False
        surround_source = data_dict.pop(SURROUND_RADAR_SOURCE_KEY, None)
        surround_clips: list[SurroundSensorClip] = []
        if keep_radar and self.surround_radar_sensors:
            # Every radar sample carries every configured sensor: a corner that cannot be built drops the sample.
            if not isinstance(surround_source, SurroundRadarSource):
                _drop_sample(self, "surround radar: the row's corner inputs are missing", data_dict)
                return None
            try:
                surround_clips = surround_source.build(data_dict["frame_indices"][:camera_frames], camera_fps / stride)
            except Exception as error:  # noqa: BLE001 - one undecodable corner drops the sample, logged, like any bad clip
                _drop_sample(self, f"surround radar: corner build failed ({error})", data_dict)
                return None
            for clip in surround_clips:  # every sensor keeps at least one generated scan
                num_radar_condition_scans = min(num_radar_condition_scans, max(clip.num_scans() - 1, 0))
        radar_target_condition = list(range(num_radar_condition_scans))
        # As for LiDAR: the whole radar clip clean instead of generated, drawn only for a sample
        # that keeps its radar, so a run without it keeps its RNG stream.
        if keep_radar and self.radar_conditioning_probability > 0:
            if random.random() < self.radar_conditioning_probability:
                # The radar VAE does not compress time, so this marks every latent clean (of every sensor).
                radar_target_condition = list(range(max([radar_frames, *(c.num_scans() for c in surround_clips)])))
        # An all-view completion leaves the cameras nothing to generate, so it needs a generated
        # sensor. Without one, a random camera returns to the target and the sample trains as an
        # ordinary view completion. With surround radar, radar counts as generated when any of its
        # sensors (front or corner) keeps a scan outside the clean prefix.
        lidar_generated = keep_lidar and not lidar_is_conditioning
        radar_generated = keep_radar and any(
            len(radar_target_condition) < num_scans
            for num_scans in (radar_frames, *(clip.num_scans() for clip in surround_clips))
        )
        if len(condition_view_indexes) == n_views:
            if not (lidar_generated or radar_generated):
                condition_view_indexes.remove(random.choice(condition_view_indexes))
        # Camera 50/50: the whole camera clean (given) on this share of radar samples, generated otherwise.
        # Never combined with view completion (the constructor refuses both), so the guard above draws
        # nothing on a camera 50/50 recipe and the draw order is the pin's: radar prefix, camera 50/50,
        # then the control-dropout draw below.
        camera_clean = keep_radar and self.camera_clean_probability == 1.0
        if keep_radar and 0.0 < self.camera_clean_probability < 1.0:
            camera_clean = random.random() < self.camera_clean_probability
        # Every sample keeps a generated stream: a whole-clean camera needs a generated LiDAR or radar, so on a sample
        # whose LiDAR and radar are both given (whole-clip conditioning) the camera stays generated -- the sample
        # trains as the sensor-conditioned camera task, as it does without camera 50/50. The decision comes after
        # the draw above, so the RNG stream is the same either way.
        if camera_clean and not (lidar_generated or radar_generated):
            camera_clean = False
        if camera_clean:
            camera_target_condition = list(range(camera_latent_frames))
        # RGB-to-sensor: every camera clean for its whole clip, so only the LiDAR and/or radar the
        # sample generates are targets. Drawn only for a sample that generates a sensor, so the
        # rate is one over those samples, and a run with the feature off never touches the RNG.
        # Like a view completion, a generated sensor then starts from no clean prefix.
        if self.rgb_to_sensor_probability > 0:
            if (lidar_generated or radar_generated) and random.random() < self.rgb_to_sensor_probability:
                condition_view_indexes = list(range(n_views))
                camera_target_condition = []
                if lidar_generated:
                    lidar_target_condition = []
                if radar_generated:
                    radar_target_condition = []
        # One decision for the whole rig and all modalities, after alignment/conditioning.
        # The default consumes no RNG draw, preserving existing transfer runs exactly.
        keep_control = self.control_dropout_rate == 0.0 or random.random() >= self.control_dropout_rate
        data_dict.update(
            video=[camera_control, camera_target] if keep_control else [camera_target],  # items: [C,V*T,H,W]
            lidar=([lidar_control, lidar_target] if keep_control else [lidar_target]) if keep_lidar else [],
            image_size=[camera_size] * (2 if keep_control else 1),  # items: [4]
            num_frames=camera_frames,
            num_video_frames_per_view=torch.tensor(camera_frames, dtype=torch.int64),
            sample_n_views=torch.tensor(n_views, dtype=torch.int64),
            view_indices=view_indices.to(dtype=torch.int64),
            view_indices_selection=view_indices_selection.to(dtype=torch.int64),
            dataset_name="joint_cam_lidar_transfer",
        )
        if self.sensor_combination_weights is not None:
            # Lists on every sample, empty when withheld: a pack mixes samples with and without
            # radar, and its collation lines a key up by sample only when every sample holds it.
            radar_items: list[torch.Tensor] = []
            if keep_radar:
                assert radar_control is not None and radar_target is not None
                radar_items = [radar_control, radar_target] if keep_control else [radar_target]  # items: [C,T,H,W]
            data_dict["radar"] = radar_items
            # One A row per radar item: the map control and the target share the scans' A.
            data_dict[RADAR_ITEM_AMBIGUITY_KEY] = (
                [scan_ambiguity.clone() for _ in radar_items] if scan_ambiguity is not None else []
            )
            if self.surround_radar_sensors:
                # Per-item rows on every sample (empty when radar is withheld), as for "radar".
                for row_key in (
                    *RADAR_ITEM_SENSOR_ROW_KEYS,
                    RADAR_ITEM_EGO_SPEED_KEY_SURROUND,
                    RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND,
                ):
                    data_dict[row_key] = []
            if surround_clips:
                if scan_ambiguity is None:
                    _drop_sample(
                        self, "surround radar: the front radar carries no per-scan Doppler ambiguity", data_dict
                    )
                    return None
                front_ids = data_dict["radar_frame_indices"][:radar_frames]  # [T]
                front_scan_seconds: torch.Tensor | None = None
                first_camera_frame_id: float | None = None
                if self.radar_scan_time_positions:
                    assert scan_video_frames is not None
                    # The reference the corners were built from: the first kept camera frame.
                    first_camera_frame_id = float(data_dict["frame_indices"][0].item())
                    front_scan_seconds = scan_seconds_from_camera_frames(scan_video_frames, first_camera_frame_id)
                try:
                    surround = surround_radar_items(
                        radar_items,
                        scan_ambiguity,
                        front_ids,
                        surround_clips,
                        keep_control=keep_control,
                        front_scan_seconds=front_scan_seconds,
                        first_camera_frame_id=first_camera_frame_id,
                    )
                except ScanTimeReferenceMismatch as error:  # the radars' times disagree on the reference: drop it
                    _drop_sample(self, f"surround radar: {error}", data_dict)
                    return None
                front_speed = data_dict.get(RADAR_EGO_SPEED_KEY)
                surround[RADAR_ITEM_EGO_SPEED_KEY_SURROUND] = surround_ego_speed_rows(
                    front_ids, front_speed[:radar_frames] if isinstance(front_speed, torch.Tensor) else None, surround
                )
                data_dict.update(surround)
            # Per-scan scoring metadata is not carried: only radar samples could hold it.
            for scan_key in ("radar_frame_indices", "map_frame_indices", RADAR_EGO_SPEED_KEY):
                data_dict.pop(scan_key, None)
        if self.enable_per_camera_vae_encoding:
            data_dict["enable_per_camera_vae_encoding"] = True
        # The streams above are the only copies the packer needs; leaving the per-stream
        # keys in place would send a second copy of every clip through collation.
        for consumed_key in (
            self.control_key,
            "hdmap_range",
            "lidar_range",
            "map_grid",
            "radar_grid",
            RADAR_DECODE_PLAN_KEY,
            RADAR_SCAN_AMBIGUITY_KEY,
            RADAR_SCAN_VIDEO_FRAME_KEY,
            SURROUND_RADAR_SOURCE_KEY,
        ):
            data_dict.pop(consumed_key, None)
        data_dict["frame_indices"] = data_dict["frame_indices"][:camera_frames]
        for sweep_id_key in ("lidar_frame_indices", "hdmap_frame_indices"):
            sweep_ids = data_dict.get(sweep_id_key)
            if isinstance(sweep_ids, torch.Tensor):
                data_dict[sweep_id_key] = sweep_ids[:lidar_frames]
        data_dict.setdefault("ai_caption", "")
        data_dict.setdefault("selected_caption_type", "transfer_caption")

        data_dict["sequence_plan"] = SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=keep_lidar,
            has_radar=keep_radar,
            # Each stream is [control, target] or [target], so the packer's positional
            # convention already says which item is generated: every item but the last is
            # clean throughout, and the last carries the clean prefix named here.
            condition_frame_indexes_vision=camera_target_condition,
            # Whole known cameras, unioned with the temporal prefix above at pack time. Empty
            # unless this sample drew view completion.
            condition_view_indexes_vision=condition_view_indexes,
            condition_frame_indexes_lidar=lidar_target_condition if keep_lidar else [],
            condition_frame_indexes_radar=radar_target_condition if keep_radar else [],
            # Per-sample caption rule for the radar items; None leaves it to the model's mask config.
            radar_attends_captions=self.radar_attends_captions if keep_radar else None,
            # One temporal origin for the whole sample: each control is frame-synced with its
            # target, and every sensor's item 0 is the same source frame, so mRoPE places the
            # camera latents, the sweeps and the scans on a single exact real-time axis.
            vision_temporal_position_groups=[0] * (2 if keep_control else 1),
            # Surround radar: each sensor's [map, radar] (or [radar] under control dropout) is one group, and the
            # control / target rule applies per group (packer, roles, inference extraction).
            radar_items_per_sensor=(2 if keep_control else 1) if surround_clips else None,
            radar_sensor_names=[FRONT_SENSOR_NAME, *(clip.name for clip in surround_clips)] if surround_clips else None,
        )
        return data_dict


@attrs.frozen
class RadarDecodePlan:
    """One radar clip's scans in the camera window, chosen from its manifest and decoded on demand.

    The radar counterpart of the cameras' :class:`_VideoDecodePlan`: a sample picks what it keeps
    before paying for the grids, which for a full window are ~5 GB per row. ``scan_files`` names the
    window's scans in time order; :meth:`decode` reads any contiguous run of them.
    """

    tar_bytes: bytes = attrs.field(repr=False)
    scan_files: tuple[str, ...]
    upside_down: bool
    # The grids' dtype: see ``ExtractRadarTransferWindow``'s ``grid_dtype``.
    dtype: torch.dtype = torch.float32

    @property
    def num_scans(self) -> int:
        return len(self.scan_files)

    def decode(self, start: int = 0, stop: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The HD-map control and the radar target of scans ``start:stop``, each ``[6,T,H,W]``, upright."""
        map_grid, radar_grid = decode_radar_scan_grids(
            self.tar_bytes, self.scan_files[start:stop], modalities=("map", "radar"), dtype=self.dtype
        )  # [6,T,H,W] each
        if self.upside_down:
            map_grid = undo_upside_down_mount(map_grid)
            radar_grid = undo_upside_down_mount(radar_grid)
        return map_grid, radar_grid


class ExtractRadarTransferWindow(Augmentor):
    """Decode one radar clip tar into the HD-map control and the radar target.

    One tar carries both signals: every packed scan holds the sensor return and the HD-map
    raster that was rasterized from the same cycle, so reading it as ``modality="map"`` gives
    the control and as ``modality="radar"`` gives the target. One scan list, read once from the
    manifest, drives both, so they are frame-aligned by construction -- which is why radar needs no
    counterpart to :class:`AlignLidarClips`.

    Scans are selected by the ``camera_frame_id`` each one records, over the inclusive span of
    the camera window :class:`ExtractFramesAndCaptions` already chose. The ARS 620 cycles at
    ~20 Hz against the 30 fps camera clock, so those ids are non-contiguous -- a 0..30 window
    yields ids like 2, 3, 5, 6, 8, 9 -- and neither a fixed stride nor a scan per camera frame
    may be assumed. Radar is not resampled: the N scans inside the window become N latent
    frames, since the radar VAE does not compress time.

    Writes ``radar_grid``/``map_grid`` at the tar's native grid size plus the camera frame ids
    found, as ``radar_frame_indices`` and ``map_frame_indices``, and the scans' Doppler ambiguity
    ``A`` ``[T]`` (m/s) as ``RADAR_SCAN_AMBIGUITY_KEY``. With ``defer_decode`` it writes a
    :class:`RadarDecodePlan` at ``RADAR_DECODE_PLAN_KEY`` instead of the two grids, for a formatter
    that decodes only the scans its sample keeps, and only if it keeps radar.

    ``scan_video_frames`` also writes each scan's unrounded camera-frame position (the manifest's
    ``video_frame``) as ``RADAR_SCAN_VIDEO_FRAME_KEY``, for recipes that place scans by their real
    time. A clip whose manifest lacks it is dropped.

    ``mount_correction`` rolls both rasters upright on the clips whose radar is mounted
    upside down, which is 29% of MADS. The rasterizer paints returns in the raw sensor frame
    and the HD map through ``inv(sensor_to_rig)``, so on those clips control and target agree
    with each other but both read mirrored against the camera -- and the camera is the other
    half of this sample. Detection reads the rig at ``SOURCE_RIG_JSON_KEY``, which
    :class:`LoadMadsCameraGeometry` supplies; a clip whose mount cannot be determined is
    dropped rather than trained mirrored. The correction is exact only at the tar's native
    grid, which is what this augmentor emits.

    ``optional`` serves a pool where only some rows carry radar: a row without the radar key
    passes through untouched, and one whose scans cannot be read or whose mount cannot be
    determined passes through without radar instead of being dropped, so it still trains as a
    sample of the other sensors. Either way the log keeps a running count of such clips per
    worker.

    ``preserve_unposed_radar`` keeps an unflipped native radar raster when mount detection
    cannot read the rig, recording ``radar_mount_unavailable`` so unified CaPE can fall back
    at the whole-sample pose gate instead of dropping the radar media.

    ``grid_dtype`` is the grids' dtype. The radar tokenizer casts its input to its own dtype
    before anything else, so a recipe that encodes radar in bf16 can decode in bf16: the
    encoder sees the same values, and each grid takes half the host memory.
    """

    def __init__(
        self,
        radar_key: str = RADAR_BEV_KEY,
        mount_correction: bool = False,
        optional: bool = False,
        defer_decode: bool = False,
        scan_video_frames: bool = False,
        grid_dtype: torch.dtype = torch.float32,
        preserve_unposed_radar: bool = False,
    ) -> None:
        super().__init__(input_keys=[], output_keys=[])
        self.radar_key = radar_key
        self.mount_correction = mount_correction
        self.optional = optional
        self.defer_decode = defer_decode
        self.grid_dtype = grid_dtype
        self._num_unusable = 0
        self.scan_video_frames = scan_video_frames
        self.preserve_unposed_radar: bool = preserve_unposed_radar

    def _unusable(self, reason: str, data: dict[str, Any]) -> dict[str, Any] | None:
        """Drop the sample, or under ``optional`` keep it without radar; either way count the clip."""
        self._num_unusable += 1
        reason = f"{reason}; {self._num_unusable} unusable radar clips so far on this worker"
        if not self.optional:
            _drop_sample(self, reason, data)
            return None
        log.warning(
            f"{type(self).__name__}: sample kept without radar ({reason}); sample_key={data.get('__key__')}, "
            f"url={data.get('__url__')}",
            rank0_only=False,
        )
        return data

    def _upside_down(self, data: dict[str, Any]) -> tuple[bool | None, str | None]:
        """Whether this clip's radar is inverted, or ``(None, reason)`` when the rig does not say."""
        # Read rather than pop: FinalizeCameraGeometry consumes the same rig later when the
        # recipe also asked for camera geometry.
        rig_json = data.get(SOURCE_RIG_JSON_KEY)
        if not isinstance(rig_json, dict):
            return None, f"missing {SOURCE_RIG_JSON_KEY!r} for the radar mount check"
        try:
            return is_radar_upside_down(rig_json), None
        except (MissingRadarSensor, KeyError, ValueError, TypeError, AttributeError) as error:
            return None, f"radar mount undetermined ({error})"

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        raw_tar = data.pop(self.radar_key, None)
        frame_indices = data.get("frame_indices")
        if raw_tar is None and self.optional:
            return data
        if not isinstance(raw_tar, bytes):
            return self._unusable(f"missing bytes key {self.radar_key!r}", data)
        if not isinstance(frame_indices, torch.Tensor) or frame_indices.numel() == 0:
            _drop_sample(self, "missing nonempty frame_indices", data)
            return None
        try:
            scans = select_radar_scans_for_camera_window(
                load_radar_bev_manifest(raw_tar),
                min_camera_frame_id=int(frame_indices[0].item()),
                max_camera_frame_id=int(frame_indices[-1].item()),
            )
        except Exception as error:
            return self._unusable(f"no usable scans in the camera window ({error})", data)
        upside_down = False
        if self.mount_correction:
            detected, reason = self._upside_down(data)
            if detected is None:
                if not self.preserve_unposed_radar:
                    return self._unusable(str(reason), data)
                data.setdefault(CAMERA_POSE_METADATA_KEY, {})["radar_mount_unavailable"] = True
            else:
                upside_down = detected
        scan_video_frames = None
        if self.scan_video_frames:
            # Read off the scan records the plan decodes, so each time belongs to its grid.
            video_frames = [scan.get("video_frame") for scan in scans]
            try:
                scan_video_frames = torch.tensor(
                    [math.nan if value is None else float(value) for value in video_frames], dtype=torch.float64
                )  # [T]
            except (TypeError, ValueError) as error:
                return self._unusable(f"radar manifest has a non-numeric video_frame ({error})", data)
            if not bool(torch.isfinite(scan_video_frames).all()):
                return self._unusable("radar manifest has no finite video_frame for every scan", data)
        plan = RadarDecodePlan(
            tar_bytes=raw_tar,
            scan_files=tuple(str(scan["file"]) for scan in scans),
            upside_down=upside_down,
            dtype=self.grid_dtype,
        )
        if self.defer_decode:
            data[RADAR_DECODE_PLAN_KEY] = plan
        else:
            try:
                map_grid, radar_grid = plan.decode()  # [6,T,H,W] each
            except Exception as error:
                return self._unusable(f"decode failed ({error})", data)
            data["map_grid"] = map_grid
            data["radar_grid"] = radar_grid
        radar_frame_ids = [int(scan["camera_frame_id"]) for scan in scans]
        frame_id_tensor = torch.tensor(radar_frame_ids, dtype=torch.int64)
        data["map_frame_indices"] = frame_id_tensor
        data["radar_frame_indices"] = frame_id_tensor
        data[RADAR_SCAN_AMBIGUITY_KEY] = torch.tensor(
            [float(scan["doppler_ambiguity"]) for scan in scans], dtype=torch.float32
        )  # [T]
        if scan_video_frames is not None:
            data[RADAR_SCAN_VIDEO_FRAME_KEY] = scan_video_frames  # [T] float64
        ego_speed = _radar_scan_ego_speed(raw_tar, radar_frame_ids)
        if ego_speed is not None:
            data[RADAR_EGO_SPEED_KEY] = ego_speed  # [T]
        return data


def _radar_scan_manifest_values(raw_tar: bytes, camera_frame_ids: list[int], field: str) -> torch.Tensor | None:
    """Manifest ``field`` of the scans on ``camera_frame_ids`` as ``[T]`` float64, or None if any is missing.

    ``camera_frame_ids`` are the ids the radar loader returned: every manifest scan filed in their
    range, in manifest order. The scans are matched in that order rather than by id, because the
    rounded id is not unique: a late cycle can land two scans on one camera frame (about 1 in 100k
    scans), and a lookup by id would give both the second one's values. None if the manifest's
    scans over that range are not exactly those ids.
    """
    frames = [int(frame) for frame in camera_frame_ids]
    if not frames:
        return torch.zeros(0, dtype=torch.float64)
    try:
        manifest = load_radar_bev_manifest(raw_tar)
    except Exception:  # noqa: BLE001 - the caller decides whether a missing field drops the sample
        return None
    first, last = min(frames), max(frames)
    scans = [
        scan
        for scan in list_radar_scans(manifest)  # the scans the radar loader reads (flat or nested layout)
        if scan.get("camera_frame_id") is not None and first <= int(scan["camera_frame_id"]) <= last
    ]
    if [int(scan["camera_frame_id"]) for scan in scans] != frames:
        return None
    values = [scan.get(field) for scan in scans]
    if any(value is None for value in values):
        return None
    return torch.tensor([float(value) for value in values], dtype=torch.float64)


def _radar_scan_ego_speed(raw_tar: bytes, camera_frame_ids: list[int]) -> torch.Tensor | None:
    """Manifest ``ego_speed_mps`` of the scans on ``camera_frame_ids`` (``[T]``), or None if any is missing."""
    speeds = _radar_scan_manifest_values(raw_tar, camera_frame_ids, "ego_speed_mps")  # scoring metadata only
    return None if speeds is None else speeds.to(dtype=torch.float32)


def _radar_scan_ambiguity(data_dict: dict[str, Any], num_scans: int) -> torch.Tensor | None:
    """The window's per-scan Doppler ambiguity ``[T]``, or None when the sample carries none.

    Present, it must line up with the radar clips scan for scan: anything else is a broken window
    rather than a bad sample, so it raises.
    """
    ambiguity = data_dict.get(RADAR_SCAN_AMBIGUITY_KEY)
    if ambiguity is None:
        return None
    if not isinstance(ambiguity, torch.Tensor) or ambiguity.ndim != 1 or int(ambiguity.shape[0]) != num_scans:
        shape = tuple(ambiguity.shape) if isinstance(ambiguity, torch.Tensor) else type(ambiguity).__name__
        raise ValueError(
            f"{RADAR_SCAN_AMBIGUITY_KEY} must be [T] aligned with the {num_scans} radar scans, got {shape}"
        )
    return ambiguity


class JointCamRadarToTrainingFormat(Augmentor):
    """Pack camera clip(s) and one radar clip as two items on each of two streams.

    Emits ``video = [camera_control, camera_target]`` and ``radar = [map_control,
    radar_target]``, where the camera control is the RGB world-scenario/HD-map render and the
    radar control is the HD-map BEV grid. The two streams are separate modalities: each has
    its own VAE, its own projections into the sequence and its own rate -- the camera's from
    ``fps``, the radar's from ``radar_fps``. They meet on one real-time axis, so the camera's
    7.5 Hz latents and the radar's ~20 Hz scans interleave by instant.

    Camera tensors stay camera-major ``[C, V*T, H, W]``, exactly as in the joint camera +
    LiDAR recipe, and ``sample_n_views`` / ``view_indices`` are preserved so multiview
    FlexAttention still sees one view id per camera.

    Both streams are cut from the same source-frame window: ``ExtractFramesAndCaptions`` picks
    the camera frames and :class:`ExtractRadarTransferWindow` keeps the scans inside that span.
    Since the scans land only on the camera frame ids the radar cycle happened to hit, the
    window is then advanced to the first id both streams carry -- for a 0..30 camera window on
    a real clip that is camera frame 2, not frame 0 -- so item 0 of the camera and item 0 of
    the radar are the same instant and the shared mRoPE origin is exact rather than
    approximate.

    ``radar_dropout_rate`` withholds both radar items from that fraction of samples, leaving
    them camera-only transfer samples, read the same way as ``lidar_dropout_rate`` in
    :class:`JointCamLidarToTrainingFormat`.

    ``radar_scan_time_positions`` replaces the shared-frame sync with each scan's real time. The
    sync above is exact only to the rounding of ``camera_frame_id`` (a scan sits up to half a camera
    frame, 17 ms, from the frame it is filed under, and the later scans inherit the first one's
    rounding through ``index / radar_fps``). It also costs frames: when the window's first camera
    frame carries no scan, advancing to the next shared id and re-trimming to the ``1 + 4k`` grid
    drops four camera frames (29 -> 25). With the flag on, the camera window is kept whole, every
    scan :class:`ExtractRadarTransferWindow` selected is kept, and each radar item carries its
    scans' times in seconds from the first camera frame as ``RADAR_ITEM_SCAN_SECONDS_KEY``, which
    the model uses as the scans' temporal positions. The clean radar prefix keeps the reference
    count, ``round(condition_seconds * radar_fps)`` scans, so both settings draw the same prefix
    lengths. Requires ``RADAR_SCAN_VIDEO_FRAME_KEY``
    (``ExtractRadarTransferWindow(scan_video_frames=True)``).
    """

    def __init__(
        self,
        *,
        control_key: str = MULTIVIEW_CONTROL_KEY,
        camera_resolution_hw: tuple[int, int] = (720, 1280),
        camera_temporal_compression_factor: int = 4,
        radar_fps: float = DEFAULT_RADAR_FPS,
        max_camera_frames: int | None = None,
        conditioning_config: dict[int, float] | None = None,
        rgb_view_completion_probability: float = 0.0,
        radar_conditioning_probability: float = 0.0,
        enable_per_camera_vae_encoding: bool = False,
        radar_dropout_rate: float = 0.0,
        radar_scan_time_positions: bool = False,
    ) -> None:
        super().__init__([], {})
        if camera_temporal_compression_factor < 1:
            raise ValueError(
                f"camera_temporal_compression_factor must be positive, got {camera_temporal_compression_factor}"
            )
        if radar_fps <= 0:
            raise ValueError(f"radar_fps must be positive, got {radar_fps}")
        if max_camera_frames is not None and max_camera_frames < 1:
            raise ValueError(f"max_camera_frames must be positive when set, got {max_camera_frames}")
        # A rate of 1 would leave the joint recipe with no radar to generate at all, which is
        # the camera-only recipe rather than a dropout schedule.
        if not 0.0 <= radar_dropout_rate < 1.0:
            raise ValueError(f"radar_dropout_rate must be in [0, 1), got {radar_dropout_rate}")
        if not 0.0 <= rgb_view_completion_probability <= 1.0:
            raise ValueError(
                f"rgb_view_completion_probability must be in [0, 1], got {rgb_view_completion_probability}."
            )
        if not 0.0 <= radar_conditioning_probability <= 1.0:
            raise ValueError(f"radar_conditioning_probability must be in [0, 1], got {radar_conditioning_probability}.")
        if rgb_view_completion_probability > 0 and not enable_per_camera_vae_encoding:
            raise ValueError("View completion requires enable_per_camera_vae_encoding=True.")
        self.control_key = control_key
        self.camera_resolution_hw = camera_resolution_hw
        self.camera_temporal_compression_factor = camera_temporal_compression_factor
        self.radar_fps = radar_fps
        self.max_camera_frames = max_camera_frames
        self.enable_per_camera_vae_encoding = enable_per_camera_vae_encoding
        self.rgb_view_completion_probability: float = rgb_view_completion_probability
        self.radar_conditioning_probability: float = radar_conditioning_probability
        self.normalized_conditioning_config = _normalize_conditioning_config(conditioning_config)
        self.radar_dropout_rate = radar_dropout_rate
        self.radar_scan_time_positions = radar_scan_time_positions

    def _camera_frames_to_keep(self, camera_frames: int) -> int:
        """Trim each camera view to the tokenizer's ``1 + 4k`` grid and the token budget."""
        limit = camera_frames if self.max_camera_frames is None else min(camera_frames, self.max_camera_frames)
        stride = self.camera_temporal_compression_factor
        return 1 + stride * ((limit - 1) // stride)

    def _sync_window_start(self, data_dict: dict[str, Any]) -> tuple[int, int] | None:
        """Leading camera frames and scans to drop so both streams start at the same instant.

        With ``radar_scan_time_positions`` nothing is dropped: each scan carries its own time, so the
        streams need not open on a shared frame.
        """
        if self.radar_scan_time_positions:
            return 0, 0
        return _sync_sensor_window_start(data_dict, "radar_frame_indices")

    @staticmethod
    def _scan_video_frames(data_dict: dict[str, Any], num_scans: int) -> torch.Tensor | None:
        """The window's per-scan camera-frame positions ``[T]``, or None when the sample carries none."""
        video_frames = data_dict.get(RADAR_SCAN_VIDEO_FRAME_KEY)
        if video_frames is None:
            return None
        if not isinstance(video_frames, torch.Tensor) or video_frames.ndim != 1 or video_frames.numel() != num_scans:
            shape = tuple(video_frames.shape) if isinstance(video_frames, torch.Tensor) else type(video_frames).__name__
            raise ValueError(
                f"{RADAR_SCAN_VIDEO_FRAME_KEY} must be [T] aligned with the {num_scans} radar scans, got {shape}"
            )
        return video_frames

    @staticmethod
    def _scan_seconds(
        scan_video_frames: torch.Tensor, camera_frame_ids: torch.Tensor, camera_fps: float
    ) -> torch.Tensor | None:
        """Scan times ``[T]`` in seconds from the first camera frame, or None when the camera clock cannot be read.

        ``camera_fps`` is the rate of the kept frames, so a window that strides over source frames
        (``fps_downsample_factor``) runs at ``camera_fps * stride`` source frames per second, the
        axis ``video_frame`` is on. The stride is read off the window's frame ids, so it needs at
        least two of them, evenly spaced; pass the window before any trim to the token budget.
        """
        ids = camera_frame_ids.to(dtype=torch.float64)  # [F]
        if ids.numel() < 2:
            return None
        steps = ids[1:] - ids[:-1]  # [F-1]
        stride = float(steps[0].item())
        if stride <= 0 or not bool((steps == stride).all()):
            return None
        source_fps = camera_fps * stride
        return ((scan_video_frames.to(dtype=torch.float64) - ids[0]) / source_fps).to(dtype=torch.float32)  # [T]

    @staticmethod
    def _num_scans_within_camera_window(
        data_dict: dict[str, Any],
        num_camera_frames_kept: int,
        num_scans: int,
    ) -> int:
        """Count the radar scans that fall inside the kept camera window."""
        return _num_sensor_frames_within_camera_window(
            data_dict, num_camera_frames_kept, num_scans, "radar_frame_indices"
        )

    def _sample_num_camera_condition_latents(self, camera_latent_frames: int) -> int:
        if self.normalized_conditioning_config is None:
            return 0
        sampled = random.choices(
            list(self.normalized_conditioning_config),
            weights=list(self.normalized_conditioning_config.values()),
        )[0]
        return min(sampled, max(camera_latent_frames - 1, 0))

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        from cosmos_framework.data.sequence_packing import SequencePlan

        camera_target = data_dict.get("video")
        camera_control = data_dict.get(self.control_key)
        radar_control = data_dict.get("map_grid")
        radar_target = data_dict.get("radar_grid")
        items = (camera_control, camera_target, radar_control, radar_target)
        if not all(isinstance(value, torch.Tensor) for value in items):
            _drop_sample(self, f"missing one of video/{self.control_key}/map_grid/radar_grid", data_dict)
            return None
        if camera_control.shape[1] != camera_target.shape[1]:
            _drop_sample(
                self,
                f"unaligned camera clips: {camera_control.shape[1]} control vs {camera_target.shape[1]} target frames",
                data_dict,
            )
            return None
        if radar_control.shape[1] != radar_target.shape[1]:
            _drop_sample(
                self,
                f"unaligned radar clips: {radar_control.shape[1]} control vs {radar_target.shape[1]} target scans",
                data_dict,
            )
            return None
        scan_ambiguity = _radar_scan_ambiguity(data_dict, int(radar_target.shape[1]))  # [T] or None
        scan_video_frames = self._scan_video_frames(data_dict, int(radar_target.shape[1]))  # [T] or None
        if self.radar_scan_time_positions and scan_video_frames is None:
            _drop_sample(self, f"radar_scan_time_positions needs {RADAR_SCAN_VIDEO_FRAME_KEY}", data_dict)
            return None

        n_views = _num_camera_views(data_dict)
        if n_views < 1:
            _drop_sample(self, f"nonpositive sample_n_views {n_views}", data_dict)
            return None
        if camera_target.shape[1] % n_views != 0:
            _drop_sample(
                self,
                f"camera-major length {camera_target.shape[1]} is not divisible by sample_n_views={n_views}",
                data_dict,
            )
            return None
        frames_per_view = camera_target.shape[1] // n_views

        window_start = self._sync_window_start(data_dict)
        if window_start is None:
            _drop_sample(self, "camera frames and radar scans share no source-frame ID", data_dict)
            return None
        camera_offset, scan_offset = window_start
        if camera_offset >= frames_per_view:
            _drop_sample(self, f"camera sync offset {camera_offset} is past {frames_per_view} frames/view", data_dict)
            return None
        remaining = frames_per_view - camera_offset
        camera_control = slice_camera_major_frames(camera_control, n_views, camera_offset, remaining)
        camera_target = slice_camera_major_frames(camera_target, n_views, camera_offset, remaining)
        radar_control = radar_control[:, scan_offset:]
        radar_target = radar_target[:, scan_offset:]
        if scan_ambiguity is not None:
            scan_ambiguity = scan_ambiguity[scan_offset:]  # [T]
        if scan_video_frames is not None:
            scan_video_frames = scan_video_frames[scan_offset:]  # [T]
        # The ID tensors define the window the tail trim measures, so they move first.
        data_dict["frame_indices"] = data_dict["frame_indices"][camera_offset:]
        for scan_id_key in ("radar_frame_indices", "map_frame_indices", RADAR_EGO_SPEED_KEY):
            scan_ids = data_dict.get(scan_id_key)
            if isinstance(scan_ids, torch.Tensor):
                data_dict[scan_id_key] = scan_ids[scan_offset:]

        remaining_per_view = frames_per_view - camera_offset
        camera_frames = self._camera_frames_to_keep(remaining_per_view)
        radar_frames = self._num_scans_within_camera_window(data_dict, camera_frames, int(radar_target.shape[1]))
        camera_control = slice_camera_major_frames(camera_control, n_views, 0, camera_frames)
        camera_target = slice_camera_major_frames(camera_target, n_views, 0, camera_frames)
        radar_control = radar_control[:, :radar_frames]
        radar_target = radar_target[:, :radar_frames]
        if scan_ambiguity is not None:
            scan_ambiguity = scan_ambiguity[:radar_frames]  # [T]
        camera_fps = data_dict.get("fps")
        if camera_fps is None:
            _drop_sample(self, "missing camera fps", data_dict)
            return None
        camera_fps = float(camera_fps.reshape(-1)[0].item() if isinstance(camera_fps, torch.Tensor) else camera_fps)
        if camera_fps <= 0:
            _drop_sample(self, f"nonpositive camera fps {camera_fps}", data_dict)
            return None
        scan_seconds = None
        if self.radar_scan_time_positions:
            assert scan_video_frames is not None
            # The whole window, not the kept frames, so a window trimmed to one frame keeps its clock.
            scan_seconds = self._scan_seconds(
                scan_video_frames[:radar_frames], data_dict["frame_indices"], camera_fps
            )  # [T]
            if scan_seconds is None:
                _drop_sample(self, "camera frame ids are fewer than two or not evenly spaced", data_dict)
                return None

        camera_height, camera_width = self.camera_resolution_hw
        camera_size = torch.tensor([camera_height, camera_width, camera_height, camera_width], dtype=torch.float)

        camera_latent_frames = 1 + (camera_frames - 1) // self.camera_temporal_compression_factor
        # View completion replaces the temporal prefix rather than adding to it: the known
        # cameras are clean for their whole clip, so there is no partial prefix left to draw.
        condition_view_indexes: list[int] = []
        use_view_completion = (
            self.rgb_view_completion_probability > 0
            and n_views >= 2
            and random.random() < self.rgb_view_completion_probability
        )
        if use_view_completion:
            num_condition_views = random.randint(1, n_views - 1)
            condition_view_indexes = sorted(random.sample(range(n_views), num_condition_views))
            num_camera_condition_latents = 0
        else:
            num_camera_condition_latents = self._sample_num_camera_condition_latents(camera_latent_frames)
        # Give the two targets the same clean prefix in seconds rather than in frames, since a
        # camera latent spans 4/fps seconds and a radar latent spans 1/radar_fps. Counted the same
        # way under radar_scan_time_positions, so both settings draw the reference prefix lengths
        # the timing fix was trained and validated on. This count is not a physical cut-off: the
        # causal camera VAE puts frame 0 alone in latent 0, so k clean latents know frames
        # 0..4(k-1), and on real windows the clean scans include about 2-3 measured after the last
        # clean camera frame. A rule tied to measured times changes the KPI baseline, so it belongs
        # in a new recipe rather than this fix.
        condition_seconds = num_camera_condition_latents * self.camera_temporal_compression_factor / camera_fps
        num_radar_condition_scans = min(round(condition_seconds * self.radar_fps), max(radar_frames - 1, 0))

        camera_target_condition = list(range(num_camera_condition_latents))
        radar_target_condition = list(range(num_radar_condition_scans))

        # Radar is either one more generated stream or one more conditioning signal, drawn per
        # sample so one run can train both. The default of 0.0 short-circuits before the draw,
        # so runs that never asked for conditioning radar keep the old RNG stream.
        radar_is_conditioning = (
            self.radar_conditioning_probability > 0 and random.random() < self.radar_conditioning_probability
        )
        if radar_is_conditioning:
            # The radar VAE does not compress time, so the scan count is the target's latent
            # count and this marks every latent of the target clean.
            radar_target_condition = list(range(radar_frames))

        view_indices_selection = data_dict.get("view_indices_selection")
        if not isinstance(view_indices_selection, torch.Tensor) or view_indices_selection.numel() != n_views:
            # No placeholder ids: mask.radar_visible_cameras reads them, and stand-in zeros would
            # call every camera the front-wide one, which radar may see.
            _drop_sample(self, f"view_indices_selection does not name the sample's {n_views} cameras", data_dict)
            return None
        view_indices = data_dict.get("view_indices")
        expected_view_index_len = n_views * frames_per_view
        if isinstance(view_indices, torch.Tensor) and view_indices.numel() == expected_view_index_len:
            view_indices = view_indices.reshape(n_views, frames_per_view)[
                :, camera_offset : camera_offset + camera_frames
            ].reshape(-1)
        else:
            view_indices = view_indices_selection.repeat_interleave(camera_frames)

        # Dropping means this sample carries no radar at all -- neither the HD-map BEV control
        # nor the scans it would have generated -- so it trains as one of the camera-only
        # samples the recipe already handles. Decided here rather than before the slicing above
        # so a dropped sample's camera half is exactly the one it would have had, and withheld
        # as an empty item list rather than a missing key so collation keeps lining the stream
        # up with its samples.
        keep_radar = self.radar_dropout_rate == 0.0 or random.random() >= self.radar_dropout_rate
        data_dict.update(
            video=[camera_control, camera_target],
            radar=[radar_control, radar_target] if keep_radar else [],
            image_size=[camera_size, camera_size],
            num_frames=camera_frames,
            num_video_frames_per_view=torch.tensor(camera_frames, dtype=torch.int64),
            sample_n_views=torch.tensor(n_views, dtype=torch.int64),
            view_indices=view_indices.to(dtype=torch.int64),
            view_indices_selection=view_indices_selection.to(dtype=torch.int64),
            dataset_name="joint_cam_radar_transfer",
        )
        if scan_ambiguity is not None:
            # One A row per radar item (map control and target share the scans' A), withheld
            # with the items on radar dropout so the key stays aligned with ``radar``.
            data_dict[RADAR_ITEM_AMBIGUITY_KEY] = [scan_ambiguity.clone(), scan_ambiguity.clone()] if keep_radar else []
        if scan_seconds is not None:
            # One time row per radar item, like A: the map control is rasterized from the target's
            # scans, so both items sit at the same instants.
            data_dict[RADAR_ITEM_SCAN_SECONDS_KEY] = [scan_seconds.clone(), scan_seconds.clone()] if keep_radar else []
        if self.enable_per_camera_vae_encoding:
            data_dict["enable_per_camera_vae_encoding"] = True
        # The two streams above are the only copies the packer needs; leaving the per-stream
        # keys in place would send a second copy of every clip through collation.
        for consumed_key in (
            self.control_key,
            "map_grid",
            "radar_grid",
            RADAR_SCAN_AMBIGUITY_KEY,
            RADAR_SCAN_VIDEO_FRAME_KEY,
        ):
            data_dict.pop(consumed_key, None)
        data_dict["frame_indices"] = data_dict["frame_indices"][:camera_frames]
        for scan_id_key in ("radar_frame_indices", "map_frame_indices", RADAR_EGO_SPEED_KEY):
            scan_ids = data_dict.get(scan_id_key)
            if isinstance(scan_ids, torch.Tensor):
                data_dict[scan_id_key] = scan_ids[:radar_frames]
        data_dict.setdefault("ai_caption", "")
        data_dict.setdefault("selected_caption_type", "transfer_caption")

        data_dict["sequence_plan"] = SequencePlan(
            has_text=True,
            has_vision=True,
            has_radar=keep_radar,
            # Each stream is [control, target], so the packer's positional convention already
            # says which item is generated: every item but the last is clean throughout, and
            # the last carries the clean prefix named here.
            condition_frame_indexes_vision=camera_target_condition,
            # Whole known cameras, unioned with the temporal prefix above at pack time. Empty
            # unless this sample drew view completion.
            condition_view_indexes_vision=condition_view_indexes,
            condition_frame_indexes_radar=radar_target_condition if keep_radar else [],
            # One temporal origin for the whole sample: each control is frame-synced with its
            # target, and both sensors' item 0 is the same source frame (or, under
            # radar_scan_time_positions, each scan carries its own time from camera frame 0), so
            # mRoPE places the camera latents and the radar scans on a single real-time axis.
            vision_temporal_position_groups=[0, 0],
        )
        return data_dict


class JointCamLidarRadarToTrainingFormat(Augmentor):
    """Pack camera, LiDAR, and radar as two items on each of three streams.

    Emits ``video = [camera_control, camera_target]``, ``lidar = [lidar_control,
    lidar_target]``, and ``radar = [map_control, radar_target]``. Each stream has
    its own VAE and rate -- cameras from ``fps``, LiDAR from ``lidar_fps``, radar
    from ``radar_fps`` -- and they meet on one real-time axis.

    The window advances to the first source-frame ID all three tensors carry so
    item 0 of every stream is the same instant. ``lidar_dropout_rate`` and
    ``radar_dropout_rate`` withhold their streams independently; a sample that
    drops both trains as camera-only transfer, the same form the packer already
    handles.
    """

    def __init__(
        self,
        *,
        control_key: str = MULTIVIEW_CONTROL_KEY,
        camera_resolution_hw: tuple[int, int] = (720, 1280),
        camera_temporal_compression_factor: int = 4,
        lidar_fps: float = 10.0,
        radar_fps: float = DEFAULT_RADAR_FPS,
        max_camera_frames: int | None = None,
        conditioning_config: dict[int, float] | None = None,
        rgb_view_completion_probability: float = 0.0,
        lidar_conditioning_probability: float = 0.0,
        radar_conditioning_probability: float = 0.0,
        enable_per_camera_vae_encoding: bool = False,
        lidar_dropout_rate: float = 0.0,
        radar_dropout_rate: float = 0.0,
    ) -> None:
        super().__init__([], {})
        if camera_temporal_compression_factor < 1:
            raise ValueError(
                f"camera_temporal_compression_factor must be positive, got {camera_temporal_compression_factor}"
            )
        if lidar_fps <= 0:
            raise ValueError(f"lidar_fps must be positive, got {lidar_fps}")
        if radar_fps <= 0:
            raise ValueError(f"radar_fps must be positive, got {radar_fps}")
        if max_camera_frames is not None and max_camera_frames < 1:
            raise ValueError(f"max_camera_frames must be positive when set, got {max_camera_frames}")
        if not 0.0 <= lidar_dropout_rate < 1.0:
            raise ValueError(f"lidar_dropout_rate must be in [0, 1), got {lidar_dropout_rate}")
        if not 0.0 <= radar_dropout_rate < 1.0:
            raise ValueError(f"radar_dropout_rate must be in [0, 1), got {radar_dropout_rate}")
        if not 0.0 <= rgb_view_completion_probability <= 1.0:
            raise ValueError(
                f"rgb_view_completion_probability must be in [0, 1], got {rgb_view_completion_probability}."
            )
        if not 0.0 <= lidar_conditioning_probability <= 1.0:
            raise ValueError(f"lidar_conditioning_probability must be in [0, 1], got {lidar_conditioning_probability}.")
        if not 0.0 <= radar_conditioning_probability <= 1.0:
            raise ValueError(f"radar_conditioning_probability must be in [0, 1], got {radar_conditioning_probability}.")
        if rgb_view_completion_probability > 0 and not enable_per_camera_vae_encoding:
            raise ValueError("View completion requires enable_per_camera_vae_encoding=True.")
        self.control_key = control_key
        self.camera_resolution_hw = camera_resolution_hw
        self.camera_temporal_compression_factor = camera_temporal_compression_factor
        self.lidar_fps = lidar_fps
        self.radar_fps = radar_fps
        self.max_camera_frames = max_camera_frames
        self.enable_per_camera_vae_encoding = enable_per_camera_vae_encoding
        self.rgb_view_completion_probability: float = rgb_view_completion_probability
        self.lidar_conditioning_probability: float = lidar_conditioning_probability
        self.radar_conditioning_probability: float = radar_conditioning_probability
        self.normalized_conditioning_config = _normalize_conditioning_config(conditioning_config)
        self.lidar_dropout_rate = lidar_dropout_rate
        self.radar_dropout_rate = radar_dropout_rate

    def _camera_frames_to_keep(self, camera_frames: int) -> int:
        """Trim each camera view to the tokenizer's ``1 + 4k`` grid and the token budget."""
        limit = camera_frames if self.max_camera_frames is None else min(camera_frames, self.max_camera_frames)
        stride = self.camera_temporal_compression_factor
        return 1 + stride * ((limit - 1) // stride)

    def _sample_num_camera_condition_latents(self, camera_latent_frames: int) -> int:
        if self.normalized_conditioning_config is None:
            return 0
        sampled = random.choices(
            list(self.normalized_conditioning_config),
            weights=list(self.normalized_conditioning_config.values()),
        )[0]
        return min(sampled, max(camera_latent_frames - 1, 0))

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:  # noqa: C901
        from cosmos_framework.data.sequence_packing import SequencePlan

        camera_target = data_dict.get("video")
        camera_control = data_dict.get(self.control_key)
        lidar_control = data_dict.get("hdmap_range")
        lidar_target = data_dict.get("lidar_range")
        radar_control = data_dict.get("map_grid")
        radar_target = data_dict.get("radar_grid")
        items = (camera_control, camera_target, lidar_control, lidar_target, radar_control, radar_target)
        if not all(isinstance(value, torch.Tensor) for value in items):
            _drop_sample(
                self,
                f"missing one of video/{self.control_key}/hdmap_range/lidar_range/map_grid/radar_grid",
                data_dict,
            )
            return None
        if camera_control.shape[1] != camera_target.shape[1]:
            _drop_sample(
                self,
                f"unaligned camera clips: {camera_control.shape[1]} control vs {camera_target.shape[1]} target frames",
                data_dict,
            )
            return None
        if lidar_control.shape[1] != lidar_target.shape[1]:
            _drop_sample(
                self,
                f"unaligned LiDAR clips: {lidar_control.shape[1]} control vs {lidar_target.shape[1]} target sweeps",
                data_dict,
            )
            return None
        if radar_control.shape[1] != radar_target.shape[1]:
            _drop_sample(
                self,
                f"unaligned radar clips: {radar_control.shape[1]} control vs {radar_target.shape[1]} target scans",
                data_dict,
            )
            return None
        scan_ambiguity = _radar_scan_ambiguity(data_dict, int(radar_target.shape[1]))  # [T] or None

        n_views = _num_camera_views(data_dict)
        if n_views < 1:
            _drop_sample(self, f"nonpositive sample_n_views {n_views}", data_dict)
            return None
        if camera_target.shape[1] % n_views != 0:
            _drop_sample(
                self,
                f"camera-major length {camera_target.shape[1]} is not divisible by sample_n_views={n_views}",
                data_dict,
            )
            return None
        frames_per_view = camera_target.shape[1] // n_views

        window_start = _sync_three_sensor_window_start(data_dict)
        if window_start is None:
            _drop_sample(self, "camera, LiDAR, and radar share no source-frame ID", data_dict)
            return None
        camera_offset, sweep_offset, scan_offset = window_start
        if camera_offset >= frames_per_view:
            _drop_sample(self, f"camera sync offset {camera_offset} is past {frames_per_view} frames/view", data_dict)
            return None
        remaining = frames_per_view - camera_offset
        camera_control = slice_camera_major_frames(camera_control, n_views, camera_offset, remaining)  # [C,V*T,H,W]
        camera_target = slice_camera_major_frames(camera_target, n_views, camera_offset, remaining)  # [C,V*T,H,W]
        lidar_control = lidar_control[:, sweep_offset:]  # [C,T,H,W]
        lidar_target = lidar_target[:, sweep_offset:]  # [C,T,H,W]
        radar_control = radar_control[:, scan_offset:]  # [C,T,H,W]
        radar_target = radar_target[:, scan_offset:]  # [C,T,H,W]
        if scan_ambiguity is not None:
            scan_ambiguity = scan_ambiguity[scan_offset:]  # [T]
        data_dict["frame_indices"] = data_dict["frame_indices"][camera_offset:]  # [T]
        for sweep_id_key in ("lidar_frame_indices", "hdmap_frame_indices"):
            sweep_ids = data_dict.get(sweep_id_key)
            if isinstance(sweep_ids, torch.Tensor):
                data_dict[sweep_id_key] = sweep_ids[sweep_offset:]  # [T]
        for scan_id_key in ("radar_frame_indices", "map_frame_indices", RADAR_EGO_SPEED_KEY):
            scan_ids = data_dict.get(scan_id_key)
            if isinstance(scan_ids, torch.Tensor):
                data_dict[scan_id_key] = scan_ids[scan_offset:]  # [T]

        remaining_per_view = frames_per_view - camera_offset
        camera_frames = self._camera_frames_to_keep(remaining_per_view)
        lidar_frames = _num_sensor_frames_within_camera_window(
            data_dict, camera_frames, int(lidar_target.shape[1]), "lidar_frame_indices"
        )
        radar_frames = _num_sensor_frames_within_camera_window(
            data_dict, camera_frames, int(radar_target.shape[1]), "radar_frame_indices"
        )
        camera_control = slice_camera_major_frames(camera_control, n_views, 0, camera_frames)  # [C,V*T,H,W]
        camera_target = slice_camera_major_frames(camera_target, n_views, 0, camera_frames)  # [C,V*T,H,W]
        lidar_control = lidar_control[:, :lidar_frames]  # [C,T,H,W]
        lidar_target = lidar_target[:, :lidar_frames]  # [C,T,H,W]
        radar_control = radar_control[:, :radar_frames]  # [C,T,H,W]
        radar_target = radar_target[:, :radar_frames]  # [C,T,H,W]
        if scan_ambiguity is not None:
            scan_ambiguity = scan_ambiguity[:radar_frames]  # [T]
        camera_fps = data_dict.get("fps")
        if camera_fps is None:
            _drop_sample(self, "missing camera fps", data_dict)
            return None
        camera_fps = float(camera_fps.reshape(-1)[0].item() if isinstance(camera_fps, torch.Tensor) else camera_fps)
        if camera_fps <= 0:
            _drop_sample(self, f"nonpositive camera fps {camera_fps}", data_dict)
            return None

        camera_height, camera_width = self.camera_resolution_hw
        camera_size = torch.tensor([camera_height, camera_width, camera_height, camera_width], dtype=torch.float)

        camera_latent_frames = 1 + (camera_frames - 1) // self.camera_temporal_compression_factor
        condition_view_indexes: list[int] = []
        use_view_completion = (
            self.rgb_view_completion_probability > 0
            and n_views >= 2
            and random.random() < self.rgb_view_completion_probability
        )
        if use_view_completion:
            num_condition_views = random.randint(1, n_views - 1)
            condition_view_indexes = sorted(random.sample(range(n_views), num_condition_views))
            num_camera_condition_latents = 0
        else:
            num_camera_condition_latents = self._sample_num_camera_condition_latents(camera_latent_frames)
        condition_seconds = num_camera_condition_latents * self.camera_temporal_compression_factor / camera_fps
        num_lidar_condition_sweeps = min(round(condition_seconds * self.lidar_fps), max(lidar_frames - 1, 0))
        num_radar_condition_scans = min(round(condition_seconds * self.radar_fps), max(radar_frames - 1, 0))

        camera_target_condition = list(range(num_camera_condition_latents))
        lidar_target_condition = list(range(num_lidar_condition_sweeps))
        radar_target_condition = list(range(num_radar_condition_scans))

        lidar_is_conditioning = (
            self.lidar_conditioning_probability > 0 and random.random() < self.lidar_conditioning_probability
        )
        if lidar_is_conditioning:
            lidar_target_condition = list(range(lidar_frames))
        radar_is_conditioning = (
            self.radar_conditioning_probability > 0 and random.random() < self.radar_conditioning_probability
        )
        if radar_is_conditioning:
            radar_target_condition = list(range(radar_frames))

        view_indices_selection = data_dict.get("view_indices_selection")
        if not isinstance(view_indices_selection, torch.Tensor) or view_indices_selection.numel() != n_views:
            # No placeholder ids: mask.radar_visible_cameras reads them, and stand-in zeros would
            # call every camera the front-wide one, which radar may see.
            _drop_sample(self, f"view_indices_selection does not name the sample's {n_views} cameras", data_dict)
            return None
        view_indices = data_dict.get("view_indices")
        expected_view_index_len = n_views * frames_per_view
        if isinstance(view_indices, torch.Tensor) and view_indices.numel() == expected_view_index_len:
            view_indices = view_indices.reshape(n_views, frames_per_view)[
                :, camera_offset : camera_offset + camera_frames
            ].reshape(-1)
        else:
            view_indices = view_indices_selection.repeat_interleave(camera_frames)

        keep_lidar = self.lidar_dropout_rate == 0.0 or random.random() >= self.lidar_dropout_rate
        keep_radar = self.radar_dropout_rate == 0.0 or random.random() >= self.radar_dropout_rate
        data_dict.update(
            video=[camera_control, camera_target],
            lidar=[lidar_control, lidar_target] if keep_lidar else [],
            radar=[radar_control, radar_target] if keep_radar else [],
            image_size=[camera_size, camera_size],
            num_frames=camera_frames,
            num_video_frames_per_view=torch.tensor(camera_frames, dtype=torch.int64),
            sample_n_views=torch.tensor(n_views, dtype=torch.int64),
            view_indices=view_indices.to(dtype=torch.int64),
            view_indices_selection=view_indices_selection.to(dtype=torch.int64),
            dataset_name="joint_cam_lidar_radar_transfer",
        )
        if scan_ambiguity is not None:
            # One A row per radar item (map control and target share the scans' A), withheld
            # with the items on radar dropout so the key stays aligned with ``radar``.
            data_dict[RADAR_ITEM_AMBIGUITY_KEY] = [scan_ambiguity.clone(), scan_ambiguity.clone()] if keep_radar else []
        if self.enable_per_camera_vae_encoding:
            data_dict["enable_per_camera_vae_encoding"] = True
        for consumed_key in (
            self.control_key,
            "hdmap_range",
            "lidar_range",
            "map_grid",
            "radar_grid",
            RADAR_SCAN_AMBIGUITY_KEY,
        ):
            data_dict.pop(consumed_key, None)
        data_dict["frame_indices"] = data_dict["frame_indices"][:camera_frames]  # [T]
        for sweep_id_key in ("lidar_frame_indices", "hdmap_frame_indices"):
            sweep_ids = data_dict.get(sweep_id_key)
            if isinstance(sweep_ids, torch.Tensor):
                data_dict[sweep_id_key] = sweep_ids[:lidar_frames]  # [T]
        for scan_id_key in ("radar_frame_indices", "map_frame_indices", RADAR_EGO_SPEED_KEY):
            scan_ids = data_dict.get(scan_id_key)
            if isinstance(scan_ids, torch.Tensor):
                data_dict[scan_id_key] = scan_ids[:radar_frames]  # [T]
        data_dict.setdefault("ai_caption", "")
        data_dict.setdefault("selected_caption_type", "transfer_caption")

        data_dict["sequence_plan"] = SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=keep_lidar,
            has_radar=keep_radar,
            condition_frame_indexes_vision=camera_target_condition,
            condition_view_indexes_vision=condition_view_indexes,
            condition_frame_indexes_lidar=lidar_target_condition if keep_lidar else [],
            condition_frame_indexes_radar=radar_target_condition if keep_radar else [],
            vision_temporal_position_groups=[0, 0],
        )
        return data_dict


class CameraPoseActionToTrainingFormat(Augmentor):
    """Attach camera-pose action controls to a multiview RGB generation sample.

    ``camera_action_layout="unified_wrist_slots"`` (and ``"compact_wrist_slots"``, its rows gathered
    to one 9-wide slot) reads the sample's ``CAMERA_ACTION_SLOTS_KEY`` (see
    ``build_camera_pose_action``); ``per_view_ego`` ignores and drops it.
    ``compact_wrist_gripper_streams`` adds a separate scalar stream per measured wrist. The
    existing CAM UVA stream router requires ``action_pattern="cross_view"`` or ``"own_view"``
    to timestamp the first action at frame 1.

    ``emit_camera_start_poses`` (off by default) adds CAM UVA's CaPE inputs to every sample it gives
    camera-pose actions, from the same sampled poses: ``CAMERA_START_POSE_KEY`` [V,4,4], each view's
    camera-to-world pose at the first sampled frame (the I2V conditioning frame, CAM UVA's start pose)
    rebased on the views' mean (``rebase_camera_start_poses_on_mean``); ``ACTION_STREAM_CAMERA_POSE_KEY``
    [S,4,4], the start pose of each action stream's camera (grippers share their wrist's pose);
    ``CAPTION_POSE_KEY``, the identity (the mean after the rebase); ``CAMERA_POSE_AVAILABLE_KEY`` True.
    Every other sample (unposed, a rig without a mean frame, or a plan conditioning on more than the
    first latent frame) gets ``CAMERA_POSE_AVAILABLE_KEY`` False and no poses, and trains with plain mRoPE.
    The action rows are the same either way.
    """

    def __init__(
        self,
        *,
        camera_pose_key_mapping: dict[CameraKeyType, str],
        camera_stream_id_mapping: dict[CameraKeyType, str],
        max_action_dim: int = 64,
        rotation_format: RotationConvention = "rot6d",
        pose_convention: PoseConvention = "backward_chunk_anchored_16f",
        action_normalization: CameraActionNormalization = "global_asinh",
        camera_translation_scale: float = 1.0,
        camera_rotation_scale: float = 1.0,
        embodiment_type: str = "camera_pose",
        mode: str = "forward_dynamics",
        enable_per_camera_vae_encoding: bool = True,
        require_camera_pose: bool = True,
        camera_action_layout: CameraActionLayout = "per_view_ego",
        emit_camera_start_poses: bool = False,
        input_keys: list[str] | None = None,
        args: dict | None = None,
    ) -> None:
        super().__init__(input_keys or [], None, args)
        if not camera_pose_key_mapping:
            raise ValueError("camera_pose_key_mapping must not be empty")
        if not camera_stream_id_mapping:
            raise ValueError("camera_stream_id_mapping must not be empty")
        if max_action_dim <= 0:
            raise ValueError(f"max_action_dim must be positive, got {max_action_dim}")
        if camera_action_layout not in CAMERA_ACTION_LAYOUTS:
            raise ValueError(f"Unknown camera_action_layout {camera_action_layout!r}")
        if camera_action_layout in SLOTTED_CAMERA_ACTION_LAYOUTS and action_normalization != "global_asinh":
            raise ValueError(
                f"camera_action_layout={camera_action_layout!r} requires action_normalization='global_asinh'"
            )
        self.camera_pose_key_mapping = dict(camera_pose_key_mapping)
        self.camera_stream_id_mapping = dict(camera_stream_id_mapping)
        self.max_action_dim = int(max_action_dim)
        self.rotation_format = rotation_format
        self.pose_convention = pose_convention
        self.action_normalization = action_normalization
        self.camera_translation_scale = float(camera_translation_scale)
        self.camera_rotation_scale = float(camera_rotation_scale)
        self.embodiment_type = embodiment_type
        self.mode = mode
        self.domain_id = get_domain_id(embodiment_type)
        self.enable_per_camera_vae_encoding = enable_per_camera_vae_encoding
        self.require_camera_pose = require_camera_pose
        self.camera_action_layout: CameraActionLayout = camera_action_layout
        self.emit_camera_start_poses = bool(emit_camera_start_poses)

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        from cosmos_framework.data.sequence_packing import SequencePlan

        if self.emit_camera_start_poses:
            data_dict[CAMERA_POSE_AVAILABLE_KEY] = False  # until the sample's poses are in
        # A discovering source binds each row's own streams to generic view slots, so the
        # stream behind a slot is a property of the sample rather than of the rig.
        source_stream_id_by_camera = data_dict.pop(SOURCE_STREAM_ID_KEY, None) or {}
        action_slots = data_dict.pop(CAMERA_ACTION_SLOTS_KEY, None)
        if self.camera_action_layout == "per_view_ego":
            action_slots = None
        elif not isinstance(action_slots, CameraActionSlots):
            _drop_sample(
                self, f"{self.camera_action_layout} expects {CAMERA_ACTION_SLOTS_KEY!r} on every sample", data_dict
            )
            return None
        video = data_dict.get("video")
        if not isinstance(video, torch.Tensor) or video.dim() != 4:
            _drop_sample(
                self,
                "camera-pose action generation expects video to have shape [C,V*T,H,W]",
                data_dict,
            )
            return None
        num_views_values = read_positive_int_metadata(data_dict, "sample_n_views", expected_count=1)
        frames_per_view_values = read_positive_int_metadata(data_dict, "num_video_frames_per_view", expected_count=1)
        if num_views_values is None or frames_per_view_values is None:
            _drop_sample(self, "missing sample_n_views or num_video_frames_per_view metadata", data_dict)
            return None
        num_views = num_views_values[0]
        frames_per_view = frames_per_view_values[0]
        if int(video.shape[1]) != num_views * frames_per_view:
            _drop_sample(
                self,
                f"video length {int(video.shape[1])} does not match num_views * frames_per_view "
                f"({num_views} * {frames_per_view})",
                data_dict,
            )
            return None

        frame_indices_raw = data_dict.get("frame_indices")
        if not isinstance(frame_indices_raw, torch.Tensor) or frame_indices_raw.numel() == 0:
            _drop_sample(self, "missing nonempty frame_indices", data_dict)
            return None
        frame_indices_tensor = frame_indices_raw.reshape(-1)  # [T]
        frame_indices = [int(frame_idx) for frame_idx in frame_indices_tensor.tolist()]
        if len(frame_indices) != frames_per_view:
            _drop_sample(
                self,
                f"frame_indices has {len(frame_indices)} entries, expected {frames_per_view}",
                data_dict,
            )
            return None

        camera_keys = data_dict.get("camera_keys_selection")
        if not isinstance(camera_keys, (list, tuple)) or len(camera_keys) != num_views:
            _drop_sample(self, f"camera_keys_selection must contain {num_views} camera keys", data_dict)
            return None
        camera_keys_selection = [cast(CameraKeyType, str(camera_key)) for camera_key in camera_keys]

        pose_tables = []
        stream_ids = []
        for camera_key in camera_keys_selection:
            pose_key = self.camera_pose_key_mapping.get(camera_key)
            stream_id = source_stream_id_by_camera.get(camera_key) or self.camera_stream_id_mapping.get(camera_key)
            if pose_key is None or stream_id is None:
                if not self.require_camera_pose:
                    return data_dict
                _drop_sample(self, f"missing pose or stream mapping for camera {camera_key!r}", data_dict)
                return None
            pose_payload = data_dict.get(pose_key)
            if not isinstance(pose_payload, (bytes, bytearray, memoryview)):
                if not self.require_camera_pose:
                    return data_dict
                _drop_sample(self, f"missing pose sidecar bytes {pose_key!r}", data_dict)
                return None
            try:
                pose_tables.append(read_camera_pose_table_from_bytes(pose_payload))
            except Exception as error:
                if not self.require_camera_pose:
                    return data_dict
                _drop_sample(self, f"pose sidecar decode failed ({error})", data_dict)
                return None
            stream_ids.append(stream_id)

        try:
            camera_to_world = [  # V x [T,4,4]
                camera_to_world_from_pose_table(pose_table, frame_indices, expected_stream_id=stream_id)
                for pose_table, stream_id in zip(pose_tables, stream_ids, strict=True)
            ]
            pose_action = build_camera_pose_action(
                pose_tables,
                frame_indices=frame_indices,
                stream_ids=stream_ids,
                rotation_format=self.rotation_format,
                pose_convention=self.pose_convention,
                max_action_dim=self.max_action_dim,
                camera_action_normalization=self.action_normalization,
                camera_translation_scale=self.camera_translation_scale,
                camera_rotation_scale=self.camera_rotation_scale,
                action_slots=action_slots,
                camera_keys=camera_keys_selection,
                compact_slots=self.camera_action_layout in ("compact_wrist_slots", "compact_wrist_gripper_streams"),
                include_gripper_streams=self.camera_action_layout == "compact_wrist_gripper_streams",
                camera_to_world=camera_to_world,
            )
        except Exception as error:
            if not self.require_camera_pose:
                return data_dict
            _drop_sample(self, f"pose action build failed ({error})", data_dict)
            return None

        data_dict["action_raw"] = pose_action.action_raw  # [S*(T-1),D_raw]
        data_dict["action"] = pose_action.action  # [S*(T-1),D_model]
        data_dict["raw_action_dim"] = pose_action.raw_action_dim  # []
        data_dict["action_valid_mask"] = pose_action.action_valid_mask  # [D_model]
        data_dict["action_processing_record"] = pose_action.action_processing_record
        data_dict["domain_id"] = torch.tensor(self.domain_id, dtype=torch.long)  # []
        stream_views = pose_action.action_stream_view_index
        stream_types = pose_action.action_stream_type
        num_streams = num_views
        if stream_views is not None and stream_types is not None:
            num_streams = stream_views.numel()
            steps_per_stream = len(frame_indices) - 1
            data_dict["action_stream_view_index"] = stream_views  # [S], pose streams then wrist grippers
            data_dict["action_stream_type"] = stream_types  # [S], camera=0 / gripper=1
            # Unified geometry runs before this augmentor and already chose the rig
            # frame or fallback. Expand that decision to every stream without rebasing.
            view_poses = data_dict.get(CAMERA_START_POSE_KEY)
            if view_poses is not None:
                data_dict[ACTION_STREAM_CAMERA_POSE_KEY] = view_poses[stream_views]  # [S,4,4]
            # Keep the existing camera-pose domain alias; the scalar streams route
            # through the already-trained gripper projector, not the pose projector.
            data_dict["domain_id"] = torch.where(stream_types == 0, self.domain_id, 1).repeat_interleave(
                steps_per_stream
            )  # [S*(T-1)]
        data_dict["num_views_per_action_item"] = torch.tensor(num_streams, dtype=torch.int64)  # []
        data_dict["num_frames"] = int(video.shape[1])
        data_dict["mode"] = self.mode
        data_dict.setdefault("dataset_name", "multicamvideo")
        data_dict.setdefault("selected_caption_type", "multicamvideo")
        if self.enable_per_camera_vae_encoding:
            data_dict["enable_per_camera_vae_encoding"] = True

        num_action_steps = int(pose_action.action.shape[0])
        existing_plan = data_dict.get("sequence_plan")
        vision_condition_frames = [0]
        if isinstance(existing_plan, SequencePlan) and existing_plan.condition_frame_indexes_vision:
            vision_condition_frames = list(existing_plan.condition_frame_indexes_vision)
        data_dict["sequence_plan"] = SequencePlan(
            has_text=True,
            has_vision=True,
            has_action=True,
            condition_frame_indexes_vision=vision_condition_frames,
            condition_frame_indexes_action=list(range(num_action_steps)),
            action_start_frame_offset=1,
        )
        # The start pose is the pose at the last conditioning frame, which is the first sampled frame only
        # when the first latent frame alone conditions.
        if self.emit_camera_start_poses and vision_condition_frames == [0]:
            start_poses = rebase_camera_start_poses_on_mean([c2w[0] for c2w in camera_to_world])  # [V,4,4] or None
            if start_poses is not None:
                view_poses = torch.from_numpy(start_poses)  # [V,4,4]
                data_dict[CAMERA_START_POSE_KEY] = view_poses
                # Gripper blocks use their wrist camera's start pose, like CAM UVA's Action child.
                data_dict[ACTION_STREAM_CAMERA_POSE_KEY] = (
                    view_poses if stream_views is None else view_poses[stream_views]
                )  # [S,4,4]
                data_dict[CAPTION_POSE_KEY] = torch.eye(4, dtype=torch.float32)  # [4,4]
                data_dict[CAMERA_POSE_AVAILABLE_KEY] = True
        return data_dict


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------


def multiview_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate multiview samples — tensors are stacked, lists stay lists.

    A stream every sample withheld is omitted rather than carried as a row of empty
    item lists, so holding a stream's key always means holding at least one clip. That
    is what makes a batch whose every sample dropped its LiDAR indistinguishable from a
    camera-only batch, which is the case the packer, the noise schedule, the loss and
    the visualization callbacks are already written against.
    """
    merged: dict[str, list] = {}
    is_tensor: dict[str, bool] = {}
    # Surround radar per-item rows: a front-only sample (a recipe without surround radar) does not carry them at all.
    # Once any sample does, every sample gets one row per radar item (None for one without the key: the untimed /
    # unknown row), so the rows stay aligned with "radar" instead of collapsing onto the samples that have them.
    surround_row_keys = (
        *RADAR_ITEM_SENSOR_ROW_KEYS,
        RADAR_ITEM_EGO_SPEED_KEY_SURROUND,
        RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND,
    )
    present_row_keys = [key for key in surround_row_keys if any(key in row for row in batch)]
    for row in batch:
        missing = [key for key in present_row_keys if key not in row]
        if missing:
            # As the packing loader counts them (joint_dataloader._untimed_radar_item_rows): a bare clip is one item.
            radar_items = row.get("radar")
            if radar_items is None:
                num_items = 0
            else:
                num_items = len(radar_items) if isinstance(radar_items, (list, tuple)) else 1
            row = {**row, **{key: [None] * num_items for key in missing}}
        for key, value in row.items():
            merged.setdefault(key, []).append(value)
            if isinstance(value, torch.Tensor):
                is_tensor[key] = True
    # The range and BEV streams are the ones a sample can withhold, via
    # ``lidar_dropout_rate`` and ``radar_dropout_rate``.
    for sensor_stream_key in (
        "lidar",
        "radar",
        RADAR_ITEM_AMBIGUITY_KEY,
        RADAR_ITEM_SCAN_SECONDS_KEY,  # also the first of RADAR_ITEM_SENSOR_ROW_KEYS (the same per-item row)
        *RADAR_ITEM_SENSOR_ROW_KEYS[1:],
        RADAR_ITEM_EGO_SPEED_KEY_SURROUND,
        RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND,
    ):
        entries = merged.get(sensor_stream_key)
        if entries is not None and all(isinstance(entry, (list, tuple)) and not entry for entry in entries):
            del merged[sensor_stream_key]
    # Pose availability and optional carriers must stay aligned even when a
    # sample has no usable geometry or a different number of camera views.
    for key in (
        "camera_geometry",
        "camera_pose_metadata",
        "caption_pose_se3",
        "camera_start_pose_se3",
        "action_stream_camera_pose_se3",
        "lidar_start_pose_se3",
        "radar_start_pose_se3",
        "camera_pose_available",
    ):
        if key in merged:
            merged[key] = [row.get(key) for row in batch]
            is_tensor[key] = False
    for key, values in merged.items():
        if is_tensor.get(key, False):
            if len(batch) == 1 and key in ("video", MULTIVIEW_CONTROL_KEY) and values[0].is_contiguous():
                # torch.stack would copy the whole decoded clip while the sample still holds the original. Limited to
                # the clips: other tensors may share storage with another key or with a larger parent tensor.
                merged[key] = values[0].unsqueeze(0)
                continue
            try:
                merged[key] = torch.stack(values, dim=0)
            except RuntimeError as error:
                if key in {
                    "lidar_range",
                    "lidar_intensity",
                    "lidar_frame_indices",
                    "hdmap_range",
                    "hdmap_frame_indices",
                    "radar_grid",
                    "radar_frame_indices",
                    RADAR_EGO_SPEED_KEY,
                    "map_grid",
                    "map_frame_indices",
                }:
                    shapes = [tuple(value.shape) for value in values]
                    raise ValueError(
                        f"Cannot collate variable-length LiDAR/radar key {key!r} with shapes {shapes}; "
                        "LiDAR and radar loader batches currently require batch_size=1"
                    ) from error
                raise
    return merged


class EnablePerCameraVAEEncoding(Augmentor):
    """Mark multiview video-only samples for per-camera VAE encoding."""

    def __init__(self, input_keys: list | None = None, args: dict | None = None) -> None:
        super().__init__(input_keys or [], None, args)

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        sample_n_views = read_positive_int_metadata(data_dict, "sample_n_views", expected_count=1)
        frames_per_view = read_positive_int_metadata(data_dict, "num_video_frames_per_view", expected_count=1)
        if sample_n_views is None or frames_per_view is None:
            raise ValueError(
                "enable_per_camera_vae_encoding requires sample_n_views and num_video_frames_per_view metadata."
            )
        video = data_dict.get("video")
        if not isinstance(video, torch.Tensor) or video.dim() != 4:
            raise ValueError(
                "enable_per_camera_vae_encoding expects video to have shape [C,V*T,H,W], "
                f"got {type(video).__name__ if not isinstance(video, torch.Tensor) else tuple(video.shape)}."
            )
        expected_frames = sample_n_views[0] * frames_per_view[0]
        actual_frames = int(video.shape[1])
        if actual_frames != expected_frames:
            raise ValueError(
                "enable_per_camera_vae_encoding expected video length sample_n_views * "
                f"num_video_frames_per_view = {expected_frames}, got {actual_frames}."
            )
        data_dict["enable_per_camera_vae_encoding"] = True
        return data_dict


class AddMultiviewSelectedControl(Augmentor):
    """Materialize the row-selected control for a camera-major multiview clip.

    The Lance source pins one modality per row via ``SELECTED_CONTROL_MODALITY_KEY`` so
    that every view of a sample shares a control signal. ``wsm``, ``depth`` and ``seg``
    arrive as per-camera videos that :class:`ExtractFramesAndCaptions` has already decoded
    on the RGB frame indices and concatenated, so this augmentor only validates them --
    they differ from each other only in which source column they came from, which is the
    source's concern and not this augmentor's. ``edge`` and ``blur`` have no persisted
    stream and are derived here from the packed ``video``.

    Deriving edge/blur after packing is safe because both are per-frame operations, so
    they give identical results whether applied per view or to the concatenated
    ``[C, V*T, H, W]`` tensor. Running them once on the packed tensor also keeps the
    randomized Canny thresholds and blur strength consistent across views of a sample,
    matching how the single-view VT2V path treats one clip.
    """

    def __init__(self, control_key: str = MULTIVIEW_CONTROL_KEY) -> None:
        super().__init__([_MULTIVIEW_TARGET_KEY], [control_key], None)
        self.control_key = control_key
        # Imported here so the WSM and predict paths, which never derive controls, keep
        # cv2 and pycocotools out of their import graph.
        from cosmos_framework.datasets.generator.augmentors.transfer_control_input.control_input import (
            AddControlInputBlur,
            AddControlInputEdge,
        )

        # Membership here is what marks a modality as RGB-derived; everything else in
        # ``CONTROL_MODALITIES`` is expected to arrive as persisted media.
        self._from_video = {
            "edge": AddControlInputEdge(input_keys=[_MULTIVIEW_TARGET_KEY], output_keys=["control_input_edge"]),
            "blur": AddControlInputBlur(input_keys=[_MULTIVIEW_TARGET_KEY], output_keys=["control_input_blur"]),
        }

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        modality = data_dict.pop(SELECTED_CONTROL_MODALITY_KEY, None)
        if modality not in CONTROL_MODALITIES:
            _drop_sample(self, f"unknown selected control modality {modality!r}", data_dict)
            return None

        if modality in self._from_video:
            augmentor = self._from_video[modality]
            temporary_key = augmentor.output_keys[0]
            original = data_dict
            try:
                data_dict = augmentor(data_dict)
            except Exception as error:  # noqa: BLE001 - one bad clip must not kill the worker
                _drop_sample(self, f"deriving {modality} control failed: {error}", original)
                return None
            # An ``Augmentor`` may drop a sample by returning None rather than raising. The
            # two derivations wired above never do, but reading the concrete classes is not
            # something this call site should have to do to stay correct.
            if data_dict is None:
                _drop_sample(self, f"deriving {modality} control dropped the sample", original)
                return None
            control = data_dict.pop(temporary_key, None)
            data_dict.pop(f"{temporary_key}_mask", None)
        else:
            control = data_dict.get(self.control_key)

        target = data_dict.get(_MULTIVIEW_TARGET_KEY)
        if not isinstance(control, torch.Tensor) or not isinstance(target, torch.Tensor):
            _drop_sample(self, f"{modality} control is missing or not a tensor", data_dict)
            return None
        # Every modality lands on the same clip geometry as the target: edge and blur are
        # derived from it, and persisted depth, seg, and wsm decode as 3-channel RGB at the
        # configured resolution over the same frame indices. Comparing the full shape
        # therefore pins the channel count too, which the per-camera VAE relies on.
        if control.shape != target.shape:
            _drop_sample(
                self,
                f"{modality} control shape {tuple(control.shape)} does not match video {tuple(target.shape)}",
                data_dict,
            )
            return None
        # The per-camera VAE maps uint8 pixels onto [-1, 1] but treats a float clip as
        # already tokenizer-native, the convention LiDAR uses. A float control would
        # skip the pixel mapping and be encoded with raw 0-255 magnitudes.
        if control.dtype != torch.uint8:
            _drop_sample(self, f"{modality} control must be uint8 pixels, got {control.dtype}", data_dict)
            return None

        data_dict[self.control_key] = control
        return data_dict


class MultiviewTransferToTrainingFormat(Augmentor):
    """Convert multiview (control, target) pairs into the joint-dataloader training format.

    Mirrors :class:`TransferToTrainingFormat` in ``transfer_control_transform.py``
    but adapted for the multiview pipeline where:

    * The control tensor lives under a configurable key (default
      ``"control_input"``).
    * Resolution is known a-priori from the augmentation config, so
      ``image_size`` is set directly instead of being read from a prior
      resize augmentor.
    * Multiview metadata (``view_indices``, ``sample_n_views``, etc.) is
      preserved for downstream consumption.
    * ``enable_per_camera_vae_encoding`` is emitted only when explicitly
      enabled, gating matching token estimation and model-side VAE behavior.

    Output fields written:

    * ``video`` — ``[control_tensor, target_tensor]`` (list of two ``[C, T, H, W]``).
    * ``sequence_plan`` — :class:`SequencePlan` with optional conditioning frames.
    * ``num_frames``, ``dataset_name``, ``fps``, ``selected_caption_type``,
      ``image_size``.
    """

    def __init__(
        self,
        input_keys: list | None = None,
        control_key: str = MULTIVIEW_CONTROL_KEY,
        resolution_hw: tuple[int, int] = (720, 1280),
        conditioning_config: dict[int, float] | None = None,
        rgb_view_completion_probability: float = 0.0,
        share_vision_temporal_positions: bool = True,
        enable_per_camera_vae_encoding: bool = False,
        args: dict | None = None,
    ) -> None:
        super().__init__(input_keys or [], None, args)
        self.control_key = control_key
        self.resolution_hw = resolution_hw
        if not 0.0 <= rgb_view_completion_probability <= 1.0:
            raise ValueError(
                f"rgb_view_completion_probability must be in [0, 1], got {rgb_view_completion_probability}."
            )
        if rgb_view_completion_probability > 0 and not enable_per_camera_vae_encoding:
            raise ValueError("View completion requires enable_per_camera_vae_encoding=True.")
        self.share_vision_temporal_positions = share_vision_temporal_positions
        self.enable_per_camera_vae_encoding: bool = enable_per_camera_vae_encoding
        self.rgb_view_completion_probability: float = rgb_view_completion_probability
        self.normalized_conditioning_config = _normalize_conditioning_config(conditioning_config)

    def __call__(self, data_dict: dict) -> dict | None:
        from cosmos_framework.data.sequence_packing import SequencePlan

        control = data_dict.get(self.control_key)
        target = data_dict.get("video")

        if control is None or target is None:
            log.warning(
                f"MultiviewTransferToTrainingFormat: missing {self.control_key} or video: "
                f"{data_dict.get('__key__', 'unknown')}",
                rank0_only=False,
            )
            return None

        try:
            num_frames = control.shape[1]
            data_dict["video"] = [control, target]
            data_dict["num_frames"] = num_frames
            data_dict["dataset_name"] = "video_transfer"
            data_dict.setdefault("ai_caption", "")
            data_dict.setdefault("selected_caption_type", "transfer_caption")
            if self.enable_per_camera_vae_encoding:
                data_dict["enable_per_camera_vae_encoding"] = True

            sample_n_views = data_dict.get("sample_n_views")
            if sample_n_views is not None:
                num_views = (
                    int(sample_n_views.reshape(-1)[0].item())
                    if isinstance(sample_n_views, torch.Tensor)
                    else int(sample_n_views)
                )
            else:
                num_views = 1

            condition_view_indexes: list[int] = []
            use_view_completion = (
                self.rgb_view_completion_probability > 0
                and num_views >= 2
                and random.random() < self.rgb_view_completion_probability
            )
            num_condition_frames = 0
            if use_view_completion:
                num_condition_views = random.randint(1, num_views - 1)
                condition_view_indexes = sorted(random.sample(range(num_views), num_condition_views))
            elif self.normalized_conditioning_config is not None:
                frames_options = list(self.normalized_conditioning_config.keys())
                weights = list(self.normalized_conditioning_config.values())
                num_condition_frames = random.choices(frames_options, weights=weights, k=1)[0]
                frames_per_view = target.shape[1] // num_views if num_views > 1 else target.shape[1]
                max_cond = frames_per_view - 1
                num_condition_frames = min(num_condition_frames, max_cond)

            # Per-view-local latent frame indexes; expanded across cameras at pack time
            # when num_views_per_vision_item > 1 (camera-major latent layout).
            if num_condition_frames > 0 and target.shape[1] > 1:
                condition_frames_indexes = list(range(num_condition_frames))
            else:
                condition_frames_indexes = []

            data_dict["sequence_plan"] = SequencePlan(
                has_text=True,
                has_vision=True,
                condition_frame_indexes_vision=condition_frames_indexes,
                condition_view_indexes_vision=condition_view_indexes,
                # ControlNet-style multiview transfer: control item and target
                # item are spatio-temporally aligned (same source clip,
                # frame-synced). Force shared temporal mRoPE grid across both.
                share_vision_temporal_positions=self.share_vision_temporal_positions,
            )
        except Exception as e:
            log.warning(
                f"MultiviewTransferToTrainingFormat error: {data_dict.get('__key__', 'unknown')}, {e}",
                rank0_only=False,
            )
            return None

        h, w = self.resolution_hw
        image_size = torch.tensor([h, w, h, w], dtype=torch.float)
        data_dict["image_size"] = [image_size] * len(data_dict["video"])

        return data_dict


# ===========================================================================
# Augmentation config
# ===========================================================================


def _validate_radar_surround_sensors(sensors: tuple[str, ...] | None) -> None:
    """Field validator of ``MultiviewAugmentationConfig.radar_surround_sensors``; runs on construction and assignment.

    Unknown names are reported on construction and on assignment. (The data-only MR also refused surround radar here
    until the packer could train it; this branch packs control and target per sensor, so that refusal is gone.)
    """
    if not sensors:
        return
    resolve_surround_sensors(tuple(sensors))


@attrs.define(slots=False)
class MultiviewAugmentationConfig:
    """Configuration for multiview video augmentation.

    Supports three modes (see module docstring):

    * **Transfer** data (MADS 0823): set ``position_to_camera_mapping``,
      use ``TRANSFER_*`` key mappings, ``fps_downsample_factor=1``
      (data already at 10 fps).
    * **Predict** data (alpamayo): leave ``position_to_camera_mapping=None``,
      use ``PREDICT_*`` key mappings, ``fps_downsample_factor=3``
      (original 30 fps → 10 fps).
    * **Single-view transfer**: same as transfer but with
      ``camera_keys=("camera_front_wide_120fov",)`` and
      ``single_caption_camera_name="camera_front_wide_120fov"``.
    """

    wsm_loss_config: WSMMaskConfig | None = None
    resolution_hw: tuple[int, int] = (720, 1280)
    fps_downsample_factor: int = 1  # MADS transfer data is already 10 fps
    num_video_frames: int = 93
    first_caption_paragraph_only: bool = False
    # Fixed RGB rollouts require complete caption and decoded camera windows.
    require_full_num_frames: bool = False
    # LiDAR-only transfer uses full caption bounds; False requests a fixed scan count.
    # Ignored for camera-based window selection, including joint camera/LiDAR samples.
    lidar_native_caption_window: bool = True
    caption_probability: dict[str, float] = attrs.Factory(
        lambda: {
            "qwen2p5_7b_caption": 0.7,
            "qwen2p5_7b_caption_medium": 0.2,
            "qwen2p5_7b_caption_short": 0.1,
        }
    )
    camera_keys: tuple[CameraKeyType, ...] = DEFAULT_CAMERAS
    camera_view_mapping: dict[CameraKeyType, int] = attrs.Factory(lambda: dict(DEFAULT_CAMERA_VIEW_MAPPING))
    camera_caption_key_mapping: dict[CameraKeyType, str] = attrs.Factory(lambda: dict(TRANSFER_CAPTION_KEY_MAPPING))
    camera_video_key_mapping: dict[CameraKeyType, str] = attrs.Factory(lambda: dict(TRANSFER_VIDEO_KEY_MAPPING))
    camera_control_key_mapping: Optional[dict[CameraKeyType, str]] = attrs.Factory(
        lambda: dict(TRANSFER_CONTROL_KEY_MAPPING)
    )
    # When set, the ``metas`` key (a JSON list) is unpacked into per-camera
    # dicts.  Required for transfer data; leave None for predict data.
    position_to_camera_mapping: Optional[dict[int, CameraKeyType]] = attrs.Factory(
        lambda: dict(INDEX_TO_CAMERA_MAPPING)
    )
    add_view_prefix_to_caption: bool = False
    append_camera_role_to_caption: bool = False
    add_camera_pose_info_to_caption: bool = False
    camera_prefix_mapping: Optional[dict[CameraKeyType, str]] = attrs.Factory(lambda: dict(DEFAULT_CAPTION_PREFIXES))
    use_two_pass_caption_format: bool = False
    separate_view_text_tokenization: bool = False
    # Independently blank each view's description before adding its camera header.
    per_view_caption_dropout_rate: float = 0.0
    camera_attribute_mapping: CameraAttributeMapping | None = attrs.Factory(
        lambda: {camera: dict(attributes) for camera, attributes in MADS_CAMERA_ATTRIBUTES.items()}
    )
    full_video_caption_config: dict[str, dict[str, float]] | None = None
    randomize_caption_window_start: bool = False
    num_cameras_to_keep: CameraCountSelection = None
    # Custom camera-subset policy. Mutually exclusive with
    # ``num_cameras_to_keep``, whose legacy behavior uses RandomCameraSampler.
    camera_sampler: CameraSampler | None = None
    # Condition on VT2V vision controls (edge/blur/depth/seg) instead of the pre-rendered
    # world-scenario render. The source pins one modality per row and supplies per-camera
    # control videos only for depth/seg, so control media becomes optional per sample.
    selected_control: bool = False
    load_sensor_rig: bool = False
    load_camera_geometry: bool = False
    allow_missing_camera_geometry: bool = False
    require_camera_poses: bool = False
    require_camera_calibration: bool = False
    filter_invalid_camera_calibration: bool = False
    # Keep a sample whose calibration is invalid or that the source loaded no geometry for,
    # with ``camera_geometry=None``, for models that support a per-sample fallback.
    fallback_invalid_camera_calibration: bool = False
    load_lidar: bool = False
    skip_missing_lidar: bool = True
    radar_tokenizer_training: bool = False
    # Radar tokenizer training only: False drops the historical duplicated first scan.
    radar_prepend_first_frame: bool = True
    skip_missing_radar: bool = True
    radar_modalities: tuple[RadarModality, ...] = ("radar", "map")
    # Sampling mix over ``radar_modalities``. None keeps the uniform draw; radar
    # tokenizer training oversamples radar because map grids are ~20x denser and
    # otherwise dominate the occupancy and gradient terms.
    radar_modality_weights: tuple[float, ...] | None = None
    # Radar tokenizer training only: drive UUIDs whose clips are dropped before decoding
    # (e.g. the held-out split). None (default) adds no filter.
    radar_exclude_drives: frozenset[str] | None = None
    # Return raw-resolution range+intensity+mask clips for tokenizer training.
    # This mode bypasses camera/caption/transfer formatting.
    lidar_tokenizer_training: bool = False
    lidar_range_projection: LidarRangeProjectionConfig | None = None
    lidar_tokenizer_v1: bool = False
    # When True, load sibling ``hdmap_rangemap`` and pack with lidar as
    # transfer control/target (both lidar-tokenizer ready). Implies ``load_lidar``.
    lidar_transfer: bool = False
    # When True, pack camera control/target and rangemap control/target as four items of one
    # sample for joint camera + LiDAR generation. Implies ``load_lidar``, and needs both camera
    # video and a camera control mapping, unlike ``lidar_transfer``.
    joint_cam_lidar_transfer: bool = False
    joint_cam_lidar_fixed_camera_frames: int | None = None
    # Fixed post-alignment window for equal self-forcing rollout schedules. Decode a
    # longer raw clip with ``num_video_frames`` to cover the sensor-start offset.
    joint_aligned_num_video_frames: int | None = None
    # Fraction of joint samples that keep only their camera stream, see
    # :class:`JointCamLidarToTrainingFormat`. Ignored unless ``joint_cam_lidar_transfer``.
    lidar_dropout_rate: float = 0.0
    # Drop only the clean LiDAR target prefix; RGB prefixes and HD-map controls remain.
    lidar_prefix_dropout_rate: float = 0.0
    # Joint view completion may condition every camera and generate only LiDAR or radar, see
    # :class:`JointCamLidarToTrainingFormat`. Requires ``joint_cam_lidar_transfer`` and
    # ``rgb_view_completion_probability > 0``. The recipe's loss must leave fully clean camera
    # items out of the camera mean: ``loss_reduction_mode="global_sample_mean"`` (recommended,
    # across ranks) or at least ``exclude_fully_conditioned_items=True`` (within each rank). The
    # default ``local_item_mean`` averages in a zero.
    rgb_view_completion_allows_all_views: bool = False
    # Of the joint samples that generate their LiDAR or radar, the fraction that condition every
    # camera and generate only those sensors (RGB-to-LiDAR, RGB-to-radar), see
    # :class:`JointCamLidarToTrainingFormat`. Requires ``joint_cam_lidar_transfer``.
    rgb_to_sensor_probability: float = 0.0
    # Joint camera + LiDAR: per-sample camera frame stride over the decoded source frames, e.g.
    # ``{1: 0.7, 3: 0.3}`` for 30 / 10 fps of a 30 fps recording, see
    # :class:`JointCamLidarToTrainingFormat`. Requires ``fps_downsample_factor=1``.
    camera_frame_stride_weights: dict[int, float] | None = attrs.field(
        default=None, converter=normalize_camera_frame_stride_weights
    )
    # Joint prediction: drop both control items, never either target.
    control_dropout_rate: float = 0.0
    # Joint camera + LiDAR only: also read the front radar where a row carries it, and draw each
    # sample's sensors from these weights over ``SENSOR_COMBINATIONS`` instead of
    # ``lidar_dropout_rate``. See :class:`JointCamLidarToTrainingFormat`.
    sensor_combination_weights: dict[str, float] | None = attrs.field(
        default=None, converter=normalize_sensor_combination_weights
    )
    # Whether the radar of these samples reads their captions, overriding the model's
    # ``multiview_attention.mask.radar_attends_captions`` per sample; None defers to the model. Needs a sensor
    # combination with radar. See :class:`JointCamLidarToTrainingFormat`.
    radar_attends_captions: bool | None = None
    # Surround radar (surround_radar.py): extra radars of the rig (multi_radar names, e.g. the four Hella Gen6 corners)
    # rasterized on the fly from the row's raw radar tar with their own SD map, appended as [map, radar] per sensor after
    # the front's pair on every sample that keeps radar. None = the front radar only. Lance only; needs a sensor
    # combination with radar and correct_radar_mount (the rig).
    radar_surround_sensors: tuple[str, ...] | None = attrs.field(
        default=None, validator=lambda instance, attribute, value: _validate_radar_surround_sensors(value)
    )
    # Corners rasterized concurrently per sample (threads in the loader worker; ~2x faster with 4 on real rows). A
    # loader setting, not a recipe value.
    radar_surround_build_threads: int = 1
    # Joint camera + LiDAR + radar only: probability that a radar sample has its whole camera clean (given) rather than
    # generated; see JointCamLidarToTrainingFormat. 0 = never (the release's transfer task).
    camera_clean_probability: float = 0.0
    # Sweep rate of the LiDAR recording, which mRoPE needs to place sweeps in seconds.
    lidar_fps: float = 10.0
    # Name of the ``_SYSTEM_PROMPTS`` entry the transfer text tokenizer emits. ``None`` keeps the task-derived
    # default (``av_multiview_transfer`` for a camera rig, ``av_joint_camera_lidar_transfer`` for joint packs).
    # Multi-view editing sets ``"av_multiview_edit"``: its control slot holds the clean source rig, not a WSM render.
    text_task: str | None = None
    # When True, pack camera control/target and radar BEV control/target as four items of one
    # sample for joint camera + radar generation. Unlike the LiDAR recipe this needs no sibling
    # control modality: one radar tar yields both the HD-map control and the radar target.
    joint_cam_radar_transfer: bool = False
    # Fraction of joint samples that keep only their camera stream, see
    # :class:`JointCamRadarToTrainingFormat`. Ignored unless ``joint_cam_radar_transfer``.
    radar_dropout_rate: float = 0.0
    # When True, pack camera control/target, rangemap control/target, and radar BEV
    # control/target as six items of one sample. Implies ``load_lidar``. Exclusive
    # with the pairwise joint flags: those two augmentors would compete for the
    # vision stream's two items.
    joint_cam_lidar_radar_transfer: bool = False
    # Cycle rate of the radar recording, which mRoPE needs to place scans in seconds. None
    # keeps the ARS 620's rate.
    radar_fps: float | None = None
    # Place each radar scan at its real (manifest ``video_frame``) time rather than at
    # ``index / radar_fps`` from a shared camera frame, and keep the whole camera window; see
    # :class:`JointCamRadarToTrainingFormat`. Off reproduces the runs made before it existed.
    # Supported by ``joint_cam_radar_transfer`` and by surround radar (``radar_surround_sensors``),
    # where it times the front's scans as the corners' are; see :class:`JointCamLidarToTrainingFormat`.
    # None (the default) turns it on exactly for surround radar, where the front's grid placement is a bug; the
    # front-only camera + radar recipes choose it themselves (``_make_cam_radar_transfer_experiment``). False keeps the
    # grid placement by name, for continuing a run that trained with it.
    radar_scan_time_positions: bool | None = None
    # Dtype of the joint radar and HD-map grids, by torch name; see ``ExtractRadarTransferWindow``.
    radar_grid_dtype: str = attrs.field(default="float32", validator=attrs.validators.in_(("float32", "bfloat16")))
    # Roll the radar and HD-map rasters upright on the clips whose radar is mounted upside
    # down, see :class:`ExtractRadarTransferWindow`. Needs the rig, so it binds the rig
    # sibling shard, and drops clips whose mount cannot be determined. Only meaningful for
    # the joint camera + radar recipes, where a mirrored raster disagrees with the camera.
    correct_radar_mount: bool = True
    # Caption text and timing source only for ``lidar_transfer`` with ``camera_keys=()``.
    lidar_only_caption_camera: CameraKeyType = DEFAULT_LIDAR_TRANSFER_CAPTION_CAMERA
    # Use captions from only this camera.  For single-view experiments this is
    # set to ``"camera_front_wide_120fov"``.  When ``None`` every camera uses
    # its own caption.
    single_caption_camera_name: Optional[CameraKeyType] = "camera_front_wide_120fov"
    # Probability of using only ``single_caption_camera_name`` when that camera
    # is selected. Non-primary views keep their camera labels but receive empty
    # content captions.
    single_caption_probability: float = 1.0
    # Raw keys copied through frame extraction for downstream source-specific
    # training-format augmentors.
    passthrough_keys: list[str] | None = None
    # Treat ``camera_keys`` as an upper bound rather than a requirement, for a source that
    # binds each row's own streams and so cannot fill every camera on every sample.
    camera_order_from_sample: bool = False

    def __attrs_post_init__(self) -> None:
        """Validate camera key consistency."""
        if self.load_sensor_rig and not (self.load_camera_geometry and self.require_camera_calibration):
            raise ValueError("load_sensor_rig requires camera geometry and native calibration")
        if (self.require_camera_poses or self.require_camera_calibration) and not self.load_camera_geometry:
            raise ValueError("require_camera_poses / require_camera_calibration require load_camera_geometry=True")
        if self.filter_invalid_camera_calibration and not self.require_camera_calibration:
            raise ValueError("filter_invalid_camera_calibration requires require_camera_calibration=True")
        if self.fallback_invalid_camera_calibration and not self.require_camera_calibration:
            raise ValueError("fallback_invalid_camera_calibration requires require_camera_calibration=True")
        if self.fallback_invalid_camera_calibration and self.filter_invalid_camera_calibration:
            raise ValueError("Invalid camera calibration is either filtered or falls back, not both")
        if not 0.0 <= self.lidar_prefix_dropout_rate <= 1.0:
            raise ValueError(f"lidar_prefix_dropout_rate must be in [0, 1], got {self.lidar_prefix_dropout_rate}")
        if self.lidar_prefix_dropout_rate > 0 and not self.joint_cam_lidar_transfer:
            raise ValueError("lidar_prefix_dropout_rate requires joint_cam_lidar_transfer")
        if self.rgb_view_completion_allows_all_views and not self.joint_cam_lidar_transfer:
            raise ValueError("rgb_view_completion_allows_all_views requires joint_cam_lidar_transfer")
        if not 0.0 <= self.rgb_to_sensor_probability <= 1.0:
            raise ValueError(f"rgb_to_sensor_probability must be in [0, 1], got {self.rgb_to_sensor_probability}")
        if self.rgb_to_sensor_probability > 0 and not self.joint_cam_lidar_transfer:
            raise ValueError("rgb_to_sensor_probability requires joint_cam_lidar_transfer")
        if self.camera_frame_stride_weights is not None:
            if not self.joint_cam_lidar_transfer:
                raise ValueError("camera_frame_stride_weights requires joint_cam_lidar_transfer")
            if self.fps_downsample_factor != 1:
                raise ValueError(
                    "camera_frame_stride_weights strides over every decoded source frame; "
                    f"set fps_downsample_factor=1, got {self.fps_downsample_factor}"
                )
        if not 0.0 <= self.control_dropout_rate <= 1.0:
            raise ValueError(f"control_dropout_rate must be in [0, 1], got {self.control_dropout_rate}")
        if self.control_dropout_rate > 0 and not self.joint_cam_lidar_transfer:
            raise ValueError("control_dropout_rate requires joint_cam_lidar_transfer")
        if self.joint_aligned_num_video_frames is not None and not self.joint_cam_lidar_transfer:
            raise ValueError("joint_aligned_num_video_frames requires joint_cam_lidar_transfer")
        if self.radar_surround_sensors:
            resolve_surround_sensors(tuple(self.radar_surround_sensors))
            if not (optional_radar_enabled(self) and self.correct_radar_mount):
                raise ValueError(
                    "radar_surround_sensors needs a sensor combination with radar and correct_radar_mount (the rig)"
                )
        if self.camera_clean_probability and not optional_radar_enabled(self):
            raise ValueError("camera_clean_probability needs a joint camera + LiDAR recipe with a radar combination")
        if self.sensor_combination_weights is not None:
            if not self.joint_cam_lidar_transfer:
                raise ValueError("sensor_combination_weights requires joint_cam_lidar_transfer")
            if self.lidar_dropout_rate > 0:
                raise ValueError("sensor_combination_weights decides LiDAR per sample; leave lidar_dropout_rate at 0")
        if self.radar_attends_captions is not None and not (
            self.sensor_combination_weights is not None
            and any(weight > 0 for name, weight in self.sensor_combination_weights.items() if name.endswith("radar"))
        ):
            raise ValueError("radar_attends_captions needs a sensor combination with radar")
        if self.load_camera_geometry and (self.lidar_transfer or self.lidar_tokenizer_training):
            raise ValueError("load_camera_geometry requires a camera output")
        if self.lidar_tokenizer_training:
            if self.lidar_transfer:
                raise ValueError("lidar_tokenizer_training and lidar_transfer are mutually exclusive")
            self.load_lidar = True
            self.camera_keys = ()
            self.single_caption_camera_name = None
            self.num_cameras_to_keep = None
            self.camera_sampler = None
        if self.radar_tokenizer_training:
            if (
                self.load_lidar
                or self.lidar_tokenizer_training
                or self.lidar_transfer
                or self.joint_cam_lidar_transfer
                or self.joint_cam_lidar_radar_transfer
            ):
                raise ValueError("radar_tokenizer_training is mutually exclusive with LiDAR loading modes")
            if self.joint_cam_radar_transfer:
                raise ValueError("radar_tokenizer_training and joint_cam_radar_transfer are mutually exclusive")
            self.camera_keys = ()
            self.single_caption_camera_name = None
            self.num_cameras_to_keep = None
            self.camera_sampler = None
        if self.radar_exclude_drives is not None and not self.radar_tokenizer_training:
            raise ValueError("radar_exclude_drives applies only to radar_tokenizer_training")
        if self.radar_scan_time_positions is None:
            self.radar_scan_time_positions = bool(self.radar_surround_sensors)
        if self.radar_scan_time_positions and not (self.joint_cam_radar_transfer or self.radar_surround_sensors):
            raise ValueError("radar_scan_time_positions applies only to joint_cam_radar_transfer or surround radar")
        if self.lidar_transfer:
            self.load_lidar = True
        if self.joint_cam_lidar_transfer:
            self.load_lidar = True
            if self.lidar_transfer:
                raise ValueError("joint_cam_lidar_transfer and lidar_transfer are mutually exclusive modes")
            if not self.camera_keys:
                raise ValueError("joint_cam_lidar_transfer needs at least one camera key")
            if self.camera_control_key_mapping is None:
                raise ValueError("joint_cam_lidar_transfer needs camera_control_key_mapping for the camera control")
        if self.joint_cam_radar_transfer:
            # Both joint recipes pack the vision stream as [control, target], so a run asking
            # for both would have two augmentors competing for the same two items.
            if (
                self.joint_cam_lidar_transfer
                or self.lidar_transfer
                or self.lidar_tokenizer_training
                or self.joint_cam_lidar_radar_transfer
            ):
                raise ValueError("joint_cam_radar_transfer and the LiDAR transfer modes are mutually exclusive")
            if not self.camera_keys:
                raise ValueError("joint_cam_radar_transfer needs at least one camera key")
            if self.camera_control_key_mapping is None:
                raise ValueError("joint_cam_radar_transfer needs camera_control_key_mapping for the camera control")
        if self.joint_cam_lidar_radar_transfer:
            self.load_lidar = True
            if (
                self.joint_cam_lidar_transfer
                or self.joint_cam_radar_transfer
                or self.lidar_transfer
                or self.lidar_tokenizer_training
                or self.radar_tokenizer_training
            ):
                raise ValueError(
                    "joint_cam_lidar_radar_transfer is mutually exclusive with the pairwise joint "
                    "and tokenizer-training modes"
                )
            if not self.camera_keys:
                raise ValueError("joint_cam_lidar_radar_transfer needs at least one camera key")
            if self.camera_control_key_mapping is None:
                raise ValueError(
                    "joint_cam_lidar_radar_transfer needs camera_control_key_mapping for the camera control"
                )
        required_camera_mappings = [
            "camera_view_mapping",
            "camera_caption_key_mapping",
            "camera_video_key_mapping",
            "camera_control_key_mapping",
        ]
        if self.add_view_prefix_to_caption and not self.separate_view_text_tokenization:
            required_camera_mappings.append("camera_prefix_mapping")
        # Attributes are read only by the natural-language sampled-rig prefix, and
        # they default to the AV rig's. Demanding coverage when nothing reads them
        # would reject another domain's rig over an unused mapping.
        if self.separate_view_text_tokenization and self.add_view_prefix_to_caption:
            required_camera_mappings.append("camera_attribute_mapping")
        if self.separate_view_text_tokenization and self.add_view_prefix_to_caption:
            required_camera_mappings.append("camera_attribute_mapping")
        validate_separate_view_text_tokenization(
            enabled=self.separate_view_text_tokenization,
            camera_order=self.camera_keys,
            single_caption_camera_name=self.single_caption_camera_name,
            single_caption_probability=self.single_caption_probability,
            use_two_pass_caption_format=self.use_two_pass_caption_format,
            full_video_caption_config=self.full_video_caption_config,
            per_view_caption_dropout_rate=self.per_view_caption_dropout_rate,
            add_view_prefix_to_caption=self.add_view_prefix_to_caption,
            append_camera_role_to_caption=self.append_camera_role_to_caption,
        )
        for camera_key in self.camera_keys:
            for attr_name in required_camera_mappings:
                attr = getattr(self, attr_name)
                if attr is not None and camera_key not in attr:
                    raise ValueError(f"Camera key {camera_key} not found in `{attr_name}` mapping!")
        if self.load_lidar and not self.camera_keys and not self.lidar_tokenizer_training:
            if self.lidar_only_caption_camera not in self.camera_caption_key_mapping:
                raise ValueError(
                    f"lidar_only_caption_camera {self.lidar_only_caption_camera} "
                    "not found in camera_caption_key_mapping"
                )
            # Lidar-only: no camera is decoded, so the camera checks below do not apply.
            return
        if self.single_caption_camera_name is not None:
            if self.single_caption_camera_name not in self.camera_keys:
                raise ValueError(f"Single caption camera key {self.single_caption_camera_name} not in camera keys!")
        if self.camera_sampler is not None and self.num_cameras_to_keep is not None:
            raise ValueError("Set either camera_sampler or num_cameras_to_keep, not both")
        validate_camera_count_selection(self.num_cameras_to_keep, max_cameras=len(self.camera_keys))
        if self.camera_sampler is not None:
            missing_sampler_cameras = set(self.camera_sampler.camera_names) - set(self.camera_keys)
            if missing_sampler_cameras:
                raise ValueError(
                    f"camera_sampler requires cameras not present in camera_keys: {sorted(missing_sampler_cameras)}"
                )


# ---------------------------------------------------------------------------
# Helper: build augmentors + dataset keys from config
# ---------------------------------------------------------------------------


def optional_radar_enabled(augmentation_config: MultiviewAugmentationConfig) -> bool:
    """Whether a joint camera + LiDAR recipe also reads radar, on the rows that carry it."""
    weights = augmentation_config.sensor_combination_weights
    return (
        augmentation_config.joint_cam_lidar_transfer
        and weights is not None
        and any(weight > 0 for name, weight in weights.items() if name.endswith("radar"))
    )


def lidar_range_needed(augmentation_config: MultiviewAugmentationConfig) -> bool:
    """Whether any sample of this recipe can keep LiDAR, so the LiDAR range tar must be read.

    Derived from the sensor combinations, not set per experiment: a joint camera + LiDAR recipe whose
    ``sensor_combination_weights`` give every combination that carries LiDAR (``camera_lidar``,
    ``camera_lidar_radar``) zero weight never packs a LiDAR sweep, so its tar is dead weight. Every other
    recipe that loads LiDAR (no weights, any weighted LiDAR combination, transfer and tokenizer modes)
    keeps reading it. So does a recipe with ``skip_missing_lidar=False``: it asks for a raise on a missing
    LiDAR member, which only reading the member can detect.
    """
    if not augmentation_config.load_lidar:
        return False
    weights = augmentation_config.sensor_combination_weights
    if (
        not augmentation_config.joint_cam_lidar_transfer
        or weights is None
        or not augmentation_config.skip_missing_lidar
    ):
        return True
    return any(weight > 0 for name, weight in weights.items() if "lidar" in name)


def radar_mount_correction_enabled(augmentation_config: MultiviewAugmentationConfig) -> bool:
    """Whether this recipe rolls upside-down radar rasters upright.

    Only the joint camera + radar recipes care: a mirrored raster is
    self-consistent, and it is the camera in the same sample that disagrees with
    it. Radar tokenizer training sees no camera, so it is left alone.
    """
    return augmentation_config.correct_radar_mount and (
        augmentation_config.joint_cam_radar_transfer
        or augmentation_config.joint_cam_lidar_radar_transfer
        or optional_radar_enabled(augmentation_config)
    )


def make_augmentations(
    augmentation_config: MultiviewAugmentationConfig,
    *,
    is_train: bool = True,
    tokenizer_config: object | None = None,
    cfg_dropout_rate: float = 0.1,
    use_system_prompt: bool = True,
    conditioning_config: dict[int, float] | None = None,
    rgb_view_completion_probability: float = 0.0,
    lidar_conditioning_probability: float = 0.0,
    radar_conditioning_probability: float = 0.0,
    append_duration_fps_timestamps: bool = False,
    append_resolution_info: bool = False,
    share_vision_temporal_positions: bool = True,
    enable_per_camera_vae_encoding: bool = False,
) -> tuple[dict[str, Augmentor], list[str]]:
    """Build augmentation pipeline and required dataset keys."""

    augmentations: dict[str, Augmentor] = {}
    if augmentation_config.radar_exclude_drives is not None:
        # First, so an excluded clip is dropped before any augmentor decodes it.
        augmentations["exclude_radar_drives"] = ExcludeRadarDrives(augmentation_config.radar_exclude_drives)
    lidar_transfer = augmentation_config.lidar_transfer
    lidar_only = augmentation_config.load_lidar and not augmentation_config.camera_keys
    joint_cam_lidar = augmentation_config.joint_cam_lidar_transfer
    joint_cam_radar = augmentation_config.joint_cam_radar_transfer
    joint_cam_lidar_radar = augmentation_config.joint_cam_lidar_radar_transfer
    # Joint camera + LiDAR with radar on the rows that carry it.
    optional_radar = optional_radar_enabled(augmentation_config)
    correct_radar_mount = radar_mount_correction_enabled(augmentation_config)
    selected_control = augmentation_config.selected_control
    wsm_config = augmentation_config.wsm_loss_config
    if wsm_config is not None:
        if (
            not enable_per_camera_vae_encoding
            or lidar_only
            or selected_control
            or augmentation_config.camera_control_key_mapping is None
        ):
            raise ValueError("WSM loss requires per-camera RGB encoding and rendered WSM controls")
        if not isinstance(wsm_config, WSMMaskConfig):
            wsm_config = WSMMaskConfig(**wsm_config)
        if any(size % wsm_config.spatial_compression for size in augmentation_config.resolution_hw):
            raise ValueError("WSM output resolution must be divisible by spatial_compression")
        # Requested windows may include slack (e.g. 65 or 400 frames); formatters
        # align their final windows to 1+4k. Do not reject those valid requests.
        if wsm_config.temporal_compression != 4:
            raise ValueError("WSM temporal_compression must match the multiview formatter's 1+4k frame grid")
    control_key = MULTIVIEW_CONTROL_KEY
    # Edge/blur-only mixtures need no per-camera control media, so transfer packing is
    # keyed off the vision-control flag as well as the control key mapping.
    camera_transfer = selected_control or augmentation_config.camera_control_key_mapping is not None
    if not 0.0 <= rgb_view_completion_probability <= 1.0:
        raise ValueError(f"rgb_view_completion_probability must be in [0, 1], got {rgb_view_completion_probability}.")
    if not 0.0 <= lidar_conditioning_probability <= 1.0:
        raise ValueError(f"lidar_conditioning_probability must be in [0, 1], got {lidar_conditioning_probability}.")
    if lidar_conditioning_probability > 0 and not (joint_cam_lidar or joint_cam_lidar_radar):
        raise ValueError(
            "lidar_conditioning_probability is read only by joint camera + LiDAR packing; "
            "set joint_cam_lidar_transfer=True or joint_cam_lidar_radar_transfer=True or leave it at 0.0."
        )
    if not 0.0 <= radar_conditioning_probability <= 1.0:
        raise ValueError(f"radar_conditioning_probability must be in [0, 1], got {radar_conditioning_probability}.")
    if radar_conditioning_probability > 0 and not (joint_cam_radar or joint_cam_lidar_radar or optional_radar):
        raise ValueError(
            "radar_conditioning_probability is read only by joint camera + radar packing; set "
            "joint_cam_radar_transfer=True, joint_cam_lidar_radar_transfer=True or sensor_combination_weights "
            "with radar, or leave it at 0.0."
        )
    if augmentation_config.rgb_view_completion_allows_all_views and rgb_view_completion_probability == 0:
        # Checked here rather than in the config: the probability is a separate factory argument.
        raise ValueError(
            "rgb_view_completion_allows_all_views extends view completion, which is off: "
            "set rgb_view_completion_probability > 0 or leave the flag off."
        )
    if rgb_view_completion_probability > 0:
        # The augmentor dispatch below gives the LiDAR branches precedence over ``camera_transfer``,
        # and ``camera_control_key_mapping`` -- which is what makes ``camera_transfer`` true -- is
        # left set for both of them, so a plain ``not camera_transfer`` check would pass here and
        # then silently build an augmentor that drops the setting. Name the supported branches.
        if lidar_transfer:
            raise ValueError(
                "View completion needs camera views to complete, and lidar_transfer packs the "
                "range streams alone. Use joint_cam_lidar_transfer=True for camera + LiDAR."
            )
        if not (camera_transfer or joint_cam_lidar or joint_cam_lidar_radar):
            raise ValueError("View completion is supported only for camera transfer datasets.")
        if not enable_per_camera_vae_encoding:
            raise ValueError("View completion requires enable_per_camera_vae_encoding=True.")
        camera_count_selection = augmentation_config.num_cameras_to_keep
        statically_single_view = len(augmentation_config.camera_keys) < 2 or (
            augmentation_config.camera_sampler is not None and len(augmentation_config.camera_sampler.camera_names) < 2
        )
        may_sample_single_view = statically_single_view
        if augmentation_config.camera_sampler is None:
            if isinstance(camera_count_selection, int):
                statically_single_view = camera_count_selection == 1
                may_sample_single_view = statically_single_view
            elif isinstance(camera_count_selection, Mapping):
                selectable_counts = [count for count, weight in camera_count_selection.items() if weight > 0]
                statically_single_view = bool(selectable_counts) and max(selectable_counts) == 1
                may_sample_single_view = 1 in selectable_counts
            elif isinstance(camera_count_selection, Sequence) and camera_count_selection:
                statically_single_view = max(camera_count_selection) == 1
                may_sample_single_view = 1 in camera_count_selection
        else:
            # CameraSampler exposes only sample() and the union of camera names, so a
            # custom implementation cannot generally prove its minimum sampled count.
            may_sample_single_view = True
        if statically_single_view:
            raise ValueError("View completion requires a configuration that can sample at least two camera views.")
        if may_sample_single_view:
            log.warning(
                "View completion is enabled for a camera selection that can emit one view or cannot be "
                "proven multiview statically. Single-view samples fall back to temporal conditioning, "
                "so the realized completion rate may be lower than rgb_view_completion_probability."
            )
    # A recipe whose sensor combinations never keep LiDAR does not read the LiDAR tar at all.
    skip_lidar_tar = augmentation_config.load_lidar and not lidar_range_needed(augmentation_config)
    rangemap_keys = [] if skip_lidar_tar else [LIDAR_RANGEMAP_KEY]
    if lidar_transfer or joint_cam_lidar or joint_cam_lidar_radar:
        rangemap_keys.append(HDMAP_RANGEMAP_KEY)
    lidar_passthrough_keys = list(rangemap_keys) + [RANGEMAP_COMPAT_CLIP_KEY]

    if augmentation_config.load_lidar:
        # The MADS v1 range modalities live below ``.../lidar/``. WebDataset
        # flattens slashes to underscores in decoded sample keys.
        augmentations["normalize_nested_rangemap_keys"] = NormalizeNestedRangemapKeys()
        augmentations["filter_missing_lidar"] = FilterMissingData(
            rangemap_keys, skip_missing=augmentation_config.skip_missing_lidar
        )
    if augmentation_config.radar_tokenizer_training or joint_cam_radar or joint_cam_lidar_radar or optional_radar:
        # The MADS v1 processed radar clip lives below ``radar_processed/``. WebDataset
        # flattens slashes to underscores in decoded sample keys.
        augmentations["normalize_nested_radar_keys"] = NormalizeNestedRadarKeys()
    if augmentation_config.radar_tokenizer_training or joint_cam_radar or joint_cam_lidar_radar:
        # Optional radar keeps the rows without it, so it filters nothing here.
        augmentations["filter_missing_radar"] = FilterMissingData(
            [RADAR_BEV_KEY], skip_missing=augmentation_config.skip_missing_radar
        )
    if augmentation_config.radar_tokenizer_training:
        augmentations["extract_radar_tokenizer_clip"] = ExtractRadarTokenizerClip(
            num_source_frames=augmentation_config.num_video_frames,
            prepend_first_frame=augmentation_config.radar_prepend_first_frame,
            is_train=is_train,
            modalities=augmentation_config.radar_modalities,
            modality_weights=augmentation_config.radar_modality_weights,
        )
        return augmentations, [RADAR_BEV_STORAGE_KEY]
    if augmentation_config.lidar_tokenizer_training:
        augmentations["extract_lidar_tokenizer_clip"] = ExtractLidarTokenizerClip(
            num_source_frames=augmentation_config.num_video_frames,
            is_train=is_train,
            range_projection=augmentation_config.lidar_range_projection,
        )
        return augmentations, [LIDAR_RANGEMAP_STORAGE_KEY]
    if augmentation_config.position_to_camera_mapping is not None:
        augmentations["unpack_metas"] = UnpackMetas(
            position_to_camera_mapping=augmentation_config.position_to_camera_mapping
        )

    if lidar_only:
        augmentations["extract_lidar_transfer_window"] = ExtractLidarTransferWindow(
            num_frames=augmentation_config.num_video_frames,
            fps_downsample_factor=augmentation_config.fps_downsample_factor,
            caption_probability=augmentation_config.caption_probability,
            camera_caption_key_mapping=augmentation_config.camera_caption_key_mapping,
            caption_camera_name=augmentation_config.lidar_only_caption_camera,
            passthrough_keys=lidar_passthrough_keys,
            native_caption_window=augmentation_config.lidar_native_caption_window,
        )
    else:
        passthrough_keys = list(lidar_passthrough_keys) if augmentation_config.load_lidar else []
        if joint_cam_radar or joint_cam_lidar_radar or optional_radar:
            # The extractor emits a fresh sample dict, so the radar tar has to be carried
            # across to :class:`ExtractRadarTransferWindow`, which reads the camera window
            # this extractor chose.
            passthrough_keys.append(RADAR_BEV_KEY)
            if augmentation_config.radar_surround_sensors:
                # Surround radar: the raw radar tar and the SD-map streams the corners are rasterized from.
                passthrough_keys.extend((SURROUND_RAW_RADAR_KEY, SURROUND_MAP_PAYLOADS_KEY))
        if augmentation_config.load_camera_geometry and not lidar_transfer:
            passthrough_keys.extend((SOURCE_GEOMETRY_KEY, SOURCE_CALIBRATION_ERROR_KEY))
        if (augmentation_config.load_camera_geometry and not lidar_transfer) or correct_radar_mount:
            passthrough_keys.append(SOURCE_RIG_JSON_KEY)
        if selected_control:
            # The extractor emits a fresh sample dict, so the row's modality choice has
            # to be carried across explicitly for ``AddMultiviewSelectedControl``.
            passthrough_keys.append(SELECTED_CONTROL_MODALITY_KEY)
        passthrough_keys.extend(augmentation_config.passthrough_keys or [])
        augmentations["extract_frames_and_captions"] = ExtractFramesAndCaptions(
            camera_order=augmentation_config.camera_keys,
            num_frames=augmentation_config.num_video_frames,
            resolution_hw=augmentation_config.resolution_hw,
            fps_downsample_factor=augmentation_config.fps_downsample_factor,
            caption_probability=augmentation_config.caption_probability,
            camera_view_mapping=augmentation_config.camera_view_mapping,
            camera_caption_key_mapping=augmentation_config.camera_caption_key_mapping,
            camera_video_key_mapping=augmentation_config.camera_video_key_mapping,
            camera_control_key_mapping=(None if lidar_transfer else augmentation_config.camera_control_key_mapping),
            control_output_key=control_key,
            control_optional=selected_control,
            add_view_prefix_to_caption=augmentation_config.add_view_prefix_to_caption,
            append_camera_role_to_caption=augmentation_config.append_camera_role_to_caption,
            camera_prefix_mapping=augmentation_config.camera_prefix_mapping,
            use_two_pass_caption_format=augmentation_config.use_two_pass_caption_format,
            separate_view_text_tokenization=augmentation_config.separate_view_text_tokenization,
            per_view_caption_dropout_rate=augmentation_config.per_view_caption_dropout_rate,
            camera_attribute_mapping=augmentation_config.camera_attribute_mapping,
            single_caption_camera_name=augmentation_config.single_caption_camera_name,
            single_caption_probability=augmentation_config.single_caption_probability,
            full_video_caption_config=augmentation_config.full_video_caption_config,
            randomize_caption_window_start=augmentation_config.randomize_caption_window_start,
            num_cameras_to_keep=augmentation_config.num_cameras_to_keep,
            camera_sampler=augmentation_config.camera_sampler,
            passthrough_keys=passthrough_keys or None,
            camera_order_from_sample=augmentation_config.camera_order_from_sample,
            first_caption_paragraph_only=augmentation_config.first_caption_paragraph_only,
            require_full_num_frames=augmentation_config.require_full_num_frames,
            defer_camera_alignment=joint_cam_lidar,
            minimum_num_frames=(augmentation_config.joint_aligned_num_video_frames if joint_cam_lidar else None),
            wsm_loss_config=wsm_config,
        )

    if selected_control:
        # Must run before the duration/resolution augmentors so the packed ``video`` is
        # still the plain target tensor when edge/blur are derived from it.
        augmentations["add_selected_control"] = AddMultiviewSelectedControl(control_key=control_key)

    if augmentation_config.load_lidar and not skip_lidar_tar:
        augmentations["extract_lidar_range"] = ExtractLidarRange(
            tokenizer_v1=augmentation_config.lidar_tokenizer_v1,
            range_projection=augmentation_config.lidar_range_projection,
        )
    if lidar_transfer or joint_cam_lidar or joint_cam_lidar_radar:
        augmentations["extract_hdmap_range"] = ExtractHdmapRange(
            tokenizer_v1=augmentation_config.lidar_tokenizer_v1,
            range_projection=augmentation_config.lidar_range_projection,
        )
        if skip_lidar_tar:
            augmentations["use_hdmap_sweeps_as_lidar_clock"] = UseHdmapSweepsAsLidarClock()
        augmentations["align_lidar_clips"] = AlignLidarClips()
    if lidar_transfer or lidar_only:
        augmentations["describe_lidar_target_clip"] = DescribeLidarTargetClip()
    if joint_cam_radar or joint_cam_lidar_radar or optional_radar:
        # One tar holds both the control and the target, so there is no second clip to align: one
        # scan list drives both. Optional radar feeds the joint camera + LiDAR formatter, which draws
        # whether a sample keeps radar, so it decodes the grids itself, for the scans it keeps.
        augmentations["extract_radar_transfer_window"] = ExtractRadarTransferWindow(
            mount_correction=correct_radar_mount,
            scan_video_frames=augmentation_config.radar_scan_time_positions is True,
            optional=optional_radar,
            defer_decode=optional_radar,
            grid_dtype=getattr(torch, augmentation_config.radar_grid_dtype),
        )
        if augmentation_config.radar_surround_sensors:
            # Binds the corners' inputs only for a row with a usable front window; the formatter rasterizes the
            # scans it keeps, and only when it keeps radar.
            augmentations["extract_surround_radar_windows"] = ExtractSurroundRadarWindows(
                tuple(augmentation_config.radar_surround_sensors),
                rig_key=SOURCE_RIG_JSON_KEY,
                front_plan_key=RADAR_DECODE_PLAN_KEY,
                grid_dtype=getattr(torch, augmentation_config.radar_grid_dtype),
                build_threads=augmentation_config.radar_surround_build_threads,
            )

    remove_keys = [
        "padding_mask",
        "original_hw",
        "camera_keys_selection",
        "chunk_index",
        "frame_indices",
    ]
    if correct_radar_mount and not augmentation_config.load_camera_geometry:
        # Bound for the mount check alone, so no FinalizeCameraGeometry runs to consume it.
        remove_keys.append(SOURCE_RIG_JSON_KEY)

    if (
        (not lidar_transfer)
        and (not joint_cam_lidar)
        and (not joint_cam_radar)
        and (not joint_cam_lidar_radar)
        and camera_transfer
    ):
        remove_keys.append(control_key)

    if augmentation_config.first_caption_paragraph_only and (lidar_transfer or lidar_only):
        augmentations["first_caption_paragraph"] = FirstCaptionParagraph()

    augmentations["duration_fps_timestamps"] = DurationFPSTextTimeStamps(
        input_keys=["ai_caption", "video", "fps"],
        output_keys=["ai_caption", "conditioning_duration", "duration_fps_template"],
        args={
            "caption_key": "ai_caption",
            "video_key": "video",
            "fps_key": "fps",
            "num_frames_key": "num_video_frames_per_view",
            # Caption layout must not change the integer duration used by existing checkpoints.
            "enabled": append_duration_fps_timestamps,
            # Open the metadata as its own "Meta:" paragraph, the single-view video and audio prompt format.
            "separator": CAPTION_META_SEPARATOR,
            "force_separator": True,
        },
    )

    augmentations["resolution_info"] = ResolutionTextInfo(
        input_keys=["ai_caption", "video", "image_size"],
        output_keys=["ai_caption"],
        args={
            "caption_key": "ai_caption",
            "image_key": "video",
            "enabled": append_resolution_info,
            # Without duration metadata, resolution opens the "Meta:" paragraph; otherwise it continues it.
            **(
                {} if append_duration_fps_timestamps else {"separator": CAPTION_META_SEPARATOR, "force_separator": True}
            ),
        },
    )

    if lidar_transfer:
        # Pack after duration/resolution so caption metadata uses the target clip length.
        augmentations["lidar_transfer_to_training_format"] = LidarTransferToTrainingFormat(
            conditioning_config=conditioning_config,
        )
    elif lidar_only:
        augmentations["lidar_generation_to_training_format"] = LidarGenerationToTrainingFormat(
            conditioning_config=conditioning_config,
        )
    elif joint_cam_lidar_radar:
        augmentations["joint_cam_lidar_radar_to_training_format"] = JointCamLidarRadarToTrainingFormat(
            control_key=control_key,
            camera_resolution_hw=augmentation_config.resolution_hw,
            lidar_fps=augmentation_config.lidar_fps,
            radar_fps=(DEFAULT_RADAR_FPS if augmentation_config.radar_fps is None else augmentation_config.radar_fps),
            max_camera_frames=augmentation_config.num_video_frames,
            conditioning_config=conditioning_config,
            rgb_view_completion_probability=rgb_view_completion_probability,
            lidar_conditioning_probability=lidar_conditioning_probability,
            radar_conditioning_probability=radar_conditioning_probability,
            enable_per_camera_vae_encoding=enable_per_camera_vae_encoding,
            lidar_dropout_rate=augmentation_config.lidar_dropout_rate,
            radar_dropout_rate=augmentation_config.radar_dropout_rate,
        )
    elif joint_cam_lidar:
        # Write duration/resolution inside the formatter after sensor alignment,
        # while the camera is still the sole ``video`` tensor. The camera's 4x
        # temporal compression keeps the ``SequencePlanAugmentor`` default below.
        augmentations["joint_cam_lidar_to_training_format"] = JointCamLidarToTrainingFormat(
            control_key=control_key,
            camera_resolution_hw=augmentation_config.resolution_hw,
            lidar_fps=augmentation_config.lidar_fps,
            max_camera_frames=augmentation_config.num_video_frames,
            fixed_camera_frames=augmentation_config.joint_cam_lidar_fixed_camera_frames,
            exact_camera_frames=augmentation_config.joint_aligned_num_video_frames,
            conditioning_config=conditioning_config,
            rgb_view_completion_probability=rgb_view_completion_probability,
            rgb_view_completion_allows_all_views=augmentation_config.rgb_view_completion_allows_all_views,
            lidar_conditioning_probability=lidar_conditioning_probability,
            enable_per_camera_vae_encoding=enable_per_camera_vae_encoding,
            lidar_dropout_rate=augmentation_config.lidar_dropout_rate,
            lidar_prefix_dropout_rate=augmentation_config.lidar_prefix_dropout_rate,
            control_dropout_rate=augmentation_config.control_dropout_rate,
            skip_uncovered_window_starts=skip_lidar_tar,
            caption_augmentors=(
                augmentations.pop("duration_fps_timestamps"),
                augmentations.pop("resolution_info"),
            ),
            radar_fps=(DEFAULT_RADAR_FPS if augmentation_config.radar_fps is None else augmentation_config.radar_fps),
            sensor_combination_weights=augmentation_config.sensor_combination_weights,
            radar_conditioning_probability=radar_conditioning_probability,
            surround_radar_sensors=augmentation_config.radar_surround_sensors,
            camera_clean_probability=augmentation_config.camera_clean_probability,
            radar_attends_captions=augmentation_config.radar_attends_captions,
            rgb_to_sensor_probability=augmentation_config.rgb_to_sensor_probability,
            camera_frame_stride_weights=augmentation_config.camera_frame_stride_weights,
            radar_scan_time_positions=augmentation_config.radar_scan_time_positions is True,
        )
    elif joint_cam_radar:
        # Runs after duration/resolution for the same reason as the joint LiDAR branch: the
        # caption describes the camera clip, which is still the sole ``video`` at that point.
        augmentations["joint_cam_radar_to_training_format"] = JointCamRadarToTrainingFormat(
            control_key=control_key,
            camera_resolution_hw=augmentation_config.resolution_hw,
            radar_fps=(DEFAULT_RADAR_FPS if augmentation_config.radar_fps is None else augmentation_config.radar_fps),
            max_camera_frames=augmentation_config.num_video_frames,
            conditioning_config=conditioning_config,
            rgb_view_completion_probability=rgb_view_completion_probability,
            radar_conditioning_probability=radar_conditioning_probability,
            enable_per_camera_vae_encoding=enable_per_camera_vae_encoding,
            radar_dropout_rate=augmentation_config.radar_dropout_rate,
            radar_scan_time_positions=augmentation_config.radar_scan_time_positions is True,
        )
    elif camera_transfer:
        augmentations["transfer_to_training_format"] = MultiviewTransferToTrainingFormat(
            control_key=control_key,
            resolution_hw=augmentation_config.resolution_hw,
            conditioning_config=conditioning_config,
            rgb_view_completion_probability=rgb_view_completion_probability,
            share_vision_temporal_positions=share_vision_temporal_positions,
            enable_per_camera_vae_encoding=enable_per_camera_vae_encoding,
        )
    elif conditioning_config is not None:
        sequence_plan_args = {
            "conditioning_config": conditioning_config,
            "temporal_compression_factor": 4,
        }
        sequence_plan_cls = MultiviewSequencePlanAugmentor if enable_per_camera_vae_encoding else SequencePlanAugmentor
        augmentations["sequence_plan"] = sequence_plan_cls(
            input_keys=["video"],
            args=sequence_plan_args,
        )
        if enable_per_camera_vae_encoding:
            augmentations["enable_per_camera_vae_encoding"] = EnablePerCameraVAEEncoding()

    if wsm_config is not None:
        augmentations["align_wsm_presence"] = AlignWSMPresence()

    if augmentation_config.load_camera_geometry and not lidar_transfer:
        augmentations["camera_geometry"] = FinalizeCameraGeometry(
            allow_missing_camera_geometry=augmentation_config.allow_missing_camera_geometry,
            require_camera_poses=augmentation_config.require_camera_poses,
            require_camera_calibration=augmentation_config.require_camera_calibration,
            filter_invalid_camera_calibration=augmentation_config.filter_invalid_camera_calibration,
            calibration_token_stride=16 if augmentation_config.load_sensor_rig else 32,
            fallback_invalid_camera_calibration=augmentation_config.fallback_invalid_camera_calibration,
        )
    if augmentation_config.add_camera_pose_info_to_caption:
        augmentations["camera_pose_caption"] = CameraPoseCaption()

    # Text tokenization: legacy captions produce one tensor; separate-view captions
    # produce one ragged tensor and one recorded length per local camera view.
    if augmentation_config.text_task is not None and augmentation_config.text_task not in _SYSTEM_PROMPTS:
        raise ValueError(
            f"text_task={augmentation_config.text_task!r} is not a known system prompt; "
            f"expected one of {sorted(_SYSTEM_PROMPTS)}."
        )
    if tokenizer_config is not None:
        use_transfer_text = (
            lidar_transfer or joint_cam_lidar or joint_cam_radar or joint_cam_lidar_radar or camera_transfer
        )
        text_tokenizer_cls = TextTokenizerTransformForTransfer if use_transfer_text else TextTokenizerTransform
        augmentations["text_tokenization"] = text_tokenizer_cls(
            input_keys=["ai_caption"],
            output_keys=(
                ["text_token_ids", "text_token_lengths"]
                if augmentation_config.separate_view_text_tokenization
                else ["text_token_ids"]
            ),
            args={
                "tokenizer_config": tokenizer_config,
                "cfg_dropout_rate": cfg_dropout_rate,
                "use_system_prompt": use_system_prompt,
                "tokenize_separately": augmentation_config.separate_view_text_tokenization,
                "emit_system_prompt": use_transfer_text,
                **(
                    {"task": augmentation_config.text_task}
                    if augmentation_config.text_task is not None
                    else {"task": "av_joint_camera_lidar_transfer"}
                    if joint_cam_lidar
                    else {"task": "av_multiview_transfer"}
                    if use_transfer_text and len(augmentation_config.camera_keys) > 1
                    else {}
                ),
            },
        )

    augmentations["remove_keys"] = RemoveKeys(input_keys=remove_keys)

    # Dataset keys to request from webdataset — only for selected cameras
    selected_cameras = set(augmentation_config.camera_keys)
    dataset_keys: list[str] = [
        augmentation_config.camera_video_key_mapping[cam]
        for cam in selected_cameras
        if cam in augmentation_config.camera_video_key_mapping
    ]
    if augmentation_config.position_to_camera_mapping is not None:
        # mads-400k: packed metas (single key for all cameras)
        dataset_keys.append("metas")
    else:
        # mads-1.1m / mads-large-v1: per-camera metas
        caption_cameras = selected_cameras.copy()
        if augmentation_config.single_caption_camera_name:
            caption_cameras.add(augmentation_config.single_caption_camera_name)
        if lidar_only:
            caption_cameras.add(augmentation_config.lidar_only_caption_camera)
        dataset_keys.extend(
            augmentation_config.camera_caption_key_mapping[cam]
            for cam in caption_cameras
            if cam in augmentation_config.camera_caption_key_mapping
        )
    if augmentation_config.full_video_caption_config is not None:
        dataset_keys.extend(augmentation_config.full_video_caption_config.keys())
    dataset_keys.extend(augmentation_config.passthrough_keys or [])
    if augmentation_config.camera_control_key_mapping is not None and not lidar_transfer:
        dataset_keys.extend(
            augmentation_config.camera_control_key_mapping[cam]
            for cam in selected_cameras
            if cam in augmentation_config.camera_control_key_mapping
        )
    if augmentation_config.load_lidar and not skip_lidar_tar:
        dataset_keys.append(LIDAR_RANGEMAP_STORAGE_KEY)
    if lidar_transfer or joint_cam_lidar or joint_cam_lidar_radar:
        dataset_keys.append(HDMAP_RANGEMAP_STORAGE_KEY)
    if joint_cam_radar or joint_cam_lidar_radar:
        dataset_keys.append(RADAR_BEV_STORAGE_KEY)

    # Preserve insertion order while dropping duplicates.
    dataset_keys = list(dict.fromkeys(dataset_keys))
    return augmentations, dataset_keys


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def get_multiview_dataset(
    *,
    dataset_name: str,
    is_train: bool,
    dataset_keys: list[str],
    augmentations: dict[str, Augmentor],
    dataset_catalog: dict[str, dict[str, list[str]]] | None = None,
    recipe_datacollection_name: str | None = None,
    storage_type: str = "gcp",
    is_production_database: bool = False,
    recipe_split: str = "train",
    load_sensor_rig: bool = False,
    load_camera_geometry: bool = False,
    load_radar_rig: bool = False,
    fallback_invalid_camera_calibration: bool = False,
) -> Dataset:
    """Create a webdataset :class:`Dataset` for multiview video.

    Args:
        dataset_name: Key into the multiview dataset catalog.
        is_train: Training mode (infinite loader, shuffled).
        dataset_keys: Keys to load from each sample.
        augmentations: Augmentation pipeline.
        dataset_catalog: Override the default local catalog.
        recipe_datacollection_name: Optional recipe datacollection to use
            instead of the local catalog.
        storage_type: Recipe object-store key, such as ``"gcp"``.
        is_production_database: Use the production recipe database.
        recipe_split: Recipe wdinfo split to load.
        load_camera_geometry: Read MADS v1 pose, F-theta, and rig_json. Incomplete
            clips (missing any of those, or only ``.missing`` pads) are dropped.
        load_radar_rig: Read MADS v1 rig_json alone, for the radar mount check.
            Clips with no rig are dropped. Redundant under ``load_camera_geometry``,
            which already binds the rig; setting both keeps the wider read.
        fallback_invalid_camera_calibration: Keep clips missing a geometry sibling, so the
            finalizer can train them without geometry instead of dropping them.
    """
    if load_sensor_rig and not load_camera_geometry:
        raise ValueError("load_sensor_rig requires load_camera_geometry=True")
    if load_camera_geometry or load_radar_rig:
        if dataset_name != "mads_large_v1":
            flag = "load_camera_geometry" if load_camera_geometry else "load_radar_rig"
            raise ValueError(f"{flag} only supports MADS v1 WebDataset sources")
        # The rig-only bind skips the pose shard, which runs to hundreds of MB and which
        # nothing on a radar recipe opens.
        roles = ALL_GEOMETRY_ROLES if load_camera_geometry else RIG_ONLY_ROLES
        augmentations = {
            "load_camera_geometry": LoadMadsCameraGeometry(
                # A clip missing a sibling still trains, without geometry, when invalid
                # calibration falls back rather than dropping the sample.
                require_complete=not (load_camera_geometry and fallback_invalid_camera_calibration),
                roles=roles,
                load_sensor_rig=load_sensor_rig,
            ),
            **augmentations,
        }
    if recipe_datacollection_name is None:
        catalog = dataset_catalog if dataset_catalog is not None else MULTIVIEW_DATASET_CATALOG
        dataset_info = get_multiview_dataset_info(
            dataset_name,
            object_store="gcs",
            dataset_keys=dataset_keys,
            dataset_catalog=catalog,
        )
    else:
        dataset_info = get_multiview_recipe_dataset_info(
            recipe_datacollection_name,
            dataset_keys=dataset_keys,
            storage_type=storage_type,
            is_production_database=is_production_database,
            split=recipe_split,
        )

    if (
        _USE_MEGATRON
        and parallel_state.is_initialized()
        and (
            parallel_state.get_context_parallel_world_size() > 1
            or parallel_state.get_tensor_model_parallel_world_size() > 1
        )
    ):
        distributor_fn = ShardlistMultiAspectRatioParallelSync
    else:
        distributor_fn = ShardlistBasic

    if _MULTIVIEW_WEBDATASET_DEBUG_DUMP_ENABLED:
        augmentations = {
            "debug_dump_raw_webdataset_sample": DumpMultiviewWebDatasetSample(stage="raw"),
            **augmentations,
        }

    video_data_config = DatasetConfig(
        keys=[],  # keys defined per-dataset in wdinfo
        buffer_size=1,
        streaming_download=True,
        dataset_info=dataset_info,
        distributor=distributor_fn(
            shuffle=is_train,
            split_by_node=True,
            split_by_worker=True,
            resume_flag=True,
            verbose=False,
            is_infinite_loader=is_train,
        ),
        decoders=[
            video_naive_bytes(),
            json_decoder,
        ],
        augmentation=augmentations,
        remove_extension_from_keys=True,
    )

    return Dataset(
        config=video_data_config,
        handler=wds.warn_and_continue,
        decoder_handler=wds.warn_and_continue,
        detshuffle=False,
    )


# ===========================================================================
# Dataset factory (returns Dataset — use with get_cached_replay_dataloader)
# ===========================================================================


def get_multiview_transfer_dataset(
    dataset_name: str = "mads_multiview_0823",
    is_train: bool = True,
    resolution_hw: tuple[int, int] = (720, 1280),
    num_video_frames: int = 93,
    fps_downsample_factor: int = 1,
    camera_keys: tuple[CameraKeyType, ...] = ("camera_front_wide_120fov",),
    single_caption_camera_name: CameraKeyType | None = "camera_front_wide_120fov",
    single_caption_probability: float = 1.0,
    add_view_prefix_to_caption: bool = False,
    add_camera_pose_info_to_caption: bool = False,
    use_two_pass_caption_format: bool = False,
    separate_view_text_tokenization: bool = False,
    full_video_caption_config: dict[str, dict[str, float]] | None = None,
    num_cameras_to_keep: CameraCountSelection = None,
    camera_sampler: CameraSampler | None = None,
    tokenizer_config: object | None = None,
    cfg_dropout_rate: float = 0.1,
    use_system_prompt: bool = True,
    conditioning_config: dict[int, float] | None = None,
    rgb_view_completion_probability: float = 0.0,
    lidar_conditioning_probability: float = 0.0,
    append_duration_fps_timestamps: bool = False,
    append_resolution_info: bool = False,
    share_vision_temporal_positions: bool = True,
    camera_caption_key_mapping: dict[CameraKeyType, str] | None = None,
    caption_probability: dict[str, float] | None = None,
    randomize_caption_window_start: bool = False,
    camera_control_key_mapping: dict[CameraKeyType, str] | None = None,
    camera_attribute_mapping: CameraAttributeMapping | None = None,
    recipe_datacollection_name: str | None = None,
    storage_type: str = "gcp",
    is_production_database: bool = False,
    recipe_split: str = "train",
    dataset_catalog: dict[str, dict[str, list[str]]] | None = None,
    enable_per_camera_vae_encoding: bool = False,
    load_lidar: bool = False,
    skip_missing_lidar: bool = True,
    lidar_transfer: bool = False,
    joint_cam_lidar_transfer: bool = False,
    joint_cam_lidar_fixed_camera_frames: int | None = None,
    joint_aligned_num_video_frames: int | None = None,
    lidar_fps: float = 10.0,
    lidar_tokenizer_training: bool = False,
    lidar_range_projection: LidarRangeProjectionConfig | None = None,
    lidar_tokenizer_v1: bool = False,
    lidar_dropout_rate: float = 0.0,
    load_sensor_rig: bool = False,
    lidar_prefix_dropout_rate: float = 0.0,
    rgb_view_completion_allows_all_views: bool = False,
    rgb_to_sensor_probability: float = 0.0,
    camera_frame_stride_weights: dict[int, float] | None = None,
    control_dropout_rate: float = 0.0,
    load_camera_geometry: bool = False,
    require_camera_poses: bool = False,
    require_camera_calibration: bool = False,
    filter_invalid_camera_calibration: bool = False,
    fallback_invalid_camera_calibration: bool = False,
    radar_tokenizer_training: bool = False,
    radar_prepend_first_frame: bool = True,
    skip_missing_radar: bool = True,
    radar_modalities: tuple[RadarModality, ...] = ("radar", "map"),
    radar_modality_weights: tuple[float, ...] | None = None,
    radar_exclude_drives: frozenset[str] | None = None,
    first_caption_paragraph_only: bool = False,
    joint_cam_radar_transfer: bool = False,
    radar_fps: float | None = None,
    radar_dropout_rate: float = 0.0,
    radar_scan_time_positions: bool = False,
    radar_conditioning_probability: float = 0.0,
    joint_cam_lidar_radar_transfer: bool = False,
    correct_radar_mount: bool = True,
    lidar_native_caption_window: bool = True,
    per_view_caption_dropout_rate: float = 0.0,
    require_full_num_frames: bool = False,
    wsm_loss_config: WSMMaskConfig | None = None,
    augmentations_only: bool = False,
) -> Any:
    """Build a multiview transfer :class:`Dataset`.

    This function follows the same pattern as ``get_video_transfer_dataset`` in
    ``interleaved_dataset_provider`` — it takes flat keyword arguments and
    returns a Dataset object (not a DataLoader).  Experiment configs wrap it
    with ``L(get_cached_replay_dataloader)(dataset=L(get_multiview_transfer_dataset)(...), ...)``.

    Supports two datasets:
      - ``"mads_multiview_0823"`` (mads-400k): Indexed keys (``video_0``,
        ``world_scenario_0``, packed ``metas``), 10 fps native.
      - ``"mads_large_1p1m"`` (mads-1.1m): Camera-named keys
        (``video_camera_front_wide_120fov``, per-camera ``metas_camera_*``),
        30 fps native — use ``fps_downsample_factor=3`` for 10 fps.

    Args:
        dataset_name: Key into :data:`MULTIVIEW_DATASET_CATALOG`.
        first_caption_paragraph_only: Keep the opening Tier-1 caption paragraph for a short clip.
        joint_cam_lidar_fixed_camera_frames: Require this exact synchronized RGB window after alignment.
        lidar_native_caption_window: Use complete caption bounds for LiDAR-only transfer windows by default.
            Set False for a fixed scan count. Ignored for samples with camera views.
        is_train: Training mode (infinite loader, shuffled).
        dataset_catalog: Catalog to resolve ``dataset_name`` against instead of
            :data:`MULTIVIEW_DATASET_CATALOG`, e.g. to restrict a job to a few
            partitions. Requires ``recipe_datacollection_name=None``.
        resolution_hw: Target resolution ``(H, W)``.
        num_video_frames: Number of frames to extract per camera.
        require_full_num_frames: Reject incomplete RGB windows instead of shortening them.
        joint_aligned_num_video_frames: Optional exact camera length after joint sensor
            alignment. Incomplete or irregular sensor windows are rejected before tokenization.
        fps_downsample_factor: Temporal stride (1 = no downsampling).
        camera_keys: Cameras to include (single-view or multi-view). Use an
            empty tuple with ``lidar_transfer=True`` for lidar-only training.
        single_caption_camera_name: Use caption from only this camera.
        single_caption_probability: Probability of using only
            ``single_caption_camera_name`` when that camera is selected;
            otherwise use every view's caption.
        add_view_prefix_to_caption: Prepend the legacy camera description, or a
            natural-language sampled-rig description for separate-view captions.
        use_two_pass_caption_format: Append a marked second copy of the ordered
            view captions so every repeated caption causally follows all views.
        separate_view_text_tokenization: Preserve and tokenize one caption per
            selected camera, emitting ragged text tensors, lengths, and local
            text view IDs. Incompatible with global/primary-only caption layouts.
        per_view_caption_dropout_rate: Independently blank each selected view's
            description before adding the rig/camera header. Requires separate-view
            tokenization and camera prefixes. Separate from sample-level CFG dropout.
        full_video_caption_config: Optional full-video structured caption
            source config. When set, the sampled structured-caption chunk also
            drives frame selection so caption/video/control stay aligned.
        num_cameras_to_keep: If set to an int, randomly keep exactly that many
            cameras from ``camera_keys`` per sample after loading/decoding. If
            set to a sequence, uniformly choose a count from the sequence. If
            set to a mapping, choose a count using the mapping values as
            unnormalized weights.
        camera_sampler: Optional custom camera-subset policy. Mutually exclusive
            with ``num_cameras_to_keep``.
        conditioning_config: Weighted distribution mapping latent-frame counts to
            unnormalized probabilities (e.g. ``{0: 0.7, 1: 0.2, 2: 0.1}``).
            Passed to :class:`MultiviewTransferToTrainingFormat`.
        append_duration_fps_timestamps: Append duration/FPS metadata to captions.
        append_resolution_info: Append resolution metadata to captions.
        share_vision_temporal_positions: Whether control and target videos share
            temporal mRoPE positions in the generated :class:`SequencePlan`.
        enable_per_camera_vae_encoding: Encode each camera clip with a separate
            VAE call instead of encoding the camera-major concatenated clip.
        camera_caption_key_mapping: Optional per-camera caption key override.
        caption_probability: Optional caption-field sampling weights.
        randomize_caption_window_start: Sample an aligned subclip uniformly
            inside the selected caption range (structured ``start_frame``/
            ``end_frame`` or a legacy ``t2w_windows`` span).
        camera_control_key_mapping: Optional per-camera control-video key
            override (e.g. ``MADS_V1_CONTROL_KEY_MAPPING`` for WSM 4.0
            ``world_scenario_v4p0_<camera>`` keys).
        camera_attribute_mapping: Optional per-camera metadata override for
            natural-language sampled-rig caption prefixes.
        load_lidar: Load aligned MADS range-view sweeps. Initial support is
            restricted to ``mads_large_v1`` and batch size one.
        skip_missing_lidar: Skip samples whose LiDAR modality is absent or an
            empty ``.missing`` placeholder. If false, raise instead.
        lidar_transfer: Pack ``hdmap_rangemap`` (control) + ``lidar_rangemap``
            (target) for lidar-tokenizer training; implies ``load_lidar``. When
            ``camera_keys`` is empty, captions and frame windows come from
            front-wide metas and no camera video is decoded.
        joint_cam_lidar_transfer: Pack camera control/target and rangemap
            control/target as four items of one sample for joint camera + LiDAR
            generation; implies ``load_lidar``. Needs a camera and a camera
            control mapping, so it excludes ``lidar_transfer``.
        lidar_fps: Sweep rate of the LiDAR recording, used to place sweeps in
            seconds on the shared mRoPE time axis.
        lidar_tokenizer_training: Return 3-channel raw-resolution tokenizer
            clips without camera, caption, or transfer formatting. Uses
            ``num_video_frames`` source sweeps and prepends the first sweep.
        lidar_dropout_rate: Fraction of ``joint_cam_lidar_transfer`` samples that
            keep only their camera stream, which trains the joint recipe on
            camera-only samples as well.
        lidar_prefix_dropout_rate: Probability of removing a joint sample's clean
            LiDAR target prefix, preserving its RGB prefix and HD-map control.
            No-op for T2V samples without a prefix and whole-clip LiDAR conditioning.
        rgb_view_completion_allows_all_views: Let joint view completion condition
            every camera, so a sample can generate only LiDAR or radar
            (RGB-to-LiDAR, RGB-to-radar).
            The default conditions at most all cameras but one. Needs
            ``rgb_view_completion_probability > 0``, and a loss that leaves fully
            clean items out of the camera mean (``global_sample_mean``, or within
            each rank ``exclude_fully_conditioned_items=True``).
        rgb_to_sensor_probability: Of the joint samples that generate their LiDAR
            or radar, the fraction that condition every camera and generate only
            those sensors. Not combined with ``rgb_view_completion_allows_all_views``.
        camera_frame_stride_weights: Per-sample camera frame stride over the
            decoded source frames of a joint sample, e.g. ``{1: 0.7, 3: 0.3}``;
            requires ``fps_downsample_factor=1``.
        control_dropout_rate: Fraction of joint samples that omit both WSM and
            HD-map controls, preserving targets and the T2V/I2V conditioning mix.
        radar_tokenizer_training: Return raw polar radar/map clips without
            camera, caption, or transfer formatting.
        radar_prepend_first_frame: Keep the historical duplicate first scan
            for radar tokenizer clips; False emits only the source scans.
        skip_missing_radar: Skip samples whose processed radar modality is
            absent or an empty ``.missing`` placeholder. If false, raise instead.
        radar_modalities: Modalities sampled by radar-tokenizer training.
        radar_modality_weights: Sampling mix over ``radar_modalities``. Defaults
            to a uniform draw.
        radar_exclude_drives: Radar-tokenizer clips whose drive UUID (clip-key prefix)
            is in this set are dropped before decoding; None adds no filter.
        joint_cam_radar_transfer: Pack camera control/target and radar BEV
            control/target as four items of one sample for joint camera + radar
            generation. Needs a camera and a camera control mapping, so it
            excludes the LiDAR transfer modes. One radar tar carries both the
            HD-map control and the radar target, so no sibling modality is read.
        radar_fps: Cycle rate of the radar recording, used to place scans in
            seconds on the shared mRoPE time axis. Defaults to the ARS 620's.
        radar_dropout_rate: Fraction of ``joint_cam_radar_transfer`` samples that
            keep only their camera stream, which trains the joint recipe on
            camera-only samples as well.
        joint_cam_lidar_radar_transfer: Pack camera, LiDAR, and radar control/target
            as six items of one sample. Implies ``load_lidar``. Exclusive with the
            pairwise joint flags.
        radar_conditioning_probability: Probability that a joint sample treats
            its radar clip as a conditioning signal rather than a generated one.
        correct_radar_mount: Roll the radar and HD-map rasters upright on clips whose
            radar is mounted upside down. Binds the rig sibling shard and drops clips
            whose mount cannot be determined. Ignored outside the joint radar recipes.
        radar_scan_time_positions: Place each scan at its real time and keep the whole camera
            window, rather than syncing both streams to their first shared camera frame.
            Supported by ``joint_cam_radar_transfer`` (see :class:`JointCamRadarToTrainingFormat`)
            and by surround radar (see :class:`JointCamLidarToTrainingFormat`).
    """
    if (
        load_lidar
        or lidar_transfer
        or joint_cam_lidar_transfer
        or lidar_tokenizer_training
        or radar_tokenizer_training
        or joint_cam_radar_transfer
        or joint_cam_lidar_radar_transfer
    ) and dataset_name != "mads_large_v1":
        raise ValueError(f"LiDAR/radar loading only supports dataset_name='mads_large_v1', got {dataset_name!r}")
    if dataset_catalog is not None and recipe_datacollection_name is not None:
        raise ValueError(
            "Pass either dataset_catalog or recipe_datacollection_name, not both "
            f"(got recipe_datacollection_name={recipe_datacollection_name!r})"
        )

    # Select key mappings based on dataset version.
    # mads-400k uses indexed keys (video_0, world_scenario_0, metas) with
    # a packed metas JSON that needs UnpackMetas.
    # mads-1.1m and mads-large-dm/v1 use camera-named keys
    # (video_camera_front_wide_120fov, etc.) with per-camera metas that don't
    # need unpacking. mads-large-dm/v1 additionally has 11 cameras.
    if dataset_name == "mads_large_v1":
        video_mapping = dict(MADS_V1_VIDEO_KEY_MAPPING)
        caption_mapping = dict(MADS_V1_CAPTION_KEY_MAPPING)
        control_mapping = dict(MADS_V1_CONTROL_KEY_MAPPING)
        position_mapping = None
        camera_view_mapping = dict(MADS_CAMERA_VIEW_MAPPING)
        if caption_probability is None:
            caption_probability = dict(MADS_V1_CAPTION_PROBABILITY)
    elif dataset_name == "mads_large_1p1m":
        video_mapping = dict(TRANSFER_LARGE_VIDEO_KEY_MAPPING)
        caption_mapping = dict(TRANSFER_LARGE_CAPTION_KEY_MAPPING)
        control_mapping = dict(TRANSFER_LARGE_CONTROL_KEY_MAPPING)
        position_mapping = None  # per-camera metas, no UnpackMetas needed
        camera_view_mapping = dict(DEFAULT_CAMERA_VIEW_MAPPING)
        if caption_probability is None:
            caption_probability = {
                "qwen2p5_7b_caption": 0.7,
                "qwen2p5_7b_caption_medium": 0.2,
                "qwen2p5_7b_caption_short": 0.1,
            }
    else:
        # mads-400k (mads_multiview_0823) or any legacy dataset
        video_mapping = dict(TRANSFER_VIDEO_KEY_MAPPING)
        caption_mapping = dict(TRANSFER_CAPTION_KEY_MAPPING)
        control_mapping = dict(TRANSFER_CONTROL_KEY_MAPPING)
        position_mapping = dict(INDEX_TO_CAMERA_MAPPING)
        camera_view_mapping = dict(DEFAULT_CAMERA_VIEW_MAPPING)
        if caption_probability is None:
            caption_probability = {
                "qwen2p5_7b_caption": 0.7,
                "qwen2p5_7b_caption_medium": 0.2,
                "qwen2p5_7b_caption_short": 0.1,
            }

    if camera_caption_key_mapping is not None:
        caption_mapping = dict(camera_caption_key_mapping)
    if camera_control_key_mapping is not None:
        control_mapping = dict(camera_control_key_mapping)
    if lidar_transfer:
        # Rangemap control replaces RGB world_scenario control videos.
        control_mapping = None
        if not camera_keys:
            single_caption_camera_name = None
            camera_sampler = None
            num_cameras_to_keep = None
    if lidar_tokenizer_training:
        control_mapping = None
        camera_keys = ()
        single_caption_camera_name = None
        camera_sampler = None
        num_cameras_to_keep = None
    if radar_tokenizer_training:
        control_mapping = None
        camera_keys = ()
        single_caption_camera_name = None
        camera_sampler = None
        num_cameras_to_keep = None

    augmentation_config = MultiviewAugmentationConfig(
        resolution_hw=resolution_hw,
        fps_downsample_factor=fps_downsample_factor,
        num_video_frames=num_video_frames,
        first_caption_paragraph_only=first_caption_paragraph_only,
        require_full_num_frames=require_full_num_frames,
        wsm_loss_config=wsm_loss_config,
        lidar_native_caption_window=lidar_native_caption_window,
        camera_keys=camera_keys,
        camera_view_mapping=camera_view_mapping,
        camera_video_key_mapping=video_mapping,
        camera_caption_key_mapping=caption_mapping,
        camera_control_key_mapping=control_mapping,
        caption_probability=caption_probability,
        position_to_camera_mapping=position_mapping,
        single_caption_camera_name=single_caption_camera_name,
        single_caption_probability=single_caption_probability,
        add_view_prefix_to_caption=add_view_prefix_to_caption,
        add_camera_pose_info_to_caption=add_camera_pose_info_to_caption,
        use_two_pass_caption_format=use_two_pass_caption_format,
        separate_view_text_tokenization=separate_view_text_tokenization,
        per_view_caption_dropout_rate=per_view_caption_dropout_rate,
        camera_attribute_mapping=(
            camera_attribute_mapping
            if camera_attribute_mapping is not None
            else {camera: dict(attributes) for camera, attributes in MADS_CAMERA_ATTRIBUTES.items()}
        ),
        full_video_caption_config=full_video_caption_config,
        randomize_caption_window_start=randomize_caption_window_start,
        camera_sampler=camera_sampler,
        num_cameras_to_keep=num_cameras_to_keep,
        load_sensor_rig=load_sensor_rig,
        load_camera_geometry=load_camera_geometry,
        require_camera_poses=require_camera_poses,
        require_camera_calibration=require_camera_calibration,
        filter_invalid_camera_calibration=filter_invalid_camera_calibration,
        fallback_invalid_camera_calibration=fallback_invalid_camera_calibration,
        load_lidar=load_lidar,
        skip_missing_lidar=skip_missing_lidar,
        lidar_transfer=lidar_transfer,
        joint_cam_lidar_transfer=joint_cam_lidar_transfer,
        joint_cam_lidar_fixed_camera_frames=joint_cam_lidar_fixed_camera_frames,
        joint_aligned_num_video_frames=joint_aligned_num_video_frames,
        lidar_fps=lidar_fps,
        lidar_tokenizer_training=lidar_tokenizer_training,
        lidar_range_projection=lidar_range_projection,
        lidar_tokenizer_v1=lidar_tokenizer_v1,
        lidar_dropout_rate=lidar_dropout_rate,
        lidar_prefix_dropout_rate=lidar_prefix_dropout_rate,
        rgb_view_completion_allows_all_views=rgb_view_completion_allows_all_views,
        rgb_to_sensor_probability=rgb_to_sensor_probability,
        camera_frame_stride_weights=camera_frame_stride_weights,
        control_dropout_rate=control_dropout_rate,
        radar_tokenizer_training=radar_tokenizer_training,
        radar_prepend_first_frame=radar_prepend_first_frame,
        skip_missing_radar=skip_missing_radar,
        radar_modalities=radar_modalities,
        radar_modality_weights=radar_modality_weights,
        radar_exclude_drives=radar_exclude_drives,
        joint_cam_radar_transfer=joint_cam_radar_transfer,
        radar_fps=radar_fps,
        radar_dropout_rate=radar_dropout_rate,
        radar_scan_time_positions=radar_scan_time_positions,
        joint_cam_lidar_radar_transfer=joint_cam_lidar_radar_transfer,
        correct_radar_mount=correct_radar_mount,
    )
    augmentations, dataset_keys = make_augmentations(
        augmentation_config,
        is_train=is_train,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        use_system_prompt=use_system_prompt,
        conditioning_config=conditioning_config,
        rgb_view_completion_probability=rgb_view_completion_probability,
        lidar_conditioning_probability=lidar_conditioning_probability,
        radar_conditioning_probability=radar_conditioning_probability,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        share_vision_temporal_positions=share_vision_temporal_positions,
        enable_per_camera_vae_encoding=enable_per_camera_vae_encoding,
    )
    if augmentations_only:
        # Offline bundles reuse this pipeline without opening the source catalog.
        if load_camera_geometry or radar_mount_correction_enabled(augmentation_config):
            raise ValueError("Offline augmentation construction does not support camera geometry or radar rigs.")
        return augmentations, dataset_keys
    return get_multiview_dataset(
        load_sensor_rig=load_sensor_rig,
        load_camera_geometry=load_camera_geometry,
        load_radar_rig=radar_mount_correction_enabled(augmentation_config),
        fallback_invalid_camera_calibration=fallback_invalid_camera_calibration,
        is_train=is_train,
        dataset_name=dataset_name,
        dataset_keys=dataset_keys,
        augmentations=augmentations,
        dataset_catalog=dataset_catalog,
        recipe_datacollection_name=recipe_datacollection_name,
        storage_type=storage_type,
        is_production_database=is_production_database,
        recipe_split=recipe_split,
    )


def get_multiview_predict_dataset(
    dataset_name: str = "alpamayo_dec2024",
    is_train: bool = True,
    resolution_hw: tuple[int, int] = (720, 1280),
    num_video_frames: int = 93,
    fps_downsample_factor: int = 1,
    camera_keys: tuple[CameraKeyType, ...] = ("camera_front_wide_120fov",),
    single_caption_camera_name: CameraKeyType | None = "camera_front_wide_120fov",
    add_view_prefix_to_caption: bool = False,
    add_camera_pose_info_to_caption: bool = False,
    separate_view_text_tokenization: bool = False,
    tokenizer_config: object | None = None,
    cfg_dropout_rate: float = 0.1,
    use_system_prompt: bool = True,
    conditioning_config: dict[int, float] | None = None,
    num_cameras_to_keep: CameraCountSelection = None,
    camera_sampler: CameraSampler | None = None,
    camera_attribute_mapping: CameraAttributeMapping | None = None,
    camera_caption_key_mapping: dict[CameraKeyType, str] | None = None,
    append_duration_fps_timestamps: bool = False,
    append_resolution_info: bool = False,
    dataset_catalog: dict[str, dict[str, list[str]]] | None = None,
    recipe_datacollection_name: str | None = None,
    storage_type: str = "gcp",
    is_production_database: bool = False,
    recipe_split: str = "train",
    enable_per_camera_vae_encoding: bool = False,
    load_lidar: bool = False,
    skip_missing_lidar: bool = True,
    load_camera_geometry: bool = False,
    caption_field_probabilities: dict[str, float] | None = None,
) -> Dataset:
    """Build a camera-named multiview predict :class:`Dataset`.

    This is the VFM-native path for Alpamayo/MADS video-only data. It leaves
    ``camera_control_key_mapping`` unset, so samples keep the normal video
    training shape. When ``conditioning_config`` is provided,
    ``make_augmentations`` adds a ``SequencePlanAugmentor`` for T2V/I2V mixing.

    ``load_lidar=True`` needs a ``dataset_catalog`` restricted to shards that
    carry the LiDAR tars. Without one, the shard list only guarantees camera
    tars and ``skip_missing_lidar`` silently drops most samples, which shows up
    as a dataloader pre-warm that takes minutes per sample.
    ``camera_sampler`` provides a custom camera-subset policy and is mutually
    exclusive with ``num_cameras_to_keep``.
    ``caption_field_probabilities`` overrides caption-field selection within
    each camera's JSON; ``None`` preserves the dataset-specific defaults.

    """
    if load_lidar and dataset_name != "mads_large_v1":
        raise ValueError(f"load_lidar=True only supports dataset_name='mads_large_v1', got {dataset_name!r}")

    if dataset_name == "alpamayo_dec2024":
        video_mapping = dict(PREDICT_VIDEO_KEY_MAPPING)
        caption_mapping = dict(ALPAMAYO_STRUCTURED_CAPTION_KEY_MAPPING)
        camera_view_mapping = dict(DEFAULT_CAMERA_VIEW_MAPPING)
        caption_probability = dict(ALPAMAYO_STRUCTURED_CAPTION_PROBABILITY)
    elif dataset_name == "mads_large_v1":
        video_mapping = dict(MADS_V1_VIDEO_KEY_MAPPING)
        caption_mapping = dict(MADS_V1_CAPTION_KEY_MAPPING)
        camera_view_mapping = dict(MADS_CAMERA_VIEW_MAPPING)
        caption_probability = dict(MADS_V1_CAPTION_PROBABILITY)
    else:
        video_mapping = dict(PREDICT_VIDEO_KEY_MAPPING)
        caption_mapping = dict(PREDICT_CAPTION_KEY_MAPPING)
        camera_view_mapping = dict(DEFAULT_CAMERA_VIEW_MAPPING)
        caption_probability = {
            "qwen2p5_7b_caption": 0.7,
            "qwen2p5_7b_caption_medium": 0.2,
            "qwen2p5_7b_caption_short": 0.1,
        }

    if camera_caption_key_mapping is not None:
        caption_mapping = dict(camera_caption_key_mapping)
    if caption_field_probabilities is not None:
        caption_probability = dict(caption_field_probabilities)

    augmentation_config = MultiviewAugmentationConfig(
        resolution_hw=resolution_hw,
        fps_downsample_factor=fps_downsample_factor,
        num_video_frames=num_video_frames,
        camera_keys=camera_keys,
        camera_view_mapping=camera_view_mapping,
        camera_video_key_mapping=video_mapping,
        camera_caption_key_mapping=caption_mapping,
        camera_control_key_mapping=None,
        position_to_camera_mapping=None,
        single_caption_camera_name=single_caption_camera_name,
        camera_sampler=camera_sampler,
        num_cameras_to_keep=num_cameras_to_keep,
        add_view_prefix_to_caption=add_view_prefix_to_caption,
        add_camera_pose_info_to_caption=add_camera_pose_info_to_caption,
        separate_view_text_tokenization=separate_view_text_tokenization,
        camera_attribute_mapping=(
            camera_attribute_mapping
            if camera_attribute_mapping is not None
            else {camera: dict(attributes) for camera, attributes in MADS_CAMERA_ATTRIBUTES.items()}
        ),
        caption_probability=caption_probability,
        load_camera_geometry=load_camera_geometry,
        load_lidar=load_lidar,
        skip_missing_lidar=skip_missing_lidar,
    )
    augmentations, dataset_keys = make_augmentations(
        augmentation_config,
        is_train=is_train,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        use_system_prompt=use_system_prompt,
        conditioning_config=conditioning_config,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        enable_per_camera_vae_encoding=enable_per_camera_vae_encoding,
    )
    return get_multiview_dataset(
        load_camera_geometry=load_camera_geometry,
        is_train=is_train,
        dataset_name=dataset_name,
        dataset_keys=dataset_keys,
        augmentations=augmentations,
        dataset_catalog=dataset_catalog,
        recipe_datacollection_name=recipe_datacollection_name,
        storage_type=storage_type,
        is_production_database=is_production_database,
        recipe_split=recipe_split,
    )


# ===========================================================================
# Convenience dataloader factory (dataset + dataloader in one call)
# ===========================================================================


def get_multiview_video_loader(
    *,
    dataset_name: str,
    is_train: bool,
    augmentation_config: MultiviewAugmentationConfig | None = None,
    batch_size: int = 1,
    num_workers: int = 4,
    prefetch_factor: int | None = 1,
    recipe_datacollection_name: str | None = None,
    storage_type: str = "gcp",
    is_production_database: bool = False,
    recipe_split: str = "train",
) -> CachedReplayDataLoader:
    """Build a cached-replay dataloader for multiview video.

    This is the main entry point that experiment configs should reference
    via ``L(get_multiview_video_loader)(...)``.

    Args:
        dataset_name: Key into :data:`MULTIVIEW_DATASET_CATALOG`
            (e.g. ``"mads_multiview_0823"``).
        is_train: Training mode flag.
        augmentation_config: Multiview augmentation settings.
        batch_size: Per-worker batch size.
        num_workers: DataLoader workers.
        prefetch_factor: Prefetch factor (``None`` when ``num_workers=0``).
    """
    if augmentation_config is None:
        augmentation_config = MultiviewAugmentationConfig()

    augmentations, dataset_keys = make_augmentations(augmentation_config, is_train=is_train)

    return get_cached_replay_dataloader(
        dataset=get_multiview_dataset(
            load_sensor_rig=augmentation_config.load_sensor_rig,
            load_camera_geometry=augmentation_config.load_camera_geometry,
            fallback_invalid_camera_calibration=augmentation_config.fallback_invalid_camera_calibration,
            is_train=is_train,
            dataset_name=dataset_name,
            dataset_keys=dataset_keys,
            augmentations=augmentations,
            recipe_datacollection_name=recipe_datacollection_name,
            storage_type=storage_type,
            is_production_database=is_production_database,
            recipe_split=recipe_split,
        ),
        num_workers=num_workers,
        batch_size=batch_size,
        sampler=None,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        pin_memory=False,
        collate_fn=multiview_collate_fn,
        cache_replay_name="multiview_video_dataloader",
    )
