# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Surround radar: the four Hella Gen6 corner radars as extra radar streams of a joint camera + LiDAR + radar sample.

Port of the research branch ``smurray/dit-radar-v3-surround`` (``datasets/multiview/surround_radar.py``, 2f97ae7 +
791a2cd) onto the framework's joint camera + LiDAR formatter.

The joint recipe reads one processed radar clip, the front ARS 620's (radar target + SD-map control). The row's raw
radar tar holds every radar of the rig, and every input of the SD-map raster is an asset of the row, so the corners are
rasterized on the fly with the tokenizer's multi-radar code (``data/tokenizer/radar/multi_radar`` / ``sensor_map``;
front map parity 100%):

* ``multi_radar.load_sensor_window``: the sensor's scans, the Gen6 signature check, an upside-down mount undone;
* ``sensor_map.scan_frames``: each scan's fractional camera frame on the processing pipeline's sensor-time clock;
  ``camera_frame_id = round(video_frame)``, as the processed tars;
* ``multi_radar.rasterize_window`` / ``sensor_map.rasterize_sensor_map``: radar and SD map on the v8 grid in the
  corner's own polar frame (+azimuth to the sensor's left), rounded through the processed tars' float16 storage;
* the true per-scan Doppler ambiguity ``A`` and the model's ``A'`` (``multi_radar.model_ambiguity``: family-normalised
  into the ARS 620 band, the Gen6 rescale the v8 tokenizer reads; zero-shot corner Strict F1 0.923).

Like the front's :class:`RadarDecodePlan`, nothing is decoded until the formatter knows what it keeps:
:class:`ExtractSurroundRadarWindows` only binds the row's raw tar, SD-map streams and rig into a
:class:`SurroundRadarSource`; ``JointCamLidarToTrainingFormat`` calls :meth:`SurroundRadarSource.build` with the
camera frames it kept, only for a sample that keeps radar, and appends ``[map, radar]`` per corner after the front's
pair. A corner that cannot be built drops the sample (logged), so every radar sample carries every configured sensor.
Nothing here draws a random number.

Each corner scan carries its measured time (seconds from the first kept camera frame, on the camera clock); the
packer places it there on the mRoPE axis. With ``radar_scan_time_positions`` (on by default for surround radar) the
front's scans carry their measured times too, computed by :func:`scan_seconds_from_camera_frames` from the same
reference (the first kept camera frame), so every radar of the sample sits at its own measured time
(:func:`surround_radar_items` checks that each front scan's ``camera_frame_id`` matches its ``video_frame``). A recipe
that sets it to False keeps the front on its grid (``index / radar_fps`` from the window opening), as runs before it
did.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from cosmos_framework.runtime.logging import log

# Sample keys. The raw radar tar and the map streams are materialised by the Lance source; the rig is the one the
# front's mount check binds (``SOURCE_RIG_JSON_KEY``).
SURROUND_RAW_RADAR_KEY = "radar_raw_surround"
SURROUND_MAP_PAYLOADS_KEY = "radar_surround_map_payloads"
SURROUND_RADAR_SOURCE_KEY = "radar_surround_source"
# Lance stream id of the row's raw radar recording (every radar of the rig, per-sensor parquets).
RAW_RADAR_STREAM_ID = "radar"

# Per-radar-item rows the surround recipe adds next to "radar" (one row per item, in item order).
# The model reads RADAR_ITEM_SCAN_SECONDS_KEY (None = grid placement: the front when the recipe sets
# radar_scan_time_positions=False); the other two are kept for the per-sensor KPI dump.
RADAR_ITEM_SCAN_SECONDS_KEY = "radar_scan_seconds"  # [T] float32 seconds from the first kept camera frame, or None
RADAR_ITEM_TRUE_AMBIGUITY_KEY = "radar_true_doppler_ambiguity"  # [T] the sensor's true A (m/s); the model reads A'
RADAR_ITEM_CAMERA_FRAME_IDS_KEY = "radar_item_camera_frame_ids"  # [T] camera frame id of each scan (float32)
RADAR_ITEM_SENSOR_ROW_KEYS = (
    RADAR_ITEM_SCAN_SECONDS_KEY,
    RADAR_ITEM_TRUE_AMBIGUITY_KEY,
    RADAR_ITEM_CAMERA_FRAME_IDS_KEY,
)
# [T] float32 speed (m/s) of each radar's own mount at each scan: the front's manifest ego speed (its sensor speed); a
# corner's own sensor speed, |v| of RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND (not the front's: the lever arm differs). For
# the KPI dump; None for the front when it carries none.
RADAR_ITEM_EGO_SPEED_KEY_SURROUND = "radar_item_ego_speed"
# [T,3] float32 sensor-frame velocity (m/s) of a corner's own mount at each scan (v_rig + w x r, rotated into the
# corner's frame, ``sensor_map.sensor_velocities``); None for the front. The KPI dump carries it so the corner scorer
# models static-world Doppler -(v_x cos az + v_y sin az) in the corner's own frame: a scalar speed read as motion along
# boresight is wrong for a corner mounted off-boresight (the H8.1 corners are yawed well away from 0/180 deg).
RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND = "radar_item_ego_velocity"

# The corners of the H8.1 rigs, in sensor-slot order (slot 0 is always the front ARS 620 of the processed column).
DEFAULT_SURROUND_SENSORS: tuple[str, ...] = (
    "radar_corner_front_left",
    "radar_corner_front_right",
    "radar_corner_rear_left",
    "radar_corner_rear_right",
)
FRONT_SENSOR_NAME = "radar_front_center"
RADAR_ITEMS_PER_SENSOR = 2  # [map control, radar target]
# The camera clock the sensor-time alignment places scans on (MADS source frames).
SOURCE_CAMERA_FPS = 30.0
# How far a scan's measured time may sit from the camera frame it is filed under (``camera_frame_id``, the rounded
# position), in camera frames: half a frame from rounding plus float32 slack.
_FRAME_ID_ROUNDING_TOLERANCE = 0.5 + 1e-3


def scan_seconds_from_camera_frames(video_frames: torch.Tensor, first_camera_frame_id: float) -> torch.Tensor:
    """Scan times ``[T]`` float32: seconds from the first kept camera frame on the 30 fps source clock.

    ``video_frames`` is each scan's fractional position on the source camera clock (the sensor-time alignment's
    ``video_frame``; ``camera_frame_id`` is its rounding) and ``first_camera_frame_id`` the source frame id of the
    sample's first kept camera frame. The one formula for every radar of a surround sample (corners and, under
    ``radar_scan_time_positions``, the front), so they cannot disagree on the reference or the clock.
    """
    frames = video_frames.to(dtype=torch.float64).reshape(-1)  # [T]
    return ((frames - float(first_camera_frame_id)) / SOURCE_CAMERA_FPS).to(dtype=torch.float32)  # [T]


class ScanTimeReferenceMismatch(ValueError):
    """The radars of a surround sample do not share one scan-time reference; the sample should be dropped.

    A distinct subclass of :class:`ValueError`, not the base class, so a caller can catch exactly this (data-driven,
    expected on real clips) without also swallowing an unrelated ``ValueError`` that signals a programming invariant
    violation (for example a wrong item count), which should keep crashing instead of silently dropping the sample.
    """


def check_scan_seconds_reference(
    name: str, scan_seconds: torch.Tensor, frame_ids: torch.Tensor, first_camera_frame_id: float
) -> None:
    """Raise :class:`ScanTimeReferenceMismatch` unless ``scan_seconds`` ``[T]`` are measured from
    ``first_camera_frame_id`` on the source clock.

    Each scan's time, mapped back onto the camera clock, must round onto the camera frame it is filed under
    (``frame_ids`` ``[T]``, both 1-D and finite). A reference off by a whole camera frame or more fails (the
    rounding tolerance is half a frame); a row that passes is within rounding of the shared reference. The check
    is a tolerance on each scan's offset, not a from-first-principles proof: a reference error could in principle
    still land inside the tolerance for a scan whose true fractional position sits right at the rounding boundary,
    but that does not happen on this module's real inputs (see :data:`_FRAME_ID_ROUNDING_TOLERANCE`).
    """
    if scan_seconds.ndim != 1 or frame_ids.ndim != 1:
        raise ScanTimeReferenceMismatch(
            f"{name}: scan times and frame ids must be 1-D, got {tuple(scan_seconds.shape)} and "
            f"{tuple(frame_ids.shape)}"
        )
    seconds = scan_seconds.to(dtype=torch.float64)  # [T]
    ids = frame_ids.to(dtype=torch.float64)  # [T]
    if seconds.shape != ids.shape:
        raise ScanTimeReferenceMismatch(f"{name}: {seconds.numel()} scan times for {ids.numel()} scans")
    if not bool(torch.isfinite(seconds).all()) or not bool(torch.isfinite(ids).all()):
        raise ScanTimeReferenceMismatch(f"{name}: scan times and frame ids must be finite")
    if not math.isfinite(first_camera_frame_id):
        raise ScanTimeReferenceMismatch(f"{name}: first_camera_frame_id must be finite")
    if seconds.numel() == 0:
        return
    offset = (seconds * SOURCE_CAMERA_FPS + float(first_camera_frame_id) - ids).abs()  # [T] camera frames
    if float(offset.max()) > _FRAME_ID_ROUNDING_TOLERANCE:
        raise ScanTimeReferenceMismatch(
            f"{name}: scan times are not measured from camera frame {first_camera_frame_id} on the "
            f"{SOURCE_CAMERA_FPS} fps clock (a scan is {float(offset.max()):.3f} frames from the frame it is filed under)"
        )


@dataclass
class SurroundSensorClip:
    """One corner's scans over the kept camera window."""

    name: str
    slot: int  # 1-based sensor slot (0 = front)
    radar_grid: torch.Tensor  # [6,T,H,W], mask channel binary
    map_grid: torch.Tensor  # [6,T,H,W]
    frame_ids: torch.Tensor  # [T] int64, round(video_frame)
    scan_seconds: torch.Tensor  # [T] float32, seconds from the first kept camera frame
    true_ambiguity: torch.Tensor  # [T] float32 m/s
    model_ambiguity: torch.Tensor  # [T] float32 m/s (A', ARS 620 band)
    ego_velocity: torch.Tensor  # [T,3] float32 m/s, this sensor's own velocity in its (mount-corrected) frame

    def num_scans(self) -> int:
        return int(self.radar_grid.shape[1])


def resolve_surround_sensors(names: list[str] | tuple[str, ...] | None) -> tuple[Any, ...]:
    """``multi_radar.RadarSensor`` of each configured corner, in order; refuses the front and unknown names."""
    from cosmos_framework.data.tokenizer.radar import multi_radar

    if not names:
        return ()
    unknown = [name for name in names if name not in multi_radar.SENSORS_BY_NAME]
    if unknown:
        raise ValueError(f"unknown surround radar sensors {unknown}; known: {sorted(multi_radar.SENSORS_BY_NAME)}")
    if FRONT_SENSOR_NAME in names:
        raise ValueError(f"{FRONT_SENSOR_NAME} is slot 0 (the processed column), not a surround sensor")
    if len(set(names)) != len(names):
        raise ValueError(f"surround radar sensors must be distinct, got {list(names)}")
    return tuple(multi_radar.SENSORS_BY_NAME[name] for name in names)


def raw_tar_clip_key(raw_tar: bytes) -> str:
    """The MADS clip key (``<session>_<start_us>_<end_us>``) the raw radar tar's members are named by.

    The radar parser times scans from that key, and a Lance row's ``__key__`` is a row hash rather than the clip key,
    so the key is read from the members (``./<clip key>.<sensor>_scans.parquet``). Raises unless exactly one key is found.
    """
    import io
    import os
    import tarfile

    keys = set()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:*") as tar:
        for name in tar.getnames():
            base = os.path.basename(name)
            if base.endswith("_scans.parquet") and "." in base:
                keys.add(base.split(".", 1)[0])
    if len(keys) != 1:
        raise ValueError(f"raw radar tar names {len(keys)} clip keys ({sorted(keys)[:3]}), expected exactly one")
    key = keys.pop()
    if len(key.rsplit("_", 2)) != 3:
        raise ValueError(f"raw radar tar clip key {key!r} is not <session>_<start_us>_<end_us>")
    return key


def _stored(frame: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """One ``[6,H,W]`` float32 raster at the processed tars' float16 storage precision, then the grid dtype (see _to_video)."""
    return torch.from_numpy(np.ascontiguousarray(frame)).to(dtype=torch.float16).to(dtype=dtype)


def _to_video(frames: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """``[T,6,H,W]`` float32 rasters -> ``[6,T,H,W]`` at the processed tars' precision, mask binary.

    The processed tars store occupied cells as float16 (``rasterizer.pack_occupied``) and empty cells as 0, so a
    float16 round trip of the dense raster gives exactly the values ``preprocessing.decode_scan_grids`` reads back.
    """
    from cosmos_framework.data.tokenizer.radar.grid import MASK

    stored = torch.from_numpy(np.ascontiguousarray(frames)).to(dtype=torch.float16)  # [T,6,H,W]
    video = stored.permute(1, 0, 2, 3).to(dtype=dtype).contiguous()  # [6,T,H,W]
    video[MASK] = (video[MASK] > 0.0).to(dtype=video.dtype)
    return video


@dataclass(frozen=True)
class SurroundRasterConstants:
    """The rasterizer's normalisation, class codes and returnability (loaded once per augmentor)."""

    norms: dict[str, Any]
    codes: dict[str, tuple[int, int]]
    returnability: dict[str, float]

    @classmethod
    def load(cls) -> SurroundRasterConstants:
        from cosmos_framework.data.tokenizer.radar.rasterizer import (
            DEFAULT_CONSTANTS_DIR,
            load_constants,
            load_returnability,
        )

        norms, codes = load_constants(DEFAULT_CONSTANTS_DIR)
        return cls(norms=norms, codes=codes, returnability=load_returnability(DEFAULT_CONSTANTS_DIR))


@dataclass
class SurroundRadarSource:
    """A row's corner radars, bound but not decoded: :meth:`build` rasterizes the kept window on demand."""

    raw_tar: bytes = field(repr=False)
    map_payloads: dict[str, bytes] = field(repr=False)
    rig_json: dict[str, Any] = field(repr=False)
    clip_key: str
    sensors: tuple[Any, ...]
    constants: SurroundRasterConstants = field(repr=False)
    grid_dtype: torch.dtype = torch.float32
    # Corners built concurrently (threads; the rasterizer's numpy work releases the GIL in part). 1 = one after another.
    build_threads: int = 1

    def build(self, kept_camera_frame_ids: torch.Tensor, camera_fps: float) -> list[SurroundSensorClip]:
        """Every configured corner over the kept camera frames ``[kept[0], kept[-1]]``; raises if one cannot be built.

        ``camera_fps`` is the kept clip's rate; with the kept ids' stride it must give the 30 fps source clock the scans
        are placed on.
        """
        from cosmos_framework.data.tokenizer.radar import multi_radar, sensor_map

        ids = kept_camera_frame_ids.to(dtype=torch.float64).reshape(-1)  # [F]
        if ids.numel() < 2:
            raise ValueError(f"surround needs at least 2 kept camera frames, got {ids.numel()}")
        steps = ids[1:] - ids[:-1]
        stride = float(steps[0].item())
        if stride <= 0 or not bool((steps == stride).all()):
            raise ValueError("kept camera frame ids are not evenly spaced")
        if abs(camera_fps * stride - SOURCE_CAMERA_FPS) > 0.05 * SOURCE_CAMERA_FPS:
            raise ValueError(
                f"camera fps {camera_fps} x stride {stride} is not the {SOURCE_CAMERA_FPS} fps source clock"
            )
        first, last = int(ids[0].item()), int(ids[-1].item())
        context = sensor_map.load_map_context(
            self.map_payloads, codes=self.constants.codes, returnability=self.constants.returnability
        )
        upper = len(context.poses) - 2.0

        def plan(slot: int, sensor: Any) -> tuple[Any, np.ndarray, list[float]]:
            """The corner's window and the scans inside the kept camera frames (cycle order)."""
            window = multi_radar.load_sensor_window(
                self.raw_tar, sensor, rig_json=self.rig_json, clip_key=self.clip_key
            )
            frame_of = sensor_map.scan_frames(window, context, clip_key=self.clip_key)
            chosen, frames = [], []
            for scan in window.scan_ids:  # cycle order
                frame = frame_of[int(scan)]
                # NaN: a scan the sensor-time alignment cannot place on this clip's camera clock (outside its exposures);
                # skipped, as the processing pipeline writes no such scan. Checked before rounding.
                if not np.isfinite(frame) or not 1.0 <= frame <= upper:
                    continue
                if first <= int(round(frame)) <= last:
                    chosen.append(int(scan))
                    frames.append(frame)
            if not chosen:
                raise ValueError(f"{sensor.name}: no scan inside camera frames [{first}, {last}] and the poses")
            return window, np.asarray(chosen, dtype=np.int64), frames

        plans = [plan(slot, sensor) for slot, sensor in enumerate(self.sensors, start=1)]
        from cosmos_framework.data.tokenizer.radar.grid import GRID, MASK, NUM_CHANNELS

        bins, cols = GRID.range_bins, GRID.azimuth_cols
        # Each scan is rasterized on its own and written straight into its slot of the corner's [6,T,H,W] output at the
        # grid dtype, so no [T,6,H,W] float32 stack is held (~17 GB per corner at 397 frames) and the threads share
        # work at scan granularity across all corners.
        outputs = [
            (
                torch.empty((NUM_CHANNELS, len(scan_ids), bins, cols), dtype=self.grid_dtype),
                torch.empty((NUM_CHANNELS, len(scan_ids), bins, cols), dtype=self.grid_dtype),
            )
            for _, scan_ids, _ in plans
        ]

        def raster_scan(job: tuple[int, int, bool]) -> None:
            corner, index, is_map = job
            window, scan_ids, _ = plans[corner]
            scan = scan_ids[index : index + 1]
            if is_map:
                frame = sensor_map.rasterize_sensor_map(
                    window,
                    scan,
                    context,
                    rig_json=self.rig_json,
                    clip_key=self.clip_key,
                    norms=self.constants.norms,
                    codes=self.constants.codes,
                    returnability=self.constants.returnability,
                )[0]  # [6,H,W]
            else:
                frame = multi_radar.rasterize_window(window, scan, self.constants.norms)[0]  # [6,H,W]
            outputs[corner][int(is_map)][:, index] = _stored(frame, self.grid_dtype)  # [6,H,W]

        jobs = [
            (c, i, is_map)
            for c, (_, scan_ids, _) in enumerate(plans)
            for i in range(len(scan_ids))
            for is_map in (False, True)
        ]
        if self.build_threads <= 1:
            for job in jobs:
                raster_scan(job)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=self.build_threads) as pool:
                list(pool.map(raster_scan, jobs))

        clips = []
        for (slot, sensor), (window, scan_ids, frames), (radar_grid, map_grid) in zip(
            enumerate(self.sensors, start=1), plans, outputs, strict=True
        ):
            for video in (radar_grid, map_grid):
                video[MASK] = (video[MASK] > 0.0).to(dtype=video.dtype)
            position = {int(scan): index for index, scan in enumerate(window.scan_ids)}
            true_a = window.scan_ambiguity_mps[[position[int(scan)] for scan in scan_ids]].astype(np.float32)  # [T]
            video_frames = torch.tensor(frames, dtype=torch.float64)  # [T]
            # The corner's own motion at each scan's time (v_rig + w x r at its mount, its frame), not the front's.
            velocity = sensor_map.sensor_velocities(
                context.poses, frames, rig_json=self.rig_json, rig_name=sensor.rig_name
            )  # [T,3]
            clips.append(
                SurroundSensorClip(
                    name=sensor.name,
                    slot=slot,
                    radar_grid=radar_grid,
                    map_grid=map_grid,
                    frame_ids=torch.round(video_frames).to(dtype=torch.int64),
                    scan_seconds=scan_seconds_from_camera_frames(video_frames, float(ids[0].item())),
                    true_ambiguity=torch.from_numpy(true_a),
                    model_ambiguity=torch.from_numpy(multi_radar.model_ambiguity(true_a, sensor.family)),
                    ego_velocity=torch.from_numpy(velocity.astype(np.float32)),
                )
            )
        return clips


class ExtractSurroundRadarWindows:
    """Bind the configured corner radars of a row (raw tar + SD-map streams + rig) for the formatter.

    Reads ``SURROUND_RAW_RADAR_KEY`` and ``SURROUND_MAP_PAYLOADS_KEY`` (both consumed) and the rig at ``rig_key``
    (read, not popped: the front's mount check consumes it later); writes a :class:`SurroundRadarSource` at
    ``SURROUND_RADAR_SOURCE_KEY``. A row that carries no front radar plan is passed through untouched (it trains
    without radar, as in the front-only recipe). A row with a front radar but missing surround inputs is dropped, so
    no radar sample trains with fewer than every configured sensor.
    """

    def __init__(
        self,
        sensors: list[str] | tuple[str, ...] = DEFAULT_SURROUND_SENSORS,
        *,
        rig_key: str,
        front_plan_key: str,
        grid_dtype: torch.dtype = torch.float32,
        build_threads: int = 1,
    ) -> None:
        if build_threads < 1:
            raise ValueError(f"build_threads must be >= 1, got {build_threads}")
        self.build_threads = build_threads
        self.sensors = resolve_surround_sensors(tuple(sensors))
        if not self.sensors:
            raise ValueError("ExtractSurroundRadarWindows needs at least one surround sensor")
        self.rig_key = rig_key
        self.front_plan_key = front_plan_key
        self.grid_dtype = grid_dtype
        self.constants = SurroundRasterConstants.load()
        self.drops: dict[str, int] = {}
        self.samples = 0

    def _drop(self, reason: str, data: dict[str, Any]) -> None:
        kind = reason.split(":", 1)[0]
        self.drops[kind] = self.drops.get(kind, 0) + 1
        if self.drops[kind] <= 3 or self.drops[kind] % 1000 == 0:
            log.warning(
                f"ExtractSurroundRadarWindows: dropped {data.get('__key__')!r} ({reason}); drops so far {self.drops} "
                f"of {self.samples} samples (this worker)",
                rank0_only=False,
            )

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        self.samples += 1
        raw_tar = data.pop(SURROUND_RAW_RADAR_KEY, None)
        payloads = data.pop(SURROUND_MAP_PAYLOADS_KEY, None)
        if data.get(self.front_plan_key) is None:
            return data  # no usable front radar: the formatter keeps it as a camera (+ LiDAR) sample
        if not isinstance(raw_tar, bytes):
            self._drop("missing raw radar tar", data)
            return None
        if not isinstance(payloads, dict):
            self._drop(
                f"missing map streams: {payloads!r}" if isinstance(payloads, str) else "missing map streams", data
            )
            return None
        rig_json = data.get(self.rig_key)
        if not isinstance(rig_json, dict):
            self._drop(f"missing rig {self.rig_key!r}", data)
            return None
        try:
            clip_key = raw_tar_clip_key(raw_tar)
        except Exception as error:  # noqa: BLE001 - an unreadable tar drops the sample, logged
            self._drop(f"raw radar tar: {error}", data)
            return None
        data[SURROUND_RADAR_SOURCE_KEY] = SurroundRadarSource(
            raw_tar=raw_tar,
            map_payloads=payloads,
            rig_json=rig_json,
            clip_key=clip_key,
            sensors=self.sensors,
            constants=self.constants,
            grid_dtype=self.grid_dtype,
            build_threads=self.build_threads,
        )
        return data


def surround_radar_items(
    front_items: list[torch.Tensor],
    front_ambiguity: torch.Tensor,
    front_frame_ids: torch.Tensor,
    clips: list[SurroundSensorClip],
    *,
    keep_control: bool = True,
    front_scan_seconds: torch.Tensor | None = None,
    first_camera_frame_id: float | None = None,
) -> dict[str, list[Any]]:
    """The radar item list and its per-item rows: ``[map_front, radar_front, map_1, radar_1, ...]``.

    ``front_items`` is the front's ``[map, radar]`` pair, or ``[radar]`` alone when the sample dropped its controls
    (``keep_control=False``), in which case every corner contributes its radar alone too. Returns
    ``{"radar": items, "radar_doppler_ambiguity": A' rows, RADAR_ITEM_SCAN_SECONDS_KEY: rows,
    RADAR_ITEM_TRUE_AMBIGUITY_KEY: rows, RADAR_ITEM_CAMERA_FRAME_IDS_KEY: rows,
    RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND: rows (None for the front)}``, each one row per item.

    ``front_scan_seconds`` ``[T]`` (``radar_scan_time_positions``) are the front's measured scan times, written on its
    items' time rows; None leaves those rows None (grid placement). With them, ``first_camera_frame_id`` (the source id
    of the first kept camera frame) is required, and every radar's times are checked against it
    (:func:`check_scan_seconds_reference`): each scan's time must round back onto the camera frame it is filed under.
    For the front this checks that each scan's ``camera_frame_id`` matches its ``video_frame``. The corners' frame ids
    are their rounded ``video_frame`` and their times share this reference by construction, so for them the check
    cannot fail. A mismatch raises :class:`ScanTimeReferenceMismatch`, and the caller drops the whole sample, not
    only its radar.
    """
    group = RADAR_ITEMS_PER_SENSOR if keep_control else 1
    if len(front_items) != group:
        raise ValueError(f"surround needs the front's {group} radar items, got {len(front_items)}")
    if front_scan_seconds is not None:
        if first_camera_frame_id is None:
            raise ValueError("front_scan_seconds needs first_camera_frame_id, the reference every radar is timed from")
        check_scan_seconds_reference(FRONT_SENSOR_NAME, front_scan_seconds, front_frame_ids, first_camera_frame_id)
        for clip in clips:
            check_scan_seconds_reference(clip.name, clip.scan_seconds, clip.frame_ids, first_camera_frame_id)
    items = list(front_items)
    model_rows = [front_ambiguity.clone() for _ in range(group)]
    # The front's measured times under radar_scan_time_positions; None otherwise (it keeps its grid placement).
    second_rows: list[torch.Tensor | None] = [
        None if front_scan_seconds is None else front_scan_seconds.clone() for _ in range(group)
    ]
    true_rows = [front_ambiguity.clone() for _ in range(group)]
    front_ids = front_frame_ids.to(dtype=torch.float32)
    id_rows = [front_ids.clone() for _ in range(group)]
    velocity_rows: list[torch.Tensor | None] = [None] * group  # the front's speed comes from its manifest
    for clip in clips:
        items.extend([clip.map_grid, clip.radar_grid] if keep_control else [clip.radar_grid])
        model_rows.extend(clip.model_ambiguity.clone() for _ in range(group))
        second_rows.extend(clip.scan_seconds.clone() for _ in range(group))
        true_rows.extend(clip.true_ambiguity.clone() for _ in range(group))
        id_rows.extend(clip.frame_ids.to(dtype=torch.float32) for _ in range(group))
        velocity_rows.extend(clip.ego_velocity.clone() for _ in range(group))
    return {
        "radar": items,
        "radar_doppler_ambiguity": model_rows,
        RADAR_ITEM_SCAN_SECONDS_KEY: second_rows,
        RADAR_ITEM_TRUE_AMBIGUITY_KEY: true_rows,
        RADAR_ITEM_CAMERA_FRAME_IDS_KEY: id_rows,
        RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND: velocity_rows,
    }


def surround_ego_speed_rows(
    front_frame_ids: torch.Tensor, front_ego_speed: torch.Tensor | None, rows: dict[str, list[Any]]
) -> list[torch.Tensor | None]:
    """One ego-speed row per item, each radar's own sensor speed.

    A front item (no velocity row) gets the front's per-scan manifest speed at its camera frame ids, or None when the
    front carries none. A corner item gets ``|v|`` of its own sensor-frame velocity row: the front's speed is the
    front mount's, and the corners sit at other lever arms (``v_rig + w x r``), so it is not theirs.
    """
    id_rows = rows[RADAR_ITEM_CAMERA_FRAME_IDS_KEY]
    velocity_rows = rows[
        RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND
    ]  # a missing key is a bug, not 'front speed for every corner'
    front_known = (
        front_ego_speed is not None
        and front_ego_speed.numel() == front_frame_ids.numel()
        and front_frame_ids.numel() >= 1
    )
    xp = front_frame_ids.to(dtype=torch.float64).numpy()
    fp = front_ego_speed.to(dtype=torch.float64).numpy() if front_known and front_ego_speed is not None else None
    speeds: list[torch.Tensor | None] = []
    for ids, velocity in zip(id_rows, velocity_rows, strict=True):
        if velocity is not None:
            speeds.append(torch.linalg.vector_norm(velocity.to(dtype=torch.float32), dim=-1))  # [T]
        elif fp is not None:
            speeds.append(torch.from_numpy(np.interp(ids.to(dtype=torch.float64).numpy(), xp, fp).astype(np.float32)))
        else:
            speeds.append(None)
    return speeds
