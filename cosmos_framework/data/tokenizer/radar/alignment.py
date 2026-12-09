# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Radar-to-video frame-axis alignment for bulk and interactive pipelines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from cosmos_framework.data.tokenizer.radar.ars620 import Ars620Clip

AlignmentMode = Literal["auto", "camera_timestamp", "symmetric"]

SYMMETRIC_ALIGNMENT = "symmetric: video centred on the clip-key window"
CAMERA_TIMESTAMP_ALIGNMENT = "front_camera_timestamp: system exposure midpoints"


class IncompleteCameraTimestamps(ValueError):
    """Fewer exposure bounds than video frames.

    Separated from malformed bounds so ``auto`` mode can treat short coverage as
    missing data and substitute the symmetric heuristic, while corrupt values
    still reject the clip.
    """


def parse_clip_key(clip_key: str) -> tuple[str, int, int]:
    """Split ``<session_uuid>_<start_us>_<end_us>`` into its parts."""
    session, start, end = clip_key.rsplit("_", 2)
    return session, int(start), int(end)


def video_start_us_symmetric(clip_key: str, *, framerate: float, num_frames: int) -> float:
    """Start of the encoded video on the system clock, from symmetric centring."""
    _, clip_start_us, clip_end_us = parse_clip_key(clip_key)
    return clip_start_us - (num_frames / framerate * 1e6 - (clip_end_us - clip_start_us)) / 2.0


def fractional_frame_symmetric(
    timestamp_us: np.ndarray,
    clip_key: str,
    *,
    framerate: float,
    num_frames: int,
) -> np.ndarray:
    """Map radar scan timestamps to the video frame axis via symmetric centring."""
    video_start_us = video_start_us_symmetric(clip_key, framerate=framerate, num_frames=num_frames)
    return (timestamp_us.astype(np.float64) - video_start_us) / 1e6 * framerate


def fractional_frame_from_camera_timestamps(
    timestamp_us: np.ndarray,
    *,
    start_us: np.ndarray,
    end_us: np.ndarray,
) -> np.ndarray:
    """Map radar scan timestamps via front-camera exposure midpoints."""
    start_us = np.asarray(start_us, dtype=np.float64)
    end_us = np.asarray(end_us, dtype=np.float64)
    if start_us.ndim != 1 or end_us.ndim != 1 or start_us.shape != end_us.shape or len(start_us) == 0:
        raise ValueError("camera exposure bounds must be non-empty, same-length 1D arrays")
    if not np.all(np.isfinite(start_us)) or not np.all(np.isfinite(end_us)):
        raise ValueError("camera exposure bounds must be finite")
    if np.any(end_us < start_us):
        raise ValueError("camera exposure end timestamps must not precede start timestamps")
    mid_us = (start_us + end_us) / 2.0
    if np.any(np.diff(mid_us) <= 0.0):
        raise ValueError("camera exposure midpoints must be strictly increasing")
    frame_axis = np.arange(len(start_us), dtype=np.float64)
    return np.interp(timestamp_us.astype(np.float64), mid_us, frame_axis, left=np.nan, right=np.nan)


# Midpoint spacing this far from 1e6/framerate rejects the clip. Real ARS 620
# clips span 33,331-33,349 us against a nominal 33,333.3 at 30 fps (0.05%), so
# the band is wide enough for genuine jitter and for the slightly longer period
# of the 354-frame clips, while still catching nanosecond units, a collapsed
# span, or bounds taken at a different frame rate.
_PERIOD_TOLERANCE = 0.05


def _camera_exposure_bounds(
    camera_start_us: np.ndarray | None,
    camera_end_us: np.ndarray | None,
    *,
    num_frames: int,
    framerate: float,
    clip_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and select one exposure interval for every video frame."""
    if camera_start_us is None or camera_end_us is None:
        raise ValueError("camera_timestamp alignment requires per-frame exposure bounds")
    start_us = np.asarray(camera_start_us, dtype=np.float64)
    end_us = np.asarray(camera_end_us, dtype=np.float64)
    if start_us.ndim != 1 or end_us.ndim != 1:
        raise ValueError("camera exposure bounds must be 1D arrays")
    if len(start_us) != len(end_us):
        raise ValueError(f"camera exposure bounds differ in length: {len(start_us)} starts, {len(end_us)} ends")

    # Validate whatever bounds were supplied *before* judging the coverage
    # short. Checking the length first lets a truncated array of corrupt values
    # read as merely incomplete, and ``auto`` then substitutes the symmetric
    # heuristic instead of rejecting the clip. Only a wholly absent set is
    # missing data.
    if len(start_us) > 0:
        fractional_frame_from_camera_timestamps(start_us, start_us=start_us, end_us=end_us)
    if len(start_us) < num_frames:
        raise IncompleteCameraTimestamps(
            f"camera_timestamp alignment requires at least {num_frames} exposure bounds, "
            f"got {len(start_us)} starts and {len(end_us)} ends"
        )
    start_us = start_us[:num_frames]
    end_us = end_us[:num_frames]

    # Self-consistent bounds can still belong to another clip or be recorded on
    # another scale: those are finite, ordered and strictly increasing, so the
    # checks above accept them and every scan is then assigned the wrong frame.
    mid_us = (start_us + end_us) / 2.0
    if len(mid_us) > 1:
        expected_period_us = 1e6 / framerate
        measured_period_us = float(np.median(np.diff(mid_us)))
        if abs(measured_period_us - expected_period_us) > _PERIOD_TOLERANCE * expected_period_us:
            raise ValueError(
                f"camera exposure midpoints advance {measured_period_us:.1f} us per frame, "
                f"expected about {expected_period_us:.1f} us at {framerate} fps"
            )

    _, clip_start_us, clip_end_us = parse_clip_key(clip_key)
    if mid_us[-1] < clip_start_us or mid_us[0] > clip_end_us:
        raise ValueError(
            f"camera exposure bounds [{mid_us[0]:.0f}, {mid_us[-1]:.0f}] do not overlap "
            f"clip window [{clip_start_us}, {clip_end_us}]"
        )
    return start_us, end_us


def build_fractional_frame(
    clip: Ars620Clip,
    clip_key: str,
    *,
    framerate: float,
    num_frames: int,
    camera_start_us: np.ndarray | None = None,
    camera_end_us: np.ndarray | None = None,
    mode: AlignmentMode = "auto",
) -> tuple[np.ndarray, str]:
    """Return fractional frame positions and a manifest alignment string."""
    return build_fractional_timestamps(
        clip.timestamp_us,
        clip_key,
        framerate=framerate,
        num_frames=num_frames,
        camera_start_us=camera_start_us,
        camera_end_us=camera_end_us,
        mode=mode,
    )


def build_fractional_scan_frame(
    clip: Ars620Clip,
    clip_key: str,
    *,
    framerate: float,
    num_frames: int,
    camera_start_us: np.ndarray | None = None,
    camera_end_us: np.ndarray | None = None,
    mode: AlignmentMode = "auto",
) -> tuple[np.ndarray, str]:
    """Return fractional frame positions for every scan, including empty ones."""
    return build_fractional_timestamps(
        clip.scans.timestamp_us,
        clip_key,
        framerate=framerate,
        num_frames=num_frames,
        camera_start_us=camera_start_us,
        camera_end_us=camera_end_us,
        mode=mode,
    )


def build_fractional_timestamps(
    timestamp_us: np.ndarray,
    clip_key: str,
    *,
    framerate: float,
    num_frames: int,
    camera_start_us: np.ndarray | None = None,
    camera_end_us: np.ndarray | None = None,
    mode: AlignmentMode = "auto",
) -> tuple[np.ndarray, str]:
    """Map arbitrary sensor timestamps to fractional video-frame positions.

    In ``auto`` mode, exposure bounds that are present but malformed raise
    rather than degrade to the symmetric heuristic, so bulk preprocessing skips
    the clip instead of writing a raster aligned to the wrong frames.
    """
    if mode == "camera_timestamp":
        start_us, end_us = _camera_exposure_bounds(
            camera_start_us,
            camera_end_us,
            num_frames=num_frames,
            framerate=framerate,
            clip_key=clip_key,
        )
        frames = fractional_frame_from_camera_timestamps(timestamp_us, start_us=start_us, end_us=end_us)
        return frames, CAMERA_TIMESTAMP_ALIGNMENT

    if mode == "symmetric":
        frames = fractional_frame_symmetric(
            timestamp_us,
            clip_key,
            framerate=framerate,
            num_frames=num_frames,
        )
        return frames, SYMMETRIC_ALIGNMENT

    # auto: prefer camera timestamps when present, otherwise symmetric heuristic.
    if camera_start_us is not None and camera_end_us is not None:
        try:
            start_us, end_us = _camera_exposure_bounds(
                camera_start_us,
                camera_end_us,
                num_frames=num_frames,
                framerate=framerate,
                clip_key=clip_key,
            )
        except IncompleteCameraTimestamps:
            # Short coverage means the authoritative timestamps are absent, not
            # wrong, so fall through to the symmetric heuristic. Non-finite,
            # reversed, or non-monotonic bounds propagate instead.
            pass
        else:
            frames = fractional_frame_from_camera_timestamps(timestamp_us, start_us=start_us, end_us=end_us)
            return frames, CAMERA_TIMESTAMP_ALIGNMENT

    frames = fractional_frame_symmetric(
        timestamp_us,
        clip_key,
        framerate=framerate,
        num_frames=num_frames,
    )
    return frames, SYMMETRIC_ALIGNMENT
