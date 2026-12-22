# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Immutable, explicitly sampled CFR video observations for Qwen3-VL.

This does not decode or sample a video file. The operator supplies frozen local
frame images and their source-clock mapping. Both workers verify/decode the same
bytes independently, then disable processor-side frame sampling.
"""

import hashlib
import io
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from cosmos_framework.posttrain.utils.identity import canonical_json_sha256

FRAME_VIDEO_FORMAT = "posttrain.cfr-frames.v1"
FRAME_VIDEO_DECODE = "pillow-exif-rgb.v1"
MAX_ENCODED_BYTES = 128 * 1024 * 1024
MAX_DECODED_PIXELS = 64 * 1024 * 1024


def validate_frame_manifest(value: Any) -> dict[str, Any]:
    """Validate the versioned mapping without loading media; return bounded identity.

    Paths are worker-local addresses, not content identity. Time is source-frame
    index / fps; arbitrary VFR/PTS mappings are deliberately rejected in v1.
    """
    fields = {"format", "source_id", "selection_revision", "fps", "total_frames", "cutoff", "frames"}
    if not isinstance(value, Mapping) or set(value) != fields or value.get("format") != FRAME_VIDEO_FORMAT:
        raise ValueError("video requires an exact posttrain.cfr-frames.v1 manifest")
    for key in ("source_id", "selection_revision"):
        if not isinstance(value[key], str) or not value[key] or len(value[key]) > 512:
            raise ValueError(f"frame manifest {key} must be a bounded nonempty string")
    fps, cutoff = value["fps"], value["cutoff"]
    if (
        any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (fps, cutoff))
        or fps <= 0
        or cutoff < 0
    ):
        raise ValueError("frame manifest fps/cutoff must be finite, with fps>0 and cutoff>=0")
    total = value["total_frames"]
    if type(total) is not int or total < 1:
        raise ValueError("frame manifest total_frames must be a positive integer")
    frames = value["frames"]
    if not isinstance(frames, (list, tuple)) or not 1 <= len(frames) <= 256:
        raise ValueError("frame manifest requires 1..256 ordered frames")
    identities: list[dict[str, Any]] = []
    previous = -1
    for frame in frames:
        if not isinstance(frame, Mapping) or set(frame) != {"path", "sha256", "index", "time"}:
            raise ValueError("frame needs exactly path, sha256, index, time")
        index, timestamp, digest, path = frame["index"], frame["time"], frame["sha256"], frame["path"]
        if type(index) is not int or not previous < index < total:
            raise ValueError("frame indices must be strictly increasing and in source bounds")
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or not math.isclose(timestamp, index / fps, rel_tol=0, abs_tol=1e-6)
            or timestamp > cutoff
        ):
            raise ValueError("frame timestamp must match the CFR source index and not exceed cutoff")
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError("frozen frame paths must be absolute local paths")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("frozen frame sha256 must be a lowercase hexadecimal digest")
        identities.append({"sha256": digest, "index": index, "time": float(timestamp)})
        previous = index
    return {
        "format": FRAME_VIDEO_FORMAT,
        "decode": FRAME_VIDEO_DECODE,
        "source_id": value["source_id"],
        "selection_revision": value["selection_revision"],
        "fps": float(fps),
        "total_frames": total,
        "cutoff": float(cutoff),
        "frames": identities,
    }


def materialize_frame_video(value: Mapping[str, Any]) -> tuple[list[np.ndarray], dict[str, Any], str]:
    """Read once, verify encoded bytes, and bind normalized RGB pixels into the UUID."""
    identity = validate_frame_manifest(value)
    arrays: list[np.ndarray] = []
    pixels: list[dict[str, Any]] = []
    encoded_bytes = 0
    decoded_pixels = 0
    for frame in value["frames"]:
        with Path(frame["path"]).open("rb") as stream:
            payload = stream.read(min(64 * 1024 * 1024, MAX_ENCODED_BYTES - encoded_bytes) + 1)
        encoded_bytes += len(payload)
        if encoded_bytes > MAX_ENCODED_BYTES:
            raise ValueError("frozen video exceeds the aggregate encoded byte bound")
        if len(payload) > 64 * 1024 * 1024 or hashlib.sha256(payload).hexdigest() != frame["sha256"]:
            raise ValueError("frozen video frame content digest mismatch or oversized frame")
        with Image.open(io.BytesIO(payload)) as image:
            decoded_pixels += image.width * image.height
            if decoded_pixels > MAX_DECODED_PIXELS:
                raise ValueError("frozen video exceeds the aggregate decoded pixel bound")
            if image.width * image.height > 16_777_216:
                raise ValueError("frozen video frame exceeds the pixel bound")
            array = np.array(ImageOps.exif_transpose(image).convert("RGB"), copy=True)  # [H,W,3]
        if arrays and array.shape != arrays[0].shape:
            raise ValueError("frozen video frames must have identical dimensions")
        arrays.append(array)
        pixels.append({"shape": list(array.shape), "sha256": hashlib.sha256(array.tobytes()).hexdigest()})
    identity["pixels"] = pixels
    metadata = {
        "fps": identity["fps"],
        "total_num_frames": identity["total_frames"],
        "frames_indices": [frame["index"] for frame in identity["frames"]],
    }
    uuid = f"{FRAME_VIDEO_FORMAT}:{canonical_json_sha256(identity, context='frozen video identity')}"
    return arrays, metadata, uuid


def frozen_video_uuids(messages: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Read the packer's verified ordered-video identity from its private message copies."""
    return tuple(
        block["_frozen_video_uuid"]
        for message in messages
        for block in message["content"]
        if "_frozen_video_uuid" in block
    )
