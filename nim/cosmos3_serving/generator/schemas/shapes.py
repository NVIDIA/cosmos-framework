# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Output shapes: the public resolution table and the VAE's temporal frame cadence."""

# (W, H) per resolution tier and aspect ratio, copied from the model's own table
# (cosmos3._src.vfm.datasets.utils.VIDEO_RES_SIZE_INFO). Only the tiers the API
# serves are kept: upstream 704 is training-only and 1080+ are image-only or
# dataset-filter tiers.
VIDEO_RES_SIZE_INFO: dict[str, dict[str, tuple[int, int]]] = {
    "256": {"1,1": (256, 256), "4,3": (320, 256), "3,4": (256, 320), "16,9": (320, 192), "9,16": (192, 320)},
    "480": {"1,1": (640, 640), "4,3": (736, 544), "3,4": (544, 736), "16,9": (832, 480), "9,16": (480, 832)},
    "720": {"1,1": (960, 960), "4,3": (1104, 832), "3,4": (832, 1104), "16,9": (1280, 720), "9,16": (720, 1280)},
}
MAX_NUM_FRAMES = 397
MAX_NUM_FRAMES_BY_TIER = {"256": MAX_NUM_FRAMES, "480": 297, "720": 197}

_ASPECTS = ("16,9", "1,1", "9,16", "4,3", "3,4")

# Public resolution keys -> (W, H): "<tier>_<w>_<h>", plus a bare "<tier>" alias for 16:9.
SUPPORTED_RESOLUTIONS: dict[str, tuple[int, int]] = {}
for _tier, _sizes in VIDEO_RES_SIZE_INFO.items():
    SUPPORTED_RESOLUTIONS[_tier] = _sizes["16,9"]
    for _aspect in _ASPECTS:
        SUPPORTED_RESOLUTIONS[f"{_tier}_{_aspect.replace(',', '_')}"] = _sizes[_aspect]
del _tier, _sizes, _aspect


def tier_and_aspect(resolution: str) -> tuple[str, str]:
    """Split a public resolution key: "480_4_3" -> ("480", "4,3"), "480" -> ("480", "16,9")."""
    if resolution not in SUPPORTED_RESOLUTIONS:
        raise ValueError(f"unknown resolution key {resolution!r}")
    tier, _, suffix = resolution.partition("_")
    return tier, suffix.replace("_", ",") or "16,9"


# Cosmos3's VAE compresses pixel frames temporally by this factor, with a causal
# first frame, so native frame counts follow 4k+1: 1, 5, 9, ... Other requested
# counts are generated at the next native count and trimmed before encoding.
TEMPORAL_COMPRESSION_FACTOR = 4


def model_frame_count(num_frames: int) -> int:
    """Round a requested pixel-frame count up to the VAE's native cadence."""
    if num_frames <= 1:
        return num_frames
    factor = TEMPORAL_COMPRESSION_FACTOR
    return (num_frames - 2 + factor) // factor * factor + 1


# Decoded-size caps for public media inputs, the canonical values: the base64
# schema limits derive from them and media.py enforces them on decoded bytes.
# The image cap keeps the base64 schema limit of every image field unchanged.
MAX_IMAGE_INPUT_BYTES: int = 15_000_000
MAX_VIDEO_INPUT_BYTES: int = 75_000_000
# Float32 [3, S, 128, 1800] HD-map control covering the longest MADS clip (217 sweeps).
MAX_LIDAR_INPUT_BYTES: int = 640_000_000


def base64_length(num_bytes: int) -> int:
    """Padded base64 length of ``num_bytes`` raw bytes."""
    return 4 * -(-num_bytes // 3)
