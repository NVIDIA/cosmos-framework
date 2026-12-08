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

"""Native WSM4 palette masks and camera-local latent projection.

Colors are proxies, not semantic IDs. This retains the lightnet_v2 collision and
housing guards used in the Auto experiments. Compression/antialiasing can still
alias colors; classify before resizing to preserve small decoded targets.
"""

import math
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from cosmos_framework.datasets.generator.multiview.wsm_spatial_config import (
    BACKGROUND,
    FOREGROUND,
    KNOWN_LIGHT,
    SPECIFIC_SIGN,
    UNKNOWN_LIGHT,
    WSM_GROUPS,
    WSMMaskConfig,
)

WSM_FRAME_IDS_KEY: str = "wsm_native_frame_indices"

# CPU lookup entries retain the group in the low three bits and cache the
# existing per-pixel predicates above it. Neighborhood tests remain separate.
_GROUP_MASK: int = 7
_OFF_FACE_BIT: int = 8
_UNKNOWN_FACE_BIT: int = 16
_HOUSING_BIT: int = 32
_BACKGROUND_BIT: int = 64

SIGN_COLORS: tuple[tuple[int, int, int], ...] = (
    (220, 20, 20),
    (255, 140, 0),
    (200, 0, 100),
    (40, 110, 220),
    (0, 180, 230),
    (30, 60, 200),
    (255, 220, 0),
)
LIGHT_COLORS: tuple[tuple[int, int, int], ...] = (
    (240, 50, 50),
    (255, 200, 0),
    (208, 136, 72),
    (130, 240, 132),
    (255, 255, 255),
    (20, 20, 20),
)
GENERIC_SIGN_COLOR: tuple[int, int, int] = (8, 2, 255)
UNKNOWN_LIGHT_COLOR: tuple[int, int, int] = (150, 150, 150)
# Competing lane, road-marking, boundary, housing/back and box colors prevent
# white lanes, blue lanes, and the shared arrow/boundary colors becoming targets.
FOREGROUND_COLORS: tuple[tuple[int, int, int], ...] = (
    # The dark-blue red-right-arrow entry is indistinguishable from antialiased generic
    # signs/blue lanes. Max pooling amplifies those false targets, so abstain.
    (0, 0, 175),
    (255, 255, 255),
    (244, 244, 244),
    (255, 255, 0),
    (181, 164, 71),
    (255, 0, 0),
    (0, 255, 32),
    (0, 255, 0),
    (0, 0, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 0, 255),
    (0, 128, 255),
    (255, 0, 128),
    (128, 255, 0),
    (0, 255, 128),
    (255, 128, 128),
    (128, 128, 255),
    (100, 100, 100),
    (239, 191, 255),
    (253, 1, 232),
    (207, 255, 191),
    (0, 159, 96),
    (255, 207, 159),
    (0, 128, 159),
    (98, 183, 249),
    (183, 69, 177),
    (108, 179, 59),
    (139, 93, 255),
    (20, 254, 185),
    (40, 40, 40),
    (105, 105, 105),
    (60, 60, 60),
    (200, 200, 200),
)
BOX_GRADIENTS: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((0, 46, 136), (126, 206, 255)),
    ((204, 55, 0), (255, 192, 64)),
    ((148, 0, 62), (255, 124, 171)),
    ((0, 80, 66), (102, 208, 198)),
    ((53, 26, 20), (166, 136, 125)),
)


@lru_cache(maxsize=4)
def palette_lut(
    tolerance: float,
    margin: float,
    device: torch.device,
) -> torch.Tensor:  # returns [256**3]
    """Build a 16-MiB LUT; retain foreground for the modeled palette collisions.

    The distance margin does not establish semantic confidence: an antialiased
    or compressed non-target color can land on a target palette entry.
    """
    radius = math.ceil(tolerance)
    cubes = []
    # LightNet renders arrows/VRU as canonical-colored glyphs. Its unused legacy
    # arrow palette values must not turn compressed road edges into light targets.
    for color in SIGN_COLORS + LIGHT_COLORS + (GENERIC_SIGN_COLOR, UNKNOWN_LIGHT_COLOR):
        channels = [np.arange(max(0, c - radius), min(255, c + radius) + 1, dtype=np.int32) for c in color]
        red, green, blue = np.meshgrid(*channels, indexing="ij")
        cubes.append(((red * 256 + green) * 256 + blue).reshape(-1))
    codes = np.unique(np.concatenate(cubes))
    pixels = np.stack((codes // 65536, codes // 256 % 256, codes % 256), axis=1).astype(np.float32)
    palette: tuple[tuple[tuple[int, int, int], ...], ...] = (
        ((0, 0, 0),),
        FOREGROUND_COLORS,
        SIGN_COLORS,
        LIGHT_COLORS,
        (UNKNOWN_LIGHT_COLOR,),
        (GENERIC_SIGN_COLOR,),
    )
    distances = np.full((len(palette), len(codes)), np.inf, dtype=np.float32)
    for group, colors in enumerate(palette):
        for color in colors:
            distances[group] = np.minimum(distances[group], ((pixels - color) ** 2).sum(axis=1))
    for start, end in BOX_GRADIENTS:
        a, b = np.asarray(start, dtype=np.float32), np.asarray(end, dtype=np.float32)
        delta = b - a
        fraction = np.clip(((pixels - a) * delta).sum(axis=1) / (delta * delta).sum(), 0, 1)
        distances[FOREGROUND] = np.minimum(
            distances[FOREGROUND], ((pixels - a - fraction[:, None] * delta) ** 2).sum(axis=1)
        )
    order = np.argsort(distances, axis=0, kind="stable")
    best = distances[order[0], np.arange(len(codes))]
    second = distances[order[1], np.arange(len(codes))]
    confident = (best <= tolerance**2) & ((np.sqrt(second) - np.sqrt(best)) >= margin)
    labels = np.where(confident & (order[0] >= SPECIFIC_SIGN), order[0], FOREGROUND).astype(np.uint8)
    lut = np.ones(256**3, dtype=np.uint8)
    lut[codes] = labels
    return torch.from_numpy(lut).to(device=device)  # [256**3]


def classify_wsm_frame(rgb: torch.Tensor, config: WSMMaskConfig) -> torch.Tensor:  # [3,H,W] -> [H,W]
    """Use intensity-aware palette matching; gate gray faces by housing evidence."""
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != torch.uint8:
        raise ValueError("WSM classification expects uint8 RGB [3,H,W]")
    if rgb.device.type == "cpu":
        return _classify_wsm_frame_cpu(rgb, config)  # [H,W]
    return _classify_wsm_frame_torch(rgb, config)  # [H,W]


@lru_cache(maxsize=4)
def _cpu_palette_flags(tolerance: float, margin: float, background_max: int) -> np.ndarray:
    """Cache exact scalar color tests in a further 16-MiB CPU lookup table."""
    flags = palette_lut(tolerance, margin, torch.device("cpu")).numpy().copy()
    cube = flags.reshape(256, 256, 256)
    # Gate by the matched palette entry. Codec-tinted candidates can have
    # chroma >8 and previously bypassed the intended off/unknown face guard.
    for group, limit, bit in (
        (KNOWN_LIGHT, 20 + tolerance, _OFF_FACE_BIT),
        (UNKNOWN_LIGHT, 150 + tolerance, _UNKNOWN_FACE_BIT),
    ):
        bound = math.floor(limit) + 1
        region = cube[:bound, :bound, :bound]
        region |= ((region & _GROUP_MASK) == group).astype(np.uint8) * bit
    # max(abs(rgb - level)) <= 8 is exactly this inclusive RGB cube.
    for level in (60, 105, 200):
        cube[level - 8 : level + 9, level - 8 : level + 9, level - 8 : level + 9] |= _HOUSING_BIT
    bound = background_max + 1
    cube[:bound, :bound, :bound] |= _BACKGROUND_BIT
    return flags


def _classify_wsm_frame_cpu(rgb: torch.Tensor, config: WSMMaskConfig) -> torch.Tensor:  # [3,H,W] -> [H,W]
    """Equivalent CPU morphology without large sliding-window torch max pools."""
    # TorchCodec exposes interleaved RGB through a CHW view. Build only the
    # packed int32 codes; cached predicates avoid the planar int32 copy and
    # repeated channel reductions. Work stays per-frame; conditioning is untouched.
    pixels = rgb.numpy()  # [3,H,W]
    codes = np.left_shift(pixels[0], 16, dtype=np.int32)
    codes |= np.left_shift(pixels[1], 8, dtype=np.int32)
    codes |= pixels[2]
    flags = _cpu_palette_flags(config.color_tolerance, config.color_margin, config.background_max)[codes]
    labels = flags & _GROUP_MASK
    achromatic = (flags & (_OFF_FACE_BIT | _UNKNOWN_FACE_BIT)) != 0
    if achromatic.any():
        rows = np.flatnonzero(achromatic.any(axis=1))
        columns = np.flatnonzero(achromatic.any(axis=0))
        # Only these candidates can change. Include the dilation radius and
        # the support box's one-pixel radius so no contributing housing pixel
        # is lost at the crop boundary. Real image boundaries still zero-pad.
        halo = config.achromatic_housing_radius + 1
        top, bottom = max(0, int(rows[0]) - halo), min(labels.shape[0], int(rows[-1]) + halo + 1)
        left, right = max(0, int(columns[0]) - halo), min(labels.shape[1], int(columns[-1]) + halo + 1)
        crop = flags[top:bottom, left:right]
        housing = ((crop & _HOUSING_BIT) != 0).astype(np.uint8)
        support = cv2.boxFilter(housing, cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) >= 2
        size = 2 * config.achromatic_housing_radius + 1
        nearby = cv2.dilate(support.astype(np.uint8), np.ones((size, size), dtype=np.uint8)) > 0
        interior = np.zeros(crop.shape, dtype=np.bool_)
        for bit in (_OFF_FACE_BIT, _UNKNOWN_FACE_BIT):
            face = (crop & bit) != 0
            count = cv2.boxFilter(
                face.astype(np.uint8), cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            interior |= face & (count >= 5)
        labels[top:bottom, left:right][achromatic[top:bottom, left:right] & ~(nearby & interior)] = FOREGROUND
    labels[(flags & _BACKGROUND_BIT) != 0] = BACKGROUND
    return torch.from_numpy(labels)  # [H,W]


def _classify_wsm_frame_torch(rgb: torch.Tensor, config: WSMMaskConfig) -> torch.Tensor:  # [3,H,W] -> [H,W]
    """Torch reference and GPU implementation of the same classification rule."""
    pixels = rgb.to(torch.int32)  # [3,H,W]
    codes = (pixels[0] * 256 + pixels[1]) * 256 + pixels[2]  # [H,W]
    labels = palette_lut(
        config.color_tolerance,
        config.color_margin,
        rgb.device,
    )[codes.long()]  # [H,W]
    background = pixels.amax(dim=0) <= config.background_max  # [H,W]
    high = pixels.amax(dim=0)  # [H,W]
    faces = (
        (labels == KNOWN_LIGHT) & (high <= 20 + config.color_tolerance),  # [H,W]
        (labels == UNKNOWN_LIGHT) & (high <= 150 + config.color_tolerance),  # [H,W]
    )  # tuple[[H,W],[H,W]]
    achromatic_face = faces[0] | faces[1]  # [H,W]
    housing = torch.zeros_like(background)  # [H,W]
    for level in (60, 105, 200):
        housing |= (pixels - level).abs().amax(dim=0) <= 8  # [H,W]
    support = F.avg_pool2d(housing[None, None].float(), 3, stride=1, padding=1) * 9 >= 2  # [1,1,H,W]
    radius = config.achromatic_housing_radius
    support = F.max_pool2d(support.float(), (1, 2 * radius + 1), stride=1, padding=(0, radius))  # [1,1,H,W]
    nearby_housing = F.max_pool2d(support, (2 * radius + 1, 1), stride=1, padding=(radius, 0))[0, 0] > 0  # [H,W]
    # Unknown-gray neighbors must not validate a single dark known-off artifact.
    interior = torch.zeros_like(background)  # [H,W]
    for face in faces:
        count = F.avg_pool2d(face[None, None].float(), 3, stride=1, padding=1)[0, 0] * 9  # [H,W]
        interior |= face & (count >= 5)  # [H,W]
    labels = torch.where(achromatic_face & ~(nearby_housing & interior), FOREGROUND, labels)  # [H,W]
    return torch.where(background, BACKGROUND, labels)  # [H,W]


def _pool_class_bits(
    labels: np.ndarray,
    resize_hw: tuple[int, int],
    target_hw: tuple[int, int],
    factor: int,
) -> np.ndarray:
    """Pool packed presence over the exact resize/crop/latent source footprints.

    Adaptive bins use floor(start * source / resized) and ceil(end * source /
    resized). The union of consecutive bins is the interval between their
    outer endpoints, even for upsampling. OR over that interval preserves
    fractional-boundary overlap without allocating six float image planes.
    """
    bits = np.left_shift(np.uint8(1), labels)
    for axis, (source, resized, target) in enumerate(zip(labels.shape, resize_hw, target_hw, strict=True)):
        bins = target // factor
        if resize_hw == target_hw:
            # The uncropped reference pools directly to the latent grid.
            starts = np.arange(bins, dtype=np.int64) * source // bins
            ends = ((np.arange(1, bins + 1, dtype=np.int64) * source) + bins - 1) // bins
        else:
            offset = round((resized - target) / 2)
            boundaries = offset + np.arange(bins + 1, dtype=np.int64) * factor
            starts = boundaries[:-1] * source // resized
            ends = (boundaries[1:] * source + resized - 1) // resized
        # Each native pixel is visited once plus the existing fractional-bin
        # overlaps. Reducing height first keeps the intermediate at LH x W.
        regions = (
            bits[start:end, :] if axis == 0 else bits[:, start:end] for start, end in zip(starts, ends, strict=True)
        )
        bits = np.stack([np.bitwise_or.reduce(region, axis=axis) for region in regions], axis=axis)
    return bits


@torch.no_grad()
def native_wsm_presence(
    frames: torch.Tensor,
    resize_hw: tuple[int, int],
    target_hw: tuple[int, int],
    config: WSMMaskConfig,
) -> torch.Tensor:  # frames:[T,3,H,W] -> [G,T,LH,LW]
    """Classify decoded native pixels, then conservatively project class presence.

    No RGB or class-ID interpolation is used. Independent class presence
    preserves subpixel targets, packed into bits on CPU. The uncropped path
    pools directly to the latent grid; the cropped path preserves presence
    through resize and the same center-crop coordinates as conditioning video.
    """
    height, width = target_hw
    factor = config.spatial_compression
    if height % factor or width % factor or frames.shape[1] != 3:
        raise ValueError("Native WSM masks require RGB and a VAE-aligned output size")
    lh, lw = height // factor, width // factor
    count = len(WSM_GROUPS)
    result = torch.empty((count, len(frames), lh, lw), dtype=torch.bool, device=frames.device)  # [G,T,LH,LW]
    groups = torch.arange(count, device=frames.device)[:, None, None]  # [G,1,1]
    for index, frame in enumerate(frames):
        labels = classify_wsm_frame(frame, config)  # [H,W]
        source_h, source_w = labels.shape
        if labels.device.type == "cpu" and resize_hw == target_hw and source_h % lh == source_w % lw == 0:
            # Lossless bitwise OR is class-presence pooling, not max over IDs.
            # The 1080p -> 720p path uses 24x24 native pixels per latent cell;
            # avoid allocating/scanning six full-resolution float planes.
            bits = np.left_shift(np.uint8(1), labels.numpy())
            # Reduce contiguous rows first, then the much smaller width bins.
            # OR is associative, so this preserves every class-presence bit.
            rows = np.bitwise_or.reduce(bits.reshape(lh, source_h // lh, source_w), axis=1)
            pooled_bits = np.bitwise_or.reduce(rows.reshape(lh, lw, source_w // lw), axis=2)
            class_bits = np.left_shift(np.uint8(1), np.arange(count, dtype=np.uint8))[:, None, None]
            result[:, index] = torch.from_numpy((pooled_bits[None] & class_bits) != 0)  # [G,LH,LW]
            continue
        if labels.device.type == "cpu" and all(r >= t for r, t in zip(resize_hw, target_hw, strict=True)):
            pooled_bits = _pool_class_bits(labels.numpy(), resize_hw, target_hw, factor)
            class_bits = np.left_shift(np.uint8(1), np.arange(count, dtype=np.uint8))[:, None, None]
            result[:, index] = torch.from_numpy((pooled_bits[None] & class_bits) != 0)  # [G,LH,LW]
            continue
        planes = (labels[None] == groups).float()  # [G,H,W]
        if resize_hw == target_hw:
            pooled = F.adaptive_max_pool2d(planes, (lh, lw))  # [G,LH,LW]
        else:
            # Adaptive max pooling treats output pixels as area bins, including
            # overlapping source pixels at fractional boundaries; never average IDs.
            resized = F.adaptive_max_pool2d(planes, resize_hw)  # [G,RH,RW]
            top, left = round((resize_hw[0] - height) / 2), round((resize_hw[1] - width) / 2)
            cropped = resized[:, top : top + height, left : left + width]  # [G,H_out,W_out]
            pooled = F.max_pool2d(cropped, factor)  # [G,LH,LW]
        result[:, index] = pooled > 0  # [G,LH,LW]
    return result  # [G,T,LH,LW]
