# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# NVIDIA proprietary and confidential.

"""Experiment-scoped 720 image admission and native canvas selection.

All policies sample the same population. Existing expanded-720 passes are
retained; additional images must round up to an explicitly supported canvas.
Canvas tuples are (width, height), including portrait counterparts.

``upsample`` and ``native`` share catalog v1. ``native_v2`` keeps native
geometry and adds the 16:9 1024x576 canvas. ``get_vision_data_resolution`` keeps
its min-side rule for that canvas, so it takes the 480 tier's noise shift and
tokenizer chunk size, as every other 1024x576 image does. Catalog versions also
key node-local filter caches.
"""

import math

import numpy as np

from cosmos_framework.datasets.generator.utils import IMAGE_RES_SIZE_INFO, image_resolution_is_eligible

_NATIVE_LANDSCAPE: tuple[tuple[int, int], ...] = (
    (1024, 768),
    (1024, 784),
    (1024, 800),
    (1024, 816),
    (1024, 832),
    (1024, 688),
    (1008, 768),
    (1008, 752),
    (1008, 672),
)
_NATIVE_LANDSCAPE_V2: tuple[tuple[int, int], ...] = (*_NATIVE_LANDSCAPE, (1024, 576))


def _with_portraits(landscape: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple(shape for w, h in landscape for shape in ((w, h), (h, w)))


IMAGE_NATIVE_720_CANVASES: tuple[tuple[int, int], ...] = _with_portraits(_NATIVE_LANDSCAPE)
IMAGE_NATIVE_720_CANVASES_V2: tuple[tuple[int, int], ...] = _with_portraits(_NATIVE_LANDSCAPE_V2)
IMAGE_UPSAMPLE_720_CANVASES: tuple[tuple[int, int], ...] = (
    *IMAGE_RES_SIZE_INFO["720"].values(),
    (1184, 784),
    (784, 1184),
)
NATIVE_720_CATALOGS: dict[str, tuple[tuple[int, int], ...]] = {
    "native_catalog_v1": IMAGE_NATIVE_720_CANVASES,
    "native_catalog_v2": IMAGE_NATIVE_720_CANVASES_V2,
}
IMAGE_720_POLICY_CATALOGS: dict[str, str] = {
    "upsample": "native_catalog_v1",
    "native": "native_catalog_v1",
    "native_v2": "native_catalog_v2",
}


def image_720_catalog(policy: str) -> str:
    """Return the native canvas catalog version that defines a policy's admission."""
    if policy not in IMAGE_720_POLICY_CATALOGS:
        raise ValueError(f"Unsupported image 720 policy: {policy}")
    return IMAGE_720_POLICY_CATALOGS[policy]


def native_720_canvas(width: int, height: int, catalog: str = "native_catalog_v1") -> tuple[int, int] | None:
    """Return the smallest 16-aligned enclosing canvas when explicitly supported."""
    target = ((width + 15) // 16 * 16, (height + 15) // 16 * 16)
    return target if target in NATIVE_720_CATALOGS[catalog] else None


def native_720_mask(widths: np.ndarray, heights: np.ndarray, catalog: str = "native_catalog_v1") -> np.ndarray:
    """Vectorized catalog membership; invalid dimensions cannot match any canvas."""
    keep = np.zeros(widths.shape, dtype=bool)
    for w, h in NATIVE_720_CATALOGS[catalog]:
        keep |= (widths > w - 16) & (widths <= w) & (heights > h - 16) & (heights <= h)
    return keep


def expanded_720_eligible(
    width: int | None, height: int | None, aspect_ratio: str, catalog: str = "native_catalog_v1"
) -> bool:
    """Union legacy/10%-expanded passes with the additional native candidates."""
    if width is None or height is None or not math.isfinite(width) or not math.isfinite(height):
        return False
    if width <= 0 or height <= 0:
        return False
    return native_720_canvas(width, height, catalog) is not None or image_resolution_is_eligible(
        width, height, *IMAGE_RES_SIZE_INFO["720"][aspect_ratio], allow_720p_upscale=True
    )


def image_720_target(width: int, height: int, aspect_ratio: str, policy: str) -> tuple[int, int]:
    """Resolve a bounded canvas without changing the existing global bucket tables."""
    native = native_720_canvas(width, height, image_720_catalog(policy))
    if native is not None:
        if policy != "upsample":
            return native
        # Symmetric aspect matching; add a near-3:2 720-area bucket for the new families.
        return min(IMAGE_UPSAMPLE_720_CANVASES, key=lambda s: abs(math.log((s[0] / s[1]) / (width / height))))
    # Retain standard canvases for other legacy/10%-expanded rows. Native mode
    # fits large sources downward, but pads smaller sources without enlargement.
    return IMAGE_RES_SIZE_INFO["720"][aspect_ratio]
