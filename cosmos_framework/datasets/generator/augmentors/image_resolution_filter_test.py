# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace

import pytest
from PIL import Image

from cosmos_framework.datasets.generator.augmentors.image_resolution_filter import (
    ImageResolutionFilter,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _sample(width: int, height: int, aspect_ratio: str) -> dict[str, object]:
    url = SimpleNamespace(meta=SimpleNamespace(opts={"aspect_ratio": aspect_ratio}))
    return {"images": Image.new("RGB", (width, height)), "__url__": url}


@pytest.mark.parametrize(
    ("size_wh", "aspect_ratio", "kept"),
    [
        ((1920, 1080), "16,9", False),
        ((2560, 1440), "16,9", True),
        ((1440, 1440), "1,1", False),
        ((1920, 1920), "1,1", True),
    ],
)
def test_gt1440p_keeps_only_images_that_cover_the_qhd_bucket(
    size_wh: tuple[int, int],
    aspect_ratio: str,
    kept: bool,
) -> None:
    resolution_filter = ImageResolutionFilter(input_keys=["images"], args={"dataset_resolution_type": "gt1440p"})

    result = resolution_filter(_sample(*size_wh, aspect_ratio))

    assert (result is not None) == kept
