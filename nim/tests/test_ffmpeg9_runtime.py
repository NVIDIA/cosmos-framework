# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The built image ships the codec-clean FFmpeg 9 media stack.

Runs inside the final image (CI runtime-tests job), so it checks the result
of the build rather than the Dockerfile text.
"""

from __future__ import annotations

import re
import subprocess
from importlib.metadata import version
from pathlib import Path

import pytest

if not Path("/usr/local/bin/ffmpeg").is_file():
    pytest.skip("checks the built serving image", allow_module_level=True)

import av  # noqa: E402
import cv2  # noqa: E402

FFMPEG_VERSION = "9.0.2"
MEDIA_LOCAL_VERSION = "nv.c3.ffmpeg9.0.2.r3"


def test_ffmpeg_cli_is_ffmpeg9() -> None:
    result = subprocess.run(
        ["/usr/local/bin/ffmpeg", "-hide_banner", "-version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert f"ffmpeg version {FFMPEG_VERSION}" in result.stdout.splitlines()[0]


@pytest.mark.parametrize(
    "package",
    ["av", "opencv-python-headless", "PyNvVideoCodec"],
)
def test_media_wheels_are_built_against_ffmpeg9(package: str) -> None:
    assert version(package).endswith(f"+{MEDIA_LOCAL_VERSION}")


def test_pyav_links_ffmpeg9_libraries() -> None:
    # FFmpeg 9.0 = libavcodec/libavformat 63, libavutil 61.
    assert av.library_versions["libavcodec"][0] == 63
    assert av.library_versions["libavformat"][0] == 63
    assert av.library_versions["libavutil"][0] == 61


def test_pyav_software_codecs_are_decode_allowlist() -> None:
    assert set(av.codecs_available) == {"libdav1d", "vp8", "vp9"}


def test_opencv_uses_ffmpeg_without_builtin_mjpeg() -> None:
    assert re.search(r"^\s*FFMPEG:\s+YES\b", cv2.getBuildInformation(), re.MULTILINE)
    assert not cv2.videoio_registry.hasBackend(cv2.CAP_OPENCV_MJPEG)
