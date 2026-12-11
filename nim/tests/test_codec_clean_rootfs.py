# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit test for the rootfs codec scanner's filename pattern.

The scanner runs as a build gate, but a pattern that matches too little makes
that gate pass silently, which the image build itself cannot detect.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_VERIFIER = (
    Path(__file__).resolve().parents[1]
    / "docker"
    / "media"
    / "scripts"
    / "verify_codec_clean_rootfs.py"
)


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_codec_clean_rootfs", _VERIFIER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PATTERN = _load_verifier().forbidden_codec_pattern


@pytest.mark.parametrize(
    "filename",
    [
        "libdav1d.so.7",
        "libx264.so.163",
        "libx264.so",
        # auditwheel inserts a content hash between the stem and ``.so``.
        "libdav1d-deadbeef01234567.so.7",
        "libx264-cafebabedeadbeef.so.163",
        "libx265-0123456789abcdef.so.199",
    ],
)
def test_forbidden_codec_libraries_match(filename: str) -> None:
    assert PATTERN.fullmatch(filename)


@pytest.mark.parametrize(
    "filename",
    [
        # libvpx backs the approved VP9 encoder in the generator CLI.
        "libvpx.so.7",
        "libvpx-0123456789abcdef.so.7",
        "libavcodec.so.63",
        "libx264.a",
    ],
)
def test_approved_libraries_do_not_match(filename: str) -> None:
    assert PATTERN.fullmatch(filename) is None
