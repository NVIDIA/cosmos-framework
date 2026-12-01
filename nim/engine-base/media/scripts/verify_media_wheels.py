#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reject stale codec payloads and unmarked media wheel versions."""

from pathlib import Path
from zipfile import ZipFile


wheels = sorted(Path("/wheels").glob("*.whl"))
if len(wheels) != 3:
    raise RuntimeError(f"expected three media wheels, found: {wheels}")
for wheel in wheels:
    with ZipFile(wheel) as archive:
        names = archive.namelist()
    lowered = "\n".join(names).lower()
    if "ffmpeg-8" in lowered or ".tar.xz" in lowered:
        raise RuntimeError(f"old FFmpeg source material in {wheel}")
    if ".so.62" in lowered or ".so.60" in lowered:
        raise RuntimeError(f"old FFmpeg ABI in {wheel}")

rendered = "\n".join(wheel.name for wheel in wheels)
for expected in (
    "opencv_python_headless-4.14.0.94+nv.c3.ffmpeg9.0.2.r3",
    "av-18.1.0+nv.c3.ffmpeg9.0.2.r3",
    "pynvvideocodec-2.2.0+nv.c3.ffmpeg9.0.2.r3",
):
    if expected not in rendered:
        raise RuntimeError(f"missing expected wheel {expected}: {rendered}")
print(rendered)
