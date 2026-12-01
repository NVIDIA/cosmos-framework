#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify the complete enabled registry for the shared FFmpeg build."""

from pathlib import Path
import re


text = Path("/build/ffmpeg-src/config_components.h").read_text(encoding="utf-8")
kind = (
    r"(?:BSF|DECODER|ENCODER|HWACCEL|PARSER|DEMUXER|MUXER|PROTOCOL|FILTER|"
    r"INDEV|OUTDEV)"
)
enabled = {
    match.group(1)
    for match in re.finditer(
        rf"^#define (CONFIG_[A-Z0-9_]+_{kind}) 1$", text, re.MULTILINE
    )
}
expected = {
    "CONFIG_LIBDAV1D_DECODER",
    "CONFIG_VP8_DECODER",
    "CONFIG_VP9_DECODER",
    "CONFIG_VP9_PARSER",
    "CONFIG_VP9_SUPERFRAME_SPLIT_BSF",
    "CONFIG_AVI_DEMUXER",
    "CONFIG_FLV_DEMUXER",
    "CONFIG_MATROSKA_DEMUXER",
    "CONFIG_MOV_DEMUXER",
    "CONFIG_FILE_PROTOCOL",
    "CONFIG_H264_MP4TOANNEXB_BSF",
    "CONFIG_HEVC_MP4TOANNEXB_BSF",
}
if enabled != expected:
    raise RuntimeError(
        "unexpected shared FFmpeg component inventory: "
        f"missing={sorted(expected - enabled)} extra={sorted(enabled - expected)}"
    )
