#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify installed media packages and exercise VP9 encode/decode paths."""

from importlib.metadata import version
from pathlib import Path
import subprocess

import av
import cv2
import numpy as np
import PyNvVideoCodec as nvc


if not callable(nvc.SimpleDecoder):
    raise RuntimeError("PyNvVideoCodec native extension is not usable")

expected = {
    "av": "18.1.0+nv.c3.ffmpeg9.0.2.r3",
    "opencv-python-headless": "4.14.0.94+nv.c3.ffmpeg9.0.2.r3",
    "PyNvVideoCodec": "2.2.0+nv.c3.ffmpeg9.0.2.r3",
}
for package, wanted in expected.items():
    actual = version(package)
    if actual != wanted:
        raise RuntimeError(f"unexpected {package} version: {actual} != {wanted}")

for library, wanted in {
    "libavcodec": (63, 1, 102),
    "libavdevice": (63, 1, 102),
    "libavformat": (63, 1, 102),
    "libavutil": (61, 1, 102),
    "libavfilter": (12, 1, 102),
    "libswscale": (10, 1, 102),
    "libswresample": (7, 1, 102),
}.items():
    actual = av.library_versions[library][:3]
    if actual != wanted:
        raise RuntimeError(f"unexpected {library} version: {actual} != {wanted}")
if "avi" not in av.formats_available:
    raise RuntimeError("shared FFmpeg is missing the AVI demuxer")
if set(av.codecs_available) != {"libdav1d", "vp8", "vp9"}:
    raise RuntimeError(f"unexpected software codec inventory: {av.codecs_available}")
if av.Codec("libdav1d", "r").canonical_name != "av1":
    raise RuntimeError("libdav1d does not advertise canonical AV1 decoding")
if not hasattr(av.stream.Stream, "codec_name"):
    raise RuntimeError("custom PyAV codec_name property is missing")

build = cv2.getBuildInformation()
if "FFMPEG:                      YES" not in build:
    raise RuntimeError("OpenCV wheel does not have FFmpeg enabled")
if cv2.videoio_registry.hasBackend(cv2.CAP_OPENCV_MJPEG):
    raise RuntimeError("OpenCV unexpectedly exposes its built-in CV_MJPEG backend")

# Exercise the generator's actual output command and both software-decode
# consumers. The CLI receives raw RGB over stdin, emits VP9/MP4, and each
# independently bundled shared FFmpeg copy decodes the resulting file.
width, height, count = 64, 48, 4
frames = np.zeros((count, height, width, 3), dtype=np.uint8)
for index in range(count):
    frames[index, :, :, index % 3] = 64 + index * 32
vp9_path = Path("/tmp/ffmpeg9-vp9-smoke.mp4")
subprocess.run(
    [
        "/usr/local/bin/ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "4",
        # imageio-ffmpeg uses the FFmpeg stdin alias. FFmpeg 9 resolves "-"
        # through the fd protocol rather than the older pipe protocol.
        "-i",
        "-",
        "-an",
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "mp4",
        "-y",
        str(vp9_path),
    ],
    input=frames.tobytes(),
    check=True,
)
with av.open(str(vp9_path), mode="r") as container:
    stream = container.streams.best("video")
    if stream is None or stream.codec_name != "vp9":
        raise RuntimeError(f"unexpected generated stream: {stream}")
    decoded = list(container.decode(stream))
    if len(decoded) != count:
        raise RuntimeError(f"PyAV decoded {len(decoded)} VP9 frames, expected {count}")

capture = cv2.VideoCapture(str(vp9_path), cv2.CAP_FFMPEG)
if not capture.isOpened():
    raise RuntimeError("OpenCV could not open generated VP9 MP4")
decoded_count = 0
while True:
    ok, frame = capture.read()
    if not ok:
        break
    if frame.shape != (height, width, 3):
        raise RuntimeError(f"unexpected OpenCV VP9 frame shape: {frame.shape}")
    decoded_count += 1
capture.release()
vp9_path.unlink()
if decoded_count != count:
    raise RuntimeError(
        f"OpenCV decoded {decoded_count} VP9 frames, expected {count}"
    )
