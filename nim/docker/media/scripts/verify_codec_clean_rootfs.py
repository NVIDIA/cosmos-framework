#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Audit the merged runtime rootfs for stale or unapproved codec payloads."""

from pathlib import Path
import re


minimum_majors = {
    "libavcodec": 63,
    "libavformat": 63,
    "libavdevice": 63,
    "libavutil": 61,
    "libavfilter": 12,
    "libswscale": 10,
    "libswresample": 7,
}
old_markers = ("ffmpeg-8", "ffmpeg-7", "ffmpeg-6", "ffmpeg-5", "ffmpeg-4")
# Auditwheel inserts a content hash between the library stem and ``.so``.
# Match both normal SONAMEs and those renamed private copies.
forbidden_codec_pattern = re.compile(
    r"^(?:libaom|libcodec2|libdav1d|libde265|libflac|libgme|libgsm|"
    r"libmp3lame|libmpg123|libopenmpt|libopus|libshine|libsndfile|"
    r"libspeex|libtheora|libtwolame|libvorbis|libvorbisenc|"
    r"libvorbisfile|libx264|libx265|libxvidcore)(?:-[^.]+)?\.so(?:\..*)?$"
)


def main() -> None:
    bad = []
    libraries = []
    for root in (
        Path("/usr"),
        Path("/opt"),
        Path("/bin"),
        Path("/sbin"),
        Path("/lib"),
        Path("/lib64"),
        Path("/app"),
        Path("/root"),
        Path("/workspace"),
        Path("/var"),
    ):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            name = path.name.lower()
            rendered = str(path)
            if any(marker in name for marker in old_markers):
                bad.append(rendered)
                continue
            if path.is_file() and forbidden_codec_pattern.fullmatch(name):
                bad.append(rendered)
                continue
            if "imageio_ffmpeg" in rendered and "/binaries/" in rendered and path.is_file():
                bad.append(rendered)
                continue
            for stem, minimum in minimum_majors.items():
                if not name.startswith(stem):
                    continue
                if path.is_file() or path.is_symlink():
                    libraries.append(path)
                match = re.search(r"\.so\.(\d+)", name)
                if match and int(match.group(1)) < minimum:
                    bad.append(rendered)
                break
    if bad:
        raise RuntimeError("old or unapproved FFmpeg payloads remain:\n" + "\n".join(bad))

    avutil_paths = sorted({path for path in libraries if path.name.startswith("libavutil")})
    bundle_markers = {
        "pyav": "/av.libs/",
        "opencv": "/opencv_python_headless.libs/",
        "pynvvideocodec": "/PyNvVideoCodec/",
    }
    found = set()
    unowned = []
    for path in avutil_paths:
        rendered = str(path)
        owners = [owner for owner, marker in bundle_markers.items() if marker in rendered]
        if len(owners) != 1:
            unowned.append(rendered)
            continue
        found.add(owners[0])
        if b"FFmpeg version 9.0.2" not in path.resolve().read_bytes():
            raise RuntimeError(f"FFmpeg 9.0.2 version string missing from {path}")
    missing = set(bundle_markers) - found
    if missing or unowned:
        raise RuntimeError(
            f"FFmpeg bundle ownership mismatch: missing={sorted(missing)}, "
            f"unowned={unowned}, paths={avutil_paths}"
        )

    cli = Path("/usr/local/bin/ffmpeg")
    if not cli.is_file() or Path("/usr/bin/ffmpeg").exists():
        raise RuntimeError("approved FFmpeg CLI placement is invalid")


if __name__ == "__main__":
    main()
