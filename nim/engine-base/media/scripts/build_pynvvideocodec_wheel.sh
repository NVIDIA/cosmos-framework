#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Prepare or build PyNvVideoCodec from the pinned NGC source distribution,
# replacing its bundled FFmpeg tree with the shared codec-minimal FFmpeg build.
set -eux

phase="${1:?usage: build_pynvvideocodec_wheel.sh prepare|build}"

case "$phase" in
prepare)
    : "${DLPACK_V08_SHA256:?required}"
    : "${PYNVVIDEOCODEC_VERSION:?required}"
    : "${PYNVVIDEOCODEC_SHA256:?required}"
    : "${MEDIA_LOCAL_VERSION:?required}"
    cd /build
    # Download DLPack here, with retries and a pinned hash, instead of letting
    # PyNvVideoCodec's CMake fetch it without either.
    # --retry-all-errors also retries connection resets, which --retry alone treats as fatal.
    curl -fL --retry 5 --retry-delay 2 --retry-all-errors \
        -o dlpack-v0.8.zip https://github.com/dmlc/dlpack/archive/refs/tags/v0.8.zip
    echo "${DLPACK_V08_SHA256}  dlpack-v0.8.zip" | sha256sum -c -
    curl -fL --retry 5 --retry-delay 2 --retry-all-errors \
        -o pynvvideocodec.zip \
        "https://api.ngc.nvidia.com/v2/resources/nvidia/pynvvideocodec/versions/${PYNVVIDEOCODEC_VERSION}/files/PyNvVideoCodec_${PYNVVIDEOCODEC_VERSION}.zip"
    echo "${PYNVVIDEOCODEC_SHA256}  pynvvideocodec.zip" | sha256sum -c -
    mkdir pynvvideocodec-unpack
    unzip -q pynvvideocodec.zip -d pynvvideocodec-unpack
    pynvc_src="$(dirname "$(grep -rl --include=setup.py \
        "version=\"${PYNVVIDEOCODEC_VERSION}\"" \
        pynvvideocodec-unpack | head -1)")"
    test -n "$pynvc_src"
    mv "$pynvc_src" /build/pynvvideocodec
    rm -rf /build/pynvvideocodec/external
    python3 - <<'PY'
from os import environ
from pathlib import Path

root = Path("/build/pynvvideocodec")
version = environ["PYNVVIDEOCODEC_VERSION"]
local = environ["MEDIA_LOCAL_VERSION"]
versions = {
    root / "setup.py": (f'version="{version}"', f'version="{version}+{local}"'),
    root / "pyproject.toml": (
        f'version = "{version}"',
        f'version = "{version}+{local}"',
    ),
    root / "src/PyNvVideoCodec/__init__.py": (
        f'__version__ = "{version}"',
        f'__version__ = "{version}+{local}"',
    ),
}
for path, (old, new) in versions.items():
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise RuntimeError(f"unexpected PyNvVideoCodec version source: {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")

path = root / "src/PyNvVideoCodec/CMakeLists.txt"
text = path.read_text(encoding="utf-8")
old = "    URL        https://github.com/dmlc/dlpack/archive/refs/tags/v0.8.zip\n"
new = "    URL        file:///build/dlpack-v0.8.zip\n"
if text.count(old) != 1:
    raise RuntimeError("unexpected PyNvVideoCodec DLPack source")
path.write_text(text.replace(old, new), encoding="utf-8")
PY
    ;;
build)
    : "${BUILD_JOBS:?required}"
    cd /build/pynvvideocodec
    FFMPEG_DIR=/opt/ffmpeg \
    CMAKE_ARGS='-DCMAKE_CUDA_ARCHITECTURES=80;87;89;90;100;103;120' \
    CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}" \
        python3 setup.py bdist_wheel
    cp dist/*.whl /wheels/
    rm -rf /build/pynvvideocodec /build/pynvvideocodec-unpack \
        /build/dlpack-v0.8.zip
    ;;
*)
    echo "unknown PyNvVideoCodec packaging phase: $phase" >&2
    exit 2
    ;;
esac
