#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Prepare, build, or repair PyAV against the shared FFmpeg 9 build.
set -eux

phase="${1:?usage: build_pyav_wheel.sh prepare|build|repair}"
patch_root="${MEDIA_PATCH_ROOT:-/tmp/media-patches}"

case "$phase" in
prepare)
    : "${PYAV_CODEC_NAME_PATCH_SHA256:?required}"
    : "${PYAV_SHA:?required}"
    : "${PYAV_VERSION:?required}"
    : "${MEDIA_LOCAL_VERSION:?required}"
    patch="${patch_root}/pyav-codec-name-without-decoder.patch"
    echo "${PYAV_CODEC_NAME_PATCH_SHA256}  ${patch}" | sha256sum -c -
    git init /build/PyAV
    git -C /build/PyAV remote add origin https://github.com/PyAV-Org/PyAV.git
    # GitHub intermittently refuses or resets fetches; retry.
    for attempt in 1 2 3 4 5; do
        git -C /build/PyAV fetch --depth 1 origin "${PYAV_SHA}" && break
        test "$attempt" -lt 5
        sleep $((attempt * 5))
    done
    git -C /build/PyAV checkout --detach FETCH_HEAD
    test "$(git -C /build/PyAV rev-parse HEAD)" = "${PYAV_SHA}"
    git -C /build/PyAV apply --check "$patch"
    git -C /build/PyAV apply "$patch"
    python3 - <<'PY'
from os import environ
from pathlib import Path

path = Path("/build/PyAV/av/about.py")
text = path.read_text(encoding="utf-8")
old = f'__version__ = "{environ["PYAV_VERSION"]}"'
new = f'__version__ = "{environ["PYAV_VERSION"]}+{environ["MEDIA_LOCAL_VERSION"]}"'
if text.count(old) != 1:
    raise RuntimeError("unexpected PyAV version source")
path.write_text(text.replace(old, new), encoding="utf-8")
PY
    ;;
build)
    : "${BUILD_JOBS:?required}"
    cd /build/PyAV
    attempt=0
    build_ok=0
    max_attempts=20
    while [ "$attempt" -lt "$max_attempts" ] && [ "$build_ok" -eq 0 ]; do
        attempt=$((attempt + 1))
        if [ "$attempt" -eq 1 ]; then
            echo "[pyav-build] attempt 1 with -j${BUILD_JOBS}..."
            jobs="${BUILD_JOBS}"
        else
            echo "[pyav-build] attempt $attempt with -j1 (post-qemu-crash retry)..."
            jobs=1
        fi
        if MAKEFLAGS="-j${jobs}" python3 setup.py build_ext --inplace; then
            build_ok=1
        fi
    done
    if [ "$build_ok" -eq 0 ]; then
        echo "[pyav-build] FATAL: build still failing after $attempt attempts"
        exit 1
    fi
    echo "[pyav-build] build succeeded on attempt $attempt"
    python3 setup.py bdist_wheel
    cp dist/av-*.whl /wheels/raw/
    ls -la /wheels/raw
    rm -rf /build/PyAV
    ;;
repair)
    : "${FFMPEG_VERSION:?required}"
    cd /wheels/raw
    for wheel in av-*.whl; do
        auditwheel show "$wheel" || true
        auditwheel repair "$wheel" -w /wheels/
    done
    repaired="$(find /wheels -maxdepth 1 -name 'av-*.whl' -print -quit)"
    test -n "$repaired"
    rm -rf /tmp/wheel_check
    mkdir -p /tmp/wheel_check
    cd /tmp/wheel_check
    python3 -m zipfile -e "$repaired" .
    bundled_libav="$(find . -name 'libavcodec*.so*' -type f -print -quit)"
    test -n "$bundled_libav"
    echo "Bundled libavcodec in PyAV wheel: $bundled_libav"
    grep -a -q "FFmpeg version ${FFMPEG_VERSION}" "$bundled_libav"
    cd /
    rm -rf /tmp/wheel_check
    ;;
*)
    echo "unknown PyAV packaging phase: $phase" >&2
    exit 2
    ;;
esac
