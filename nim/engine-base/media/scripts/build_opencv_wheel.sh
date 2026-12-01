#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Prepare, build, or repair the pinned OpenCV wheel. Keeping the phases as
# separate Docker RUNs preserves the expensive native-build cache boundary.
set -eux

phase="${1:?usage: build_opencv_wheel.sh prepare|build|repair}"
patch_root="${MEDIA_PATCH_ROOT:-/tmp/media-patches}"

case "$phase" in
prepare)
    : "${OPENCV_FFMPEG9_PATCH_SHA256:?required}"
    : "${OPENCV_NO_MJPEG_PATCH_SHA256:?required}"
    : "${OPENCV_PYTHON_TAG:?required}"
    : "${OPENCV_PYTHON_SHA:?required}"
    : "${OPENCV_SHA:?required}"
    mkdir -p /build /wheels/raw
    echo "${OPENCV_FFMPEG9_PATCH_SHA256}  ${patch_root}/opencv-4.14-ffmpeg9.patch" \
        | sha256sum -c -
    echo "${OPENCV_NO_MJPEG_PATCH_SHA256}  ${patch_root}/opencv-4.14-disable-builtin-mjpeg.patch" \
        | sha256sum -c -
    # GitHub occasionally resets connections; retry the two network steps.
    for attempt in 1 2 3 4 5; do
        rm -rf /build/opencv-python
        if git clone --filter=blob:none --branch="${OPENCV_PYTHON_TAG}" --single-branch \
                https://github.com/opencv/opencv-python.git /build/opencv-python &&
            git -C /build/opencv-python submodule update --init --depth 1 opencv
        then
            break
        fi
        if [ "$attempt" -eq 5 ]; then
            echo "Could not fetch opencv-python after 5 attempts." >&2
            exit 1
        fi
        sleep $((attempt * 5))
    done
    test "$(git -C /build/opencv-python rev-parse HEAD)" = "${OPENCV_PYTHON_SHA}"
    test "$(git -C /build/opencv-python/opencv rev-parse HEAD)" = "${OPENCV_SHA}"
    for patch in \
        opencv-4.14-ffmpeg9.patch \
        opencv-4.14-disable-builtin-mjpeg.patch
    do
        git -C /build/opencv-python/opencv apply --check "${patch_root}/${patch}"
        git -C /build/opencv-python/opencv apply "${patch_root}/${patch}"
    done
    python3 - <<'PY'
from pathlib import Path

path = Path("/build/opencv-python/find_version.py")
text = path.read_text(encoding="utf-8")
old = "import sys\nimport subprocess\n"
new = "import os\nimport sys\nimport subprocess\n"
if text.count(old) != 1:
    raise RuntimeError("unexpected opencv-python import block")
text = text.replace(old, new)
old = '    with open("cv2/version.py", "w") as f:\n'
new = (
    '    local_version = os.environ.get("OPENCV_PYTHON_LOCAL_VERSION")\n'
    '    if local_version:\n'
    '        opencv_version += "+" + local_version\n\n'
    '    with open("cv2/version.py", "w") as f:\n'
)
if text.count(old) != 1:
    raise RuntimeError("unexpected opencv-python version writer block")
path.write_text(text.replace(old, new), encoding="utf-8")
PY
    ;;
build)
    : "${BUILD_JOBS:?required}"
    : "${OPENCV_SHA:?required}"
    cd /build/opencv-python
    cmake_args='-DWITH_FFMPEG=ON -DOPENCV_FFMPEG_USE_FIND_PACKAGE=OFF -DVIDEOIO_ENABLE_OPENCV_MJPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_1394=OFF -DWITH_V4L=OFF -DWITH_OPENCL=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF'
    attempt=0
    build_ok=0
    max_attempts=30
    while [ "$attempt" -lt "$max_attempts" ] && [ "$build_ok" -eq 0 ]; do
        attempt=$((attempt + 1))
        if [ "$attempt" -eq 1 ]; then
            echo "[opencv-build] attempt 1 with -j${BUILD_JOBS}..."
            jobs="${BUILD_JOBS}"
        else
            echo "[opencv-build] attempt $attempt with -j1 (post-qemu-crash retry)..."
            jobs=1
        fi
        if CMAKE_ARGS="$cmake_args" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" \
            python3 setup.py build; then
            build_ok=1
        fi
    done
    if [ "$build_ok" -eq 0 ]; then
        echo "[opencv-build] FATAL: build still failing after $attempt attempts"
        exit 1
    fi
    echo "[opencv-build] build succeeded on attempt $attempt"
    CMAKE_ARGS="$cmake_args" python3 setup.py bdist_wheel
    test "$(git -C opencv rev-parse HEAD)" = "${OPENCV_SHA}"
    grep -Rqx 'VIDEOIO_ENABLE_OPENCV_MJPEG:BOOL=OFF' \
        _skbuild/*/cmake-build/CMakeCache.txt
    cp dist/opencv_python_headless-*.whl /wheels/raw/
    ls -la /wheels/raw
    rm -rf /build/opencv-python
    ;;
repair)
    : "${FFMPEG_VERSION:?required}"
    cd /wheels/raw
    for wheel in opencv_python_headless-*.whl; do
        auditwheel show "$wheel" || true
        auditwheel repair "$wheel" -w /wheels/
    done
    repaired="$(find /wheels -maxdepth 1 -name 'opencv_python_headless-*.whl' -print -quit)"
    test -n "$repaired"
    rm -rf /tmp/wheel_check
    mkdir -p /tmp/wheel_check
    cd /tmp/wheel_check
    python3 -m zipfile -e "$repaired" .
    bundled_libav="$(find . -name 'libavcodec*.so*' -type f -print -quit)"
    test -n "$bundled_libav"
    echo "Bundled libavcodec: $bundled_libav"
    grep -a -q "FFmpeg version ${FFMPEG_VERSION}" "$bundled_libav"
    cd /
    rm -rf /tmp/wheel_check
    ;;
*)
    echo "unknown OpenCV packaging phase: $phase" >&2
    exit 2
    ;;
esac
