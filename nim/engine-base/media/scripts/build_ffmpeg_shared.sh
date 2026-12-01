#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Build pinned dav1d and the shared FFmpeg libraries used by OpenCV, PyAV, and
# PyNvVideoCodec. H.264/HEVC are demux-only; only approved open codecs have CPU
# decoders.
set -eux

: "${DAV1D_VERSION:?DAV1D_VERSION is required}"
: "${DAV1D_SHA256:?DAV1D_SHA256 is required}"
: "${FFMPEG_VERSION:?FFMPEG_VERSION is required}"
: "${FFMPEG_SHA256:?FFMPEG_SHA256 is required}"
: "${BUILD_JOBS:?BUILD_JOBS is required}"

mkdir -p /build
cd /build
# --retry-all-errors also retries connection resets, which --retry alone treats as fatal.
curl -fL --retry 5 --retry-delay 2 --retry-all-errors \
    -o "dav1d-${DAV1D_VERSION}.tar.xz" \
    "https://downloads.videolan.org/pub/videolan/dav1d/${DAV1D_VERSION}/dav1d-${DAV1D_VERSION}.tar.xz"
echo "${DAV1D_SHA256}  dav1d-${DAV1D_VERSION}.tar.xz" | sha256sum -c -
mkdir dav1d-src
tar -xJf "dav1d-${DAV1D_VERSION}.tar.xz" \
    --strip-components=1 -C dav1d-src
meson setup dav1d-build dav1d-src \
    --prefix=/opt/dav1d \
    --libdir=lib \
    --buildtype=release \
    --default-library=static \
    -Db_staticpic=true \
    -Denable_tools=false \
    -Denable_tests=false \
    -Denable_examples=false \
    -Denable_docs=false
ninja -C dav1d-build -j"${BUILD_JOBS}"
ninja -C dav1d-build install
test "$(PKG_CONFIG_PATH=/opt/dav1d/lib/pkgconfig pkg-config --modversion dav1d)" = \
    "${DAV1D_VERSION}"

curl -fL --retry 5 --retry-delay 2 --retry-all-errors \
    -o "ffmpeg-${FFMPEG_VERSION}.tar.xz" \
    "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"
echo "${FFMPEG_SHA256}  ffmpeg-${FFMPEG_VERSION}.tar.xz" | sha256sum -c -
mkdir ffmpeg-src
tar -xJf "ffmpeg-${FFMPEG_VERSION}.tar.xz" \
    --strip-components=1 -C ffmpeg-src
cd ffmpeg-src
PKG_CONFIG_PATH=/opt/dav1d/lib/pkgconfig ./configure \
    --prefix=/opt/ffmpeg \
    --enable-shared \
    --disable-static \
    --enable-pic \
    --disable-autodetect \
    --disable-debug \
    --disable-doc \
    --disable-programs \
    --disable-network \
    --disable-everything \
    --enable-libdav1d \
    --enable-demuxer=mov,matroska,flv,avi \
    --enable-protocol=file \
    --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb \
    --enable-decoder=vp8,vp9,libdav1d

# QEMU user-mode builds can fail nondeterministically inside gcc. The first
# attempt keeps native parallelism; incremental single-job retries resume only
# the missing objects. A failed command in an `if` condition intentionally does
# not trigger POSIX `set -e`.
attempt=0
build_ok=0
max_attempts=30
while [ "$attempt" -lt "$max_attempts" ] && [ "$build_ok" -eq 0 ]; do
    attempt=$((attempt + 1))
    if [ "$attempt" -eq 1 ]; then
        echo "[ffmpeg-build] attempt 1 with -j${BUILD_JOBS}..."
        if make -j"${BUILD_JOBS}"; then build_ok=1; fi
    else
        echo "[ffmpeg-build] attempt $attempt with -j1 (post-qemu-crash retry)..."
        if make -j1; then build_ok=1; fi
    fi
done
if [ "$build_ok" -eq 0 ]; then
    echo "[ffmpeg-build] FATAL: build still failing after $attempt attempts"
    exit 1
fi
echo "[ffmpeg-build] build succeeded on attempt $attempt"
make install

test "$(PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig pkg-config --modversion libavcodec)" = "63.1.102"
test "$(PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig pkg-config --modversion libavformat)" = "63.1.102"
test "$(PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig pkg-config --modversion libavutil)" = "61.1.102"
grep -qx '#define CONFIG_GPL 0' config.h
grep -qx '#define CONFIG_NONFREE 0' config.h
grep -qx '#define CONFIG_VERSION3 0' config.h
if readelf -d /opt/ffmpeg/lib/libavcodec.so | grep -q 'libdav1d'; then
    echo "shared libdav1d dependency found; dav1d must be statically linked"
    exit 1
fi
